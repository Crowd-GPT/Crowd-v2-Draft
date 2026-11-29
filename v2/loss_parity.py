"""Does the bf16 merge contract cost anything in loss?

Every other bench in this package measures weights, bytes or seconds. None of
them can answer the question that decides whether the contract is acceptable:
training under it, do we reach the same loss for the same number of tokens?
A weight-level error is only a proxy, and the fp32-master work showed why the
proxy is weak — the bf16 ratchet froze 90.3% of weights over 5,000 rounds, yet
that number says nothing about nats.

This trains the same tiny transformer four ways at equal tokens, differing only
in how the round's merged delta is applied to the canonical bf16 state:

``exact``
    fp32 merge of the fp32 deltas. Not a v2 mode; it is the upper bound the
    other three are measured against, and it costs twice the wire bytes.
``residual``
    :func:`v2.determinism.merge_with_residual`: the bf16 state plus a carried
    remainder, so updates smaller than the bf16 spacing accumulate instead of
    vanishing (PR #2).
``master``
    :class:`v2.master_state.MasterState`: an exact float32 accumulator that
    publishes bf16 each round (PR #6).
``ratchet``
    :func:`v2.determinism.apply_delta_array`: bf16 state plus bf16 delta,
    rounded once per round with nothing carried. This is what the contract did
    before the residual existed, and it is included as the control.

The point of ``ratchet`` is not to win; it is to show whether the difference
between the four is inside the run-to-run noise. With one seed it is not
possible to say anything about a 0.003-nat gap, so the harness trains several
seeds per regime and reports the spread alongside the mean.

Torch is imported lazily so importing this module (and the rest of v2) never
requires it; the merge adapters below are numpy and are tested without torch.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import time

try:  # the merge adapters need numpy; only the training loop needs torch
    import numpy as np
except ImportError:  # pragma: no cover - v2 requires numpy in practice
    np = None

from . import determinism as _d
from .master_state import MasterState

__all__ = ["REGIMES", "MergeState", "run", "main"]

REGIMES = ("exact", "residual", "master", "ratchet")


def _require_numpy():
    """Return numpy, or say why the adapters cannot run without it.

    The callers do ``np = _require_numpy()`` so a missing dependency is one
    clear error instead of an ``AttributeError`` deep in a merge.
    """
    if np is None:
        raise _d.DeterminismError("loss parity needs numpy")
    return np


class MergeState:
    """Apply one round's merged delta to the canonical bf16 state.

    The four regimes share this interface so the training loop cannot
    accidentally treat them differently, which is the only way the comparison
    means anything: same deltas, same order, different rounding policy.
    """

    def __init__(self, base_bits, regime: str = "residual") -> None:
        if regime not in REGIMES:
            raise ValueError(f"unknown regime {regime!r}")
        np = _require_numpy()
        bits = np.asarray(base_bits, dtype=np.uint16)
        self.regime = regime
        self._bits = bits.copy()
        self._residual = None
        self._master = None
        self._exact = None
        if regime == "master":
            self._master = MasterState(bits, dtype="float32")
        elif regime == "exact":
            # The reference path keeps a float32 accumulator across rounds and
            # never sends the published state back through bf16. Re-quantising
            # every merge would make this arithmetically identical to the
            # ratchet, and comparing those two would measure nothing.
            self._exact = np.asarray(_d.dequantize_array(bits),
                                     dtype=np.float32)
        self.rounds = 0

    @property
    def bits(self):
        return self._bits

    def floats(self):
        """The weights the model is trained and evaluated from.

        ``exact`` returns the float32 accumulator, because that regime's whole
        point is that nothing is quantised on the way back to the model.
        """
        np = _require_numpy()
        if self._exact is not None:
            return self._exact.copy()
        return _d.dequantize_array(np.asarray(self._bits, dtype=np.uint16))

    def apply(self, delta_bits):
        """Merge a bf16 delta (same shape as the state) and return the new state."""
        np = _require_numpy()
        delta = np.asarray(delta_bits, dtype=np.uint16)
        if delta.shape != self._bits.shape:
            raise ValueError("delta shape does not match the state")
        self.rounds += 1
        if self.regime == "exact":
            # Accumulate in float32 and publish a bf16 view for reporting; the
            # training loop reads floats(), so no rounding happens between
            # rounds.
            self._exact = self._exact + _d.dequantize_array(delta)
            self._bits = np.asarray(_d._bits_from_float_array(self._exact),
                                    dtype=np.uint16)
        elif self.regime == "residual":
            merged, residual = _d.merge_with_residual(
                self._bits, delta, self._residual)
            self._bits = np.asarray(merged, dtype=np.uint16)
            self._residual = None if residual is None else np.asarray(
                residual, dtype=np.uint16)
        elif self.regime == "master":
            self._bits = np.asarray(self._master.apply_array(delta),
                                    dtype=np.uint16)
        else:  # ratchet
            self._bits = np.asarray(_d.apply_delta_array(self._bits, delta),
                                    dtype=np.uint16)
        return self._bits

    def stats(self) -> dict:
        return {"regime": self.regime, "rounds": self.rounds}


# -- the experiment -----------------------------------------------------


def _build_model(vocab: int, dim: int, heads: int, layers: int, seq: int):
    import torch
    from torch import nn

    class Block(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.ln1 = nn.LayerNorm(dim)
            self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
            self.ln2 = nn.LayerNorm(dim)
            self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(),
                                     nn.Linear(4 * dim, dim))

        def forward(self, x):
            h = self.ln1(x)
            a, _ = self.attn(h, h, h, need_weights=False)
            x = x + a
            return x + self.mlp(self.ln2(x))

    class Tiny(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = nn.Embedding(vocab, dim)
            self.pos = nn.Embedding(seq, dim)
            self.blocks = nn.Sequential(*[Block() for _ in range(layers)])
            self.head = nn.Linear(dim, vocab)

        def forward(self, tokens):
            length = tokens.shape[1]
            pos = torch.arange(length, device=tokens.device).unsqueeze(0)
            x = self.embed(tokens) + self.pos(pos)
            return self.head(self.blocks(x))

    return Tiny()


def _paired(results: dict) -> dict:
    """Per-seed difference against ``exact``, so seed variance cancels."""
    base = results["exact"]["perSeed"]
    out = {}
    for name, value in results.items():
        if name == "exact":
            continue
        diffs = [a - b for a, b in zip(value["perSeed"], base)]
        mean = statistics.mean(diffs)
        spread = statistics.stdev(diffs) if len(diffs) > 1 else 0.0
        out[name] = {"mean": round(mean, 6), "spread": round(spread, 6),
                     "diffs": [round(d, 6) for d in diffs]}
    return out


def _tokens(rng, count: int, seq: int, vocab: int):
    """A small Markov chain: next token = (previous * 7 + noise) % vocab.

    Pure noise would make every delta noise too, and a merge that destroys
    structure would not show up in the loss. A learnable rule means a bad merge
    loses something real.
    """
    import torch
    out = torch.zeros((count, seq), dtype=torch.long)
    out[:, 0] = torch.randint(0, vocab, (count,), generator=rng)
    for step in range(1, seq):
        noise = torch.randint(0, 3, (count,), generator=rng)
        out[:, step] = (out[:, step - 1] * 7 + noise) % vocab
    return out


def _flat(model):
    import torch
    return torch.cat([p.detach().reshape(-1) for p in model.parameters()])


def _load(model, flat) -> None:
    import torch
    offset = 0
    with torch.no_grad():
        for param in model.parameters():
            size = param.numel()
            param.copy_(flat[offset:offset + size].reshape(param.shape))
            offset += size


def _loss(model, batches) -> float:
    import torch
    total = 0.0
    count = 0
    with torch.no_grad():
        for tokens in batches:
            logits = model(tokens[:, :-1])
            total += float(torch.nn.functional.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                tokens[:, 1:].reshape(-1), reduction="sum"))
            count += tokens[:, 1:].numel()
    return total / max(1, count)


def _local_train(model, batches, *, device, lr: float, steps: int) -> None:
    """A few SGD steps on one peer's shard, in place."""
    import torch
    optimiser = torch.optim.SGD(model.parameters(), lr=lr)
    iterator = iter(batches)
    for _ in range(steps):
        try:
            tokens = next(iterator)
        except StopIteration:
            iterator = iter(batches)
            tokens = next(iterator)
        logits = model(tokens[:, :-1])
        loss = torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), tokens[:, 1:].reshape(-1))
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        optimiser.step()


def _copy_model(model):
    import copy
    return copy.deepcopy(model)


def run(*, regimes=REGIMES, seeds=(0, 1, 2), rounds: int = 30, peers: int = 4,
        inner_steps: int = 8, lr: float = 0.05, batch: int = 8,
        vocab: int = 48, seq: int = 16, dim: int = 48, heads: int = 4,
        layers: int = 2, eval_batches: int = 6, device: str = "cpu",
        verbose: bool = False) -> dict:
    """Train the same model under each regime and report held-out loss."""
    import torch
    _require_numpy()

    torch.set_num_threads(max(1, min(8, torch.get_num_threads())))
    generator = torch.Generator().manual_seed(1234)
    train = _tokens(generator, batch * peers * rounds + batch,
                    seq, vocab).to(device)
    held = _tokens(generator, batch * eval_batches, seq, vocab).to(device)
    shards = [train[i * batch:(i + 1) * batch] for i in range(peers)]
    held_batches = [held[i * batch:(i + 1) * batch] for i in range(eval_batches)]

    results = {}
    for regime in regimes:
        losses = []
        seconds = []
        for seed in seeds:
            torch.manual_seed(seed)
            model = _build_model(vocab, dim, heads, layers, seq).to(device)
            flat = _flat(model).float().cpu().numpy()
            state = MergeState(_d.quantize(flat.tolist()), regime)
            per_round = []
            started = time.perf_counter()
            for round_no in range(rounds):
                base = state.floats()
                deltas = []
                for peer in range(peers):
                    local = _copy_model(model)
                    _local_train(local, [shards[peer]], device=device,
                                 lr=lr, steps=inner_steps)
                    deltas.append(_flat(local).float().cpu().numpy() - base)
                mean_delta = sum(deltas) / len(deltas)
                state.apply(_d._bits_from_float_array(mean_delta))
                _load(model, torch.from_numpy(state.floats()).to(device))
                if verbose and (round_no + 1) % 10 == 0:
                    print(f"  {regime} seed {seed} round {round_no + 1}: "
                          f"{_loss(model, held_batches):.4f}")
                per_round.append(_loss(model, held_batches))
            seconds.append(time.perf_counter() - started)
            losses.append(per_round[-1])
        results[regime] = {
            "loss": round(statistics.mean(losses), 6),
            "spread": round(max(losses) - min(losses), 6),
            "perSeed": [round(x, 6) for x in losses],
            "seconds": round(statistics.mean(seconds), 2),
            "curve": [round(x, 6) for x in per_round],
        }
    tokens = rounds * peers * inner_steps * batch * (seq - 1)
    ranked = sorted(results.items(), key=lambda item: item[1]["loss"])
    return {
        "tokensPerRegime": tokens,
        "rounds": rounds, "peers": peers, "innerSteps": inner_steps,
        "seeds": list(seeds), "device": device,
        "regimes": results,
        "best": ranked[0][0],
        "gapToExact": {name: round(value["loss"] - results["exact"]["loss"], 6)
                       for name, value in results.items()} if "exact" in results else {},
        # The regimes share data and model seeds, so the honest question is not
        # "are the means apart" but "is each seed's difference the same sign and
        # size". The spread of a difference is much smaller than the spread of
        # the losses it is made of, which is what makes a millinat detectable.
        "paired": _paired(results) if "exact" in results else {},
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rounds", type=int, default=30)
    parser.add_argument("--peers", type=int, default=4)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--inner-steps", type=int, default=8)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--regime", action="append", choices=REGIMES)
    parser.add_argument("--json")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)
    regimes = tuple(args.regime) if args.regime else REGIMES
    report = run(regimes=regimes, seeds=tuple(range(args.seeds)),
                 rounds=args.rounds, peers=args.peers,
                 inner_steps=args.inner_steps, lr=args.lr,
                 device=args.device, verbose=args.verbose)
    print(f"device={report['device']} tokens/regime={report['tokensPerRegime']:,} "
          f"rounds={report['rounds']} seeds={len(report['seeds'])}")
    print(f"  {'regime':<10}{'held-out':>10}{'spread':>10}{'vs exact':>10}")
    for name, value in report["regimes"].items():
        gap = report["gapToExact"].get(name, 0.0)
        print(f"  {name:<10}{value['loss']:>10.4f}{value['spread']:>10.4f}"
              f"{gap:>+10.4f}")
    if args.json:
        with open(args.json, "w") as handle:
            json.dump(report, handle, indent=1)
    print("LOSS_PARITY_DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

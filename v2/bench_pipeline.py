"""End-to-end cost of a round: propose, gate, duel, shard-merge, publish.

Every module in this package has a bench of its own, and the draft has no
measurement of the path a round actually takes. This one runs the whole thing on
synthetic data and reports where the time goes, how many bytes move, and whether
two identical runs land on the same state hash.

The numbers are a cost model, not a claim about convergence: the losses here are
synthetic, so the gate's decisions are only interesting as a rate.
"""
from __future__ import annotations

import time
import numpy as np

from v2 import determinism as D
from v2.duel import judge_duel
from v2.duel_registry import DuelRegistry
from v2.gate import judge_delta
from v2.shard_aggregator import (DeltaProposal, ShardAggregator, ShardSpec,
                                 ShardedAggregator)
from v2.shard_manifest import manifest_from_hashes, verify_shard

EVAL_HASH = "e" * 64
WINDOWS = 8


def _bits(rng: np.random.Generator, count: int, scale: float) -> tuple[int, ...]:
    return tuple(int(x) for x in D._bits_from_float_array(rng.normal(0.0, scale, count)))


def _windows(rng: np.random.Generator, gain: float) -> list[float]:
    return [1.0 + gain + float(rng.normal(0.0, 0.004)) for _ in range(WINDOWS)]


def run(params: int = 200_000, shards: int = 8, peers: int = 6, rounds: int = 3,
        seed: int = 3) -> dict:
    """Run the pipeline and return timings, byte counts and the final hash."""
    if params % shards:
        raise ValueError("params must divide evenly across shards")
    size = params // shards
    specs = [ShardSpec(f"s{i}", i * size, (i + 1) * size) for i in range(shards)]
    rng = np.random.default_rng(seed)
    base = _bits(rng, params, 0.02)
    aggregator = ShardedAggregator(specs, base, beta=0.9, base_revision="rev-0")
    duels = DuelRegistry()

    timings = {"propose": 0.0, "gate": 0.0, "duel": 0.0, "merge": 0.0,
               "manifest": 0.0, "verify": 0.0}
    counts = {"proposed": 0, "accepted": 0, "unmeasured": 0, "rejected": 0,
              "duels": 0}
    bytes_proposed = 0
    bytes_merged = 0
    state_hash = ""

    for round_no in range(1, rounds + 1):
        # ---- propose -----------------------------------------------------
        t0 = time.perf_counter()
        deltas = []
        for peer in range(peers):
            bits = _bits(rng, params, 0.002)
            # A third of the peers carry a real gain, the rest are noise; the
            # sign of the gain is what the gate is supposed to see.
            gain = -0.03 if peer % 3 == 0 else 0.03
            deltas.append((f"r{round_no}p{peer}", f"peer{peer}", bits, gain))
        timings["propose"] += time.perf_counter() - t0
        counts["proposed"] += len(deltas)
        bytes_proposed += 2 * params * len(deltas)

        # ---- gate --------------------------------------------------------
        t0 = time.perf_counter()
        base_windows = _windows(rng, 0.0)
        passed = []
        for delta_hash, author, bits, gain in deltas:
            verdict = judge_delta(delta_hash, base_windows,
                                  _windows(rng, gain), eval_hash=EVAL_HASH)
            if not verdict.measured:
                counts["unmeasured"] += 1
            elif verdict.accepted:
                counts["accepted"] += 1
                passed.append((delta_hash, author, bits))
            else:
                counts["rejected"] += 1
        timings["gate"] += time.perf_counter() - t0

        # ---- duel --------------------------------------------------------
        t0 = time.perf_counter()
        if len(passed) >= 2:
            a, b = passed[0], passed[1]
            author_a, author_b = a[1], b[1]
            case = duels.open(round_no=round_no, base_revision="rev-0",
                              delta_a=a[0], delta_b=b[0], author_a=author_a,
                              author_b=author_b, eval_hash=EVAL_HASH,
                              reason="both changed the same shard")
            duels.assign_auto(case.duel_id, {"arbiter": 1.0})
            verdict = judge_duel(
                round_no=round_no, base_revision="rev-0", delta_a=a[0],
                delta_b=b[0], author_a=author_a, author_b=author_b,
                arbiter_id="arbiter", arbiter_trust=1.0, eval_hash=EVAL_HASH,
                base_windows=base_windows, a_windows=_windows(rng, -0.02),
                b_windows=_windows(rng, 0.0))
            duels.resolve(verdict)
            counts["duels"] += 1
        timings["duel"] += time.perf_counter() - t0

        # ---- merge -------------------------------------------------------
        t0 = time.perf_counter()
        proposals = [DeltaProposal(h, author, bits, 1)
                     for h, author, bits in passed]
        report = aggregator.apply_round(proposals, round_no, duels=duels)
        timings["merge"] += time.perf_counter() - t0
        merged = len(report.merged)
        bytes_merged += 2 * params * merged

        # ---- publish and verify -----------------------------------------
        t0 = time.perf_counter()
        manifest = manifest_from_hashes(round_no, aggregator.base_revision, [
            (s.spec.shard_id, s.spec.param_start, s.spec.param_end,
             s.last_result.output_hash if s.last_result is not None
             and s.last_result.round == round_no else D.hash_bits(s.base_bits))
            for s in aggregator.shards])
        timings["manifest"] += time.perf_counter() - t0

        t0 = time.perf_counter()
        probe = aggregator.shards[round_no % shards]
        published = aggregator.base_bits[probe.spec.param_start:probe.spec.param_end]
        if not verify_shard(manifest, probe.spec.shard_id, published):
            raise AssertionError("a shard failed its own inclusion proof")
        timings["verify"] += time.perf_counter() - t0
        state_hash = report.base_hash

    total = sum(timings.values())
    return {"timings": timings, "counts": counts, "total": total,
            "bytes_proposed": bytes_proposed, "bytes_merged": bytes_merged,
            "state_hash": state_hash, "params": params, "shards": shards,
            "rounds": rounds}


def main() -> None:
    first = run()
    second = run()
    t = first["timings"]
    c = first["counts"]
    print(f"params={first['params']} shards={first['shards']} "
          f"rounds={first['rounds']}")
    for stage in ("propose", "gate", "duel", "merge", "manifest", "verify"):
        share = t[stage] / first["total"] if first["total"] else 0.0
        print(f"  {stage:<9}{t[stage] * 1e3:9.1f} ms  {share:5.1%}")
    print(f"  total    {first['total'] * 1e3:9.1f} ms "
          f"({first['total'] / first['rounds'] * 1e3:.1f} ms per round)")
    print(f"deltas: {c['proposed']} proposed, {c['accepted']} accepted, "
          f"{c['rejected']} rejected, {c['unmeasured']} unmeasured; "
          f"{c['duels']} duels")
    print(f"bytes: {first['bytes_proposed'] / 1e6:.1f} MB proposed, "
          f"{first['bytes_merged'] / 1e6:.1f} MB merged "
          f"({first['bytes_merged'] / first['bytes_proposed']:.0%} of the wire)")
    print(f"state hash: {first['state_hash'][:16]}  "
          f"identical on a second run: {first['state_hash'] == second['state_hash']}")
    print("PIPELINE_DONE")


if __name__ == "__main__":
    main()

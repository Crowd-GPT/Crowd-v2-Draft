"""Both outer-step conventions over a synthetic round sequence.

Answers two questions a contract decision should not be made without: how fast
each convention is at a realistic shard size, and how far apart the states get
when they see identical deltas. Determinism is checked by running the exact same
sequence twice and comparing the state hash.
"""
from __future__ import annotations

import time

import numpy as np

from v2 import determinism as D
from v2.shard_aggregator import DeltaProposal, ShardAggregator, ShardSpec

SHARD = 20_000
ROUNDS = 20
PEERS = 4


def _bits(rng, scale: float) -> tuple[int, ...]:
    return tuple(int(x) for x in D._bits_from_float_array(rng.normal(0.0, scale, SHARD)))


def _run(mode: str, beta: float) -> tuple[str, float, float]:
    rng = np.random.default_rng(7)
    agg = ShardAggregator(ShardSpec("s0", 0, SHARD), _bits(rng, 0.01), beta=beta,
                          base_revision="rev0", total_size=SHARD, momentum=mode)
    t0 = time.perf_counter()
    for round_no in range(1, ROUNDS + 1):
        deltas = [DeltaProposal(delta_hash=f"r{round_no}p{p}", author_id=f"p{p}",
                                bits=_bits(rng, 0.001), weight=1 + (p % 3))
                  for p in range(PEERS)]
        agg.apply_round(deltas, round_no)
    seconds = time.perf_counter() - t0
    mean_abs = float(np.mean(np.abs(D.dequantize_array(np.asarray(agg.base_bits, dtype=np.uint16)))))
    return agg.state_hash(), seconds, mean_abs


def main() -> None:
    print(f"shard={SHARD} rounds={ROUNDS} peers={PEERS}")
    hashes = {}
    for beta in (0.0, 0.9):
        for mode in ("ema", "nesterov"):
            h, seconds, mean_abs = _run(mode, beta)
            again, _, _ = _run(mode, beta)
            hashes[(beta, mode)] = h
            print(f"beta={beta:<4} {mode:<9}{seconds:6.2f}s  hash={h[:16]}  "
                  f"deterministic={again == h}  mean|w|={mean_abs:.6f}")
    for beta in (0.0, 0.9):
        same = hashes[(beta, "ema")] == hashes[(beta, "nesterov")]
        print(f"beta={beta}: the two conventions agree: {same}")
    print("SHARD_MOMENTUM_DONE")


if __name__ == "__main__":
    main()

"""What a bf16 master loses over many rounds, and what a wider one keeps.

Each round adds a bf16 delta to 200,000 weights and the published state is
compared against the exact float64 sum of everything applied so far. Three ways
of holding that state are timed and scored:

  bf16 ratchet     -- apply_delta, the plain contract
  bf16 + residual  -- merge_with_residual, the error feedback from the merge PR
  fp32 master      -- this module, an exact accumulator published as bf16

The deltas are 1e-4, about 1.3% of the bf16 spacing at 1.0, so most single
updates are smaller than bf16 can represent. The question is what a thousand of
them together do to each state, and whether the error plateaus or keeps growing.
"""
from __future__ import annotations

import time

import numpy as np

from v2 import determinism as D
from v2.master_state import MasterState

N = 200_000
ROUNDS = 5000
CHECKPOINT = 1000
DELTA_SCALE = 1e-4


def main() -> None:
    rng = np.random.default_rng(2026)
    base_bits = D._bits_from_float_array(rng.normal(0.0, 1.0, N))
    start = D.dequantize_array(base_bits)
    truth = start.copy()

    ratchet = base_bits.copy()
    residual_state = base_bits.copy()
    residual = None
    master = MasterState(base_bits)

    elapsed = {"bf16 ratchet": 0.0, "bf16 + residual": 0.0, "fp32 master": 0.0}
    rows = []

    for round_no in range(1, ROUNDS + 1):
        delta = D._bits_from_float_array(rng.normal(0.0, DELTA_SCALE, N))
        truth += D.dequantize_array(delta)

        t0 = time.perf_counter()
        ratchet = D.apply_delta_array(ratchet, delta)
        elapsed["bf16 ratchet"] += time.perf_counter() - t0

        t0 = time.perf_counter()
        residual_state, residual = D.merge_with_residual(residual_state, delta, residual)
        elapsed["bf16 + residual"] += time.perf_counter() - t0

        t0 = time.perf_counter()
        master.apply_array(delta)
        elapsed["fp32 master"] += time.perf_counter() - t0

        if round_no % CHECKPOINT == 0:
            states = {"bf16 ratchet": ratchet,
                      "bf16 + residual": residual_state,
                      "fp32 master": master.publish_array()}
            rows.append((round_no, {name: float(np.sqrt(np.mean(
                (D.dequantize_array(bits) - truth) ** 2))) for name, bits in states.items()}))

    published = {"bf16 ratchet": ratchet,
                 "bf16 + residual": residual_state,
                 "fp32 master": master.publish_array()}

    ulp = 2.0 ** -7
    print(f"weights={N:,} rounds={ROUNDS} delta~N(0,{DELTA_SCALE:g}) "
          f"(1 ulp at 1.0 = {ulp:.3e})")
    print(f"master bytes={master.bytes:,} ({master.dtype}) vs published bf16={2 * N:,}")
    print(f"truth moved {float(np.sqrt(np.mean((truth - start) ** 2))):.3e} rms "
          f"({float(np.sqrt(np.mean((truth - start) ** 2))) / ulp:.2f} ulp)")
    print()
    print("rms error against the exact sum, by round")
    print(f"{'round':>7}" + "".join(f"{name:>17}" for name in elapsed))
    for round_no, errors in rows:
        print(f"{round_no:>7}" + "".join(f"{errors[name]:17.3e}" for name in elapsed))
    print()
    print(f"{'state':<17}{'seconds':>9}{'rms error':>12}{'max error':>12}{'frozen':>9}")
    for name, bits in published.items():
        error = D.dequantize_array(bits) - truth
        frozen = float(np.mean(bits == base_bits))
        print(f"{name:<17}{elapsed[name]:9.2f}{np.sqrt(np.mean(error ** 2)):12.3e}"
              f"{np.max(np.abs(error)):12.3e}{frozen:8.1%}")
    print("MASTER_DRIFT_DONE")


if __name__ == "__main__":
    main()

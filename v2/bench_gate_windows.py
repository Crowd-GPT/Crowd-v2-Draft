"""How many eval windows does a paired margin actually need?

The gate judges a delta by the mean of its per-window loss change, with a margin
of three standard errors of those changes. The spread is what makes the margin
bigger than the floor, so the number of windows is the whole statistic: with one
window the margin collapses to `DEFAULT_FLOOR` and the gate is back to "any
change above the constant is a regression".

This prices that. It builds honest deltas (a real improvement plus per-window
noise), judges them at 1, 2, 4 and 8 windows, and reports the margin and the
false-rejection rate at each count.

Run: python -m v2.bench_gate_windows
"""
from __future__ import annotations

import random
import statistics

from .duel import paired_margin
from .gate import MIN_PAIRED_WINDOWS, judge_delta

TRIALS = 4000


def _case(rng: random.Random, windows: int, true_gain: float, noise: float = 0.35):
    """One honest delta: every window improves by true_gain, plus difficulty noise."""
    base = [rng.gauss(5.0, 1.0) for _ in range(windows)]
    cand = [b - true_gain + rng.gauss(0.0, noise) for b in base]
    return base, cand


def main() -> None:
    rng = random.Random(7)
    print(f"floor=1e-4 sigmas=3.0 trials={TRIALS} (honest delta, true gain 0.01)")
    print(f"{'windows':>7} {'mean margin':>12} {'margin/floor':>13} "
          f"{'false reject':>13} {'unmeasured':>11}")
    for windows in (1, 2, 4, 8):
        margins, rejects, unmeasured = [], 0, 0
        for _ in range(TRIALS):
            base, cand = _case(rng, windows, true_gain=0.01)
            v = judge_delta("d", base, cand, eval_hash="eval")
            margins.append(paired_margin(base, cand)[0])
            if not v.measured:
                unmeasured += 1
            elif not v.accepted:
                rejects += 1
        mean_margin = statistics.fmean(margins)
        print(f"{windows:>7} {mean_margin:>12.8f} {mean_margin / 1e-4:>13.1f} "
              f"{rejects / TRIALS:>12.1%} {unmeasured / TRIALS:>10.1%}")
    print()
    print(f"MIN_PAIRED_WINDOWS = {MIN_PAIRED_WINDOWS}: the counts below it report "
          f"measured=False so the caller holds the delta instead of rejecting it.")


if __name__ == "__main__":
    main()

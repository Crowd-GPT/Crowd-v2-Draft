"""Per-delta objective gate for the aggregator.

The aggregator, not the coordinator, owns the held-out evaluation. This module
turns the paired-window rule into one verdict per delta so the aggregator can
drop harmful submissions before they enter the mean.

Why this module refuses to judge on one window
----------------------------------------------
The margin is three standard errors of the *paired* per-window deltas. With one
window there is no spread, so the margin collapses to the floor and the verdict
becomes "any change above 1e-4 is a regression". That is the exact failure mode
v1 shipped: a fixed floor with no notion of window noise rejected honest clients
whose delta was legitimately a little worse on a small slice, and it is worse in
bf16, where shipping the delta alone moves the loss by 1e-6 to 3.4e-5.

Measured on this module's own arithmetic (``python -m v2.bench_gate_windows``,
4,000 honest deltas of a 0.01 gain with 0.35 of per-window difficulty noise): one
window gives a margin of exactly the floor, four give ~4,800x it, and the
false-rejection rate settles at 2.4% at four windows and 0.8% at eight. One or
two windows never produce a verdict at all, which is the point: the gate would
rather hold a delta than guess.

So a verdict with too few windows is ``measured=False`` and the caller must
*hold* it, not reject it. Abstaining is not the same as calling a delta harmful:
a server that cannot measure must not reject, it must say it could not measure.
Bad evaluations are therefore never silently mistaken for bad submissions.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Sequence

from .duel import DEFAULT_FLOOR, DEFAULT_SIGMAS, paired_margin

# Four is the smallest count at which the paired margin is meaningfully wider
# than the floor on our eval slices; below it the statistic is degenerate.
MIN_PAIRED_WINDOWS = 4


@dataclass(frozen=True)
class GateVerdict:
    delta_hash: str
    accepted: bool
    reason: str
    gain: float
    margin: float
    bf16_band: float
    eval_hash: str
    windows: int = 0
    measured: bool = True

    def as_record(self) -> dict:
        return asdict(self)


def judge_delta(delta_hash: str, base_windows: Sequence[float],
                candidate_windows: Sequence[float], *, eval_hash: str,
                bf16_band: float = 0.0, sigmas: float = DEFAULT_SIGMAS,
                floor: float = DEFAULT_FLOOR,
                min_windows: int = MIN_PAIRED_WINDOWS) -> GateVerdict:
    """Judge one delta, or say that it could not be judged.

    ``measured=False`` means the evaluation cannot support a verdict: the two
    sides disagree on the window count, or there are fewer than ``min_windows``.
    The caller should hold the delta and retry with a larger eval slice; merging
    it as though it passed, or dropping it as though it failed, both lie about
    what was known.
    """
    base = list(base_windows)
    cand = list(candidate_windows)
    windows = min(len(base), len(cand))

    def verdict(accepted: bool, reason: str, gain: float, margin: float,
                measured: bool) -> GateVerdict:
        return GateVerdict(
            delta_hash=str(delta_hash), accepted=bool(accepted), reason=reason,
            gain=float(gain), margin=float(margin), bf16_band=float(bf16_band),
            eval_hash=str(eval_hash), windows=int(windows), measured=bool(measured),
        )

    # A verdict that could not be measured makes no gain claim, so it carries
    # 0.0 rather than NaN. NaN is not valid JSON, is not equal to itself, and
    # therefore cannot survive a round trip through a signed record: a peer
    # re-hashing the published verdict would get a different digest.
    if len(base) != len(cand):
        return verdict(False, "window_mismatch", 0.0, float(floor), False)
    if windows < max(1, int(min_windows)):
        return verdict(False, "unmeasured", 0.0, float(floor), False)

    margin, gain = paired_margin(base, cand, sigmas=sigmas, floor=floor,
                                 bf16_band=bf16_band)
    accepted = math.isfinite(gain) and gain <= margin
    return verdict(accepted, "accepted" if accepted else "held_out_regression",
                   gain, margin, True)


__all__ = ["GateVerdict", "MIN_PAIRED_WINDOWS", "judge_delta"]

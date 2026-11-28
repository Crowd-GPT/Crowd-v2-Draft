"""Per-delta objective gate for the aggregator.

The aggregator, not the coordinator, owns the held-out evaluation. This module
turns the paired-window rule into one verdict per delta so the aggregator can
drop harmful submissions before they enter the mean.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Sequence

from .duel import DEFAULT_FLOOR, DEFAULT_SIGMAS, paired_margin


@dataclass(frozen=True)
class GateVerdict:
    delta_hash: str
    accepted: bool
    reason: str
    gain: float
    margin: float
    bf16_band: float
    eval_hash: str

    def as_record(self) -> dict:
        return asdict(self)


def judge_delta(delta_hash: str, base_windows: Sequence[float],
                candidate_windows: Sequence[float], *, eval_hash: str,
                bf16_band: float = 0.0, sigmas: float = DEFAULT_SIGMAS,
                floor: float = DEFAULT_FLOOR) -> GateVerdict:
    margin, gain = paired_margin(base_windows, candidate_windows, sigmas=sigmas,
                                 floor=floor, bf16_band=bf16_band)
    accepted = math.isfinite(gain) and gain <= margin
    return GateVerdict(
        delta_hash=str(delta_hash), accepted=bool(accepted),
        reason="accepted" if accepted else "held_out_regression",
        gain=gain, margin=margin, bf16_band=float(bf16_band),
        eval_hash=str(eval_hash),
    )


__all__ = ["GateVerdict", "judge_delta"]

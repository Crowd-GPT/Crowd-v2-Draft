"""Third-client arbitration between two client deltas.

The rule is mandatory, not advisory:

- if two deltas diverge, the aggregator does **not** pick the one that merely
  looks safer;
- an independent third client, not one of the two authors, evaluates both on the
  same base and the same paired windows;
- only that signed verdict can decide which delta is kept;
- if no independent third client is available, neither delta is merged.

`requires_duel` decides whether the pair actually diverges. `judge_duel` is the
third client's evaluation. It raises `DuelPending` when the arbiter is missing,
so a caller cannot silently fall back to a one-sided choice.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Sequence

DEFAULT_FLOOR = 1e-4
DEFAULT_SIGMAS = 3.0
MIN_ARBITER_TRUST = 1.0


class DuelError(ValueError):
    """The duel request is invalid."""


class DuelPending(DuelError):
    """No independent third client has signed a verdict yet."""


@dataclass(frozen=True)
class DuelVerdict:
    round: int
    base_revision: str
    delta_a: str
    delta_b: str
    author_a: str
    author_b: str
    arbiter_id: str
    arbiter_independent: bool
    winner: str                 # "a", "b", "both", or "none"
    reason: str
    loss_a: float
    loss_b: float
    gain_a: float               # mean(candidate - base), negative is better
    gain_b: float
    margin_a: float
    margin_b: float
    margin_ab: float
    eval_hash: str
    status: str = "resolved"
    signature: str = ""

    def as_record(self) -> dict:
        return asdict(self)


def _finite(values: Sequence[float]) -> list[float]:
    return [float(v) for v in values if v is not None and math.isfinite(float(v))]


def paired_margin(base: Sequence[float], candidate: Sequence[float], *,
                  sigmas: float = DEFAULT_SIGMAS, floor: float = DEFAULT_FLOOR,
                  bf16_band: float = 0.0) -> tuple[float, float]:
    """Return ``(margin, mean(candidate - base))`` on paired windows."""
    pairs = [(float(b), float(c)) for b, c in zip(base, candidate)
             if math.isfinite(float(b)) and math.isfinite(float(c))]
    n = len(pairs)
    if n == 0:
        return max(float(floor), float(bf16_band)), float("inf")
    deltas = [c - b for b, c in pairs]
    mean_delta = sum(deltas) / n
    if n < 2:
        return max(float(floor), float(bf16_band)), mean_delta
    var = sum((d - mean_delta) ** 2 for d in deltas) / (n - 1)
    stderr = math.sqrt(var / n)
    return max(float(floor), float(sigmas) * stderr, float(bf16_band)), mean_delta


def difference_margin(a: Sequence[float], b: Sequence[float], *,
                      sigmas: float = DEFAULT_SIGMAS, floor: float = DEFAULT_FLOOR,
                      bf16_band: float = 0.0) -> tuple[float, float]:
    """Return ``(margin, mean(a - b))``; negative means a has lower loss."""
    pairs = [(float(x), float(y)) for x, y in zip(a, b)
             if math.isfinite(float(x)) and math.isfinite(float(y))]
    n = len(pairs)
    if n == 0:
        return max(float(floor), float(bf16_band)), float("inf")
    diffs = [x - y for x, y in pairs]
    mean_diff = sum(diffs) / n
    if n < 2:
        return max(float(floor), float(bf16_band)), mean_diff
    var = sum((d - mean_diff) ** 2 for d in diffs) / (n - 1)
    stderr = math.sqrt(var / n)
    return max(float(floor), float(sigmas) * stderr, float(bf16_band)), mean_diff


def validate_arbiter(*, arbiter_id: str, author_a: str, author_b: str,
                     trust_score: float = MIN_ARBITER_TRUST) -> bool:
    """The third client must exist, be independent, and have trust score 1."""
    if not arbiter_id:
        raise DuelPending("an independent third client must sign the verdict")
    if arbiter_id in (author_a, author_b):
        raise DuelError("the arbiter cannot be one of the two delta authors")
    if float(trust_score) < MIN_ARBITER_TRUST:
        raise DuelError("the arbiter must have trust score 1")
    return True


def requires_duel(base_windows: Sequence[float], a_windows: Sequence[float],
                  b_windows: Sequence[float], *, bf16_band_a: float = 0.0,
                  bf16_band_b: float = 0.0, sigmas: float = DEFAULT_SIGMAS,
                  floor: float = DEFAULT_FLOOR) -> bool:
    """True when the pair must go to an independent third client.

    - both harmful: false, neither can be merged anyway;
    - one accepted and one rejected: true, the aggregator must not choose alone;
    - both accepted and distinguishable: true;
    - both accepted and statistically tied: false, both can be kept.
    """
    margin_a, gain_a = paired_margin(base_windows, a_windows, sigmas=sigmas,
                                     floor=floor, bf16_band=bf16_band_a)
    margin_b, gain_b = paired_margin(base_windows, b_windows, sigmas=sigmas,
                                     floor=floor, bf16_band=bf16_band_b)
    ok_a = math.isfinite(gain_a) and gain_a <= margin_a
    ok_b = math.isfinite(gain_b) and gain_b <= margin_b
    if not ok_a and not ok_b:
        return False
    if ok_a != ok_b:
        return True
    margin_ab, mean_ab = difference_margin(a_windows, b_windows, sigmas=sigmas,
                                           floor=floor,
                                           bf16_band=float(bf16_band_a) + float(bf16_band_b))
    return abs(mean_ab) > margin_ab


def judge_duel(*, round_no: int, base_revision: str, delta_a: str, delta_b: str,
               author_a: str, author_b: str, arbiter_id: str,
               arbiter_trust: float, eval_hash: str,
               base_windows: Sequence[float], a_windows: Sequence[float],
               b_windows: Sequence[float], bf16_band_a: float = 0.0,
               bf16_band_b: float = 0.0, sigmas: float = DEFAULT_SIGMAS,
               floor: float = DEFAULT_FLOOR, allow_tie: bool = True) -> DuelVerdict:
    """The third client's signed decision. Raises if the arbiter is invalid."""
    if delta_a == delta_b:
        raise DuelError("a duel needs two different deltas")
    if not delta_a or not delta_b:
        raise DuelError("delta hashes must be non-empty")
    validate_arbiter(arbiter_id=arbiter_id, author_a=author_a, author_b=author_b,
                     trust_score=arbiter_trust)

    margin_a, gain_a = paired_margin(base_windows, a_windows, sigmas=sigmas,
                                     floor=floor, bf16_band=bf16_band_a)
    margin_b, gain_b = paired_margin(base_windows, b_windows, sigmas=sigmas,
                                     floor=floor, bf16_band=bf16_band_b)
    ok_a = math.isfinite(gain_a) and gain_a <= margin_a
    ok_b = math.isfinite(gain_b) and gain_b <= margin_b
    margin_ab = max(float(floor), float(bf16_band_a) + float(bf16_band_b))

    if not ok_a and not ok_b:
        winner, reason = "none", "both_harmful"
    elif ok_a and not ok_b:
        winner, reason = "a", "b_harmful"
    elif ok_b and not ok_a:
        winner, reason = "b", "a_harmful"
    else:
        diff_band = float(bf16_band_a) + float(bf16_band_b)
        margin_ab, mean_ab = difference_margin(a_windows, b_windows, sigmas=sigmas,
                                               floor=floor, bf16_band=diff_band)
        if mean_ab < -margin_ab:
            winner, reason = "a", "a_lower_loss"
        elif mean_ab > margin_ab:
            winner, reason = "b", "b_lower_loss"
        elif allow_tie:
            winner, reason = "both", "statistically_tied"
        else:
            winner = "a" if gain_a <= gain_b else "b"
            reason = "tie_broken_by_mean"

    a_finite = _finite(a_windows)
    b_finite = _finite(b_windows)
    return DuelVerdict(
        round=int(round_no), base_revision=str(base_revision),
        delta_a=str(delta_a), delta_b=str(delta_b),
        author_a=str(author_a), author_b=str(author_b),
        arbiter_id=str(arbiter_id), arbiter_independent=True,
        winner=winner, reason=reason,
        loss_a=sum(a_finite) / max(1, len(a_finite)),
        loss_b=sum(b_finite) / max(1, len(b_finite)),
        gain_a=gain_a, gain_b=gain_b, margin_a=margin_a, margin_b=margin_b,
        margin_ab=margin_ab, eval_hash=str(eval_hash),
    )


__all__ = [
    "DEFAULT_FLOOR", "DEFAULT_SIGMAS", "MIN_ARBITER_TRUST", "DuelError",
    "DuelPending", "DuelVerdict", "difference_margin", "judge_duel",
    "paired_margin", "requires_duel", "validate_arbiter",
]

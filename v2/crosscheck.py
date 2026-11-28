"""Three-way cross-check helpers.

The rule the user asked for: two results that disagree are not resolved by
averaging. A third witness recomputes, and the majority result is kept. If all
three disagree, nothing is merged.
"""
from __future__ import annotations

from collections import Counter
from typing import Iterable, Sequence


class CrossCheckError(ValueError):
    """No quorum, or the inputs are malformed."""


def majority_hash(hashes: Sequence[str], *, quorum: int = 2) -> tuple[str, tuple[int, ...]]:
    """Return ``(winning_hash, dissenting_indices)`` or raise.

    ``quorum`` is the minimum number of identical results. With three results the
    default is 2: one odd result is flagged, two matching results win. A tie is
    an error, not a coin flip.
    """
    values = [str(h).lower() for h in hashes]
    if len(values) < quorum:
        raise CrossCheckError(f"need at least {quorum} results, got {len(values)}")
    counts = Counter(values)
    winner, count = counts.most_common(1)[0]
    if count < quorum:
        raise CrossCheckError(f"no quorum: {dict(counts)}")
    return winner, tuple(i for i, h in enumerate(values) if h != winner)


def majority_verdict(verdicts: Sequence[bool], *, quorum: int | None = None) -> tuple[bool, tuple[int, ...]]:
    """Majority accept/reject. Returns ``(accepted, dissenting_indices)``."""
    values = [bool(v) for v in verdicts]
    if not values:
        raise CrossCheckError("no verdicts")
    need = (len(values) // 2 + 1) if quorum is None else int(quorum)
    yes = sum(values)
    no = len(values) - yes
    if yes >= need:
        return True, tuple(i for i, v in enumerate(values) if not v)
    if no >= need:
        return False, tuple(i for i, v in enumerate(values) if v)
    raise CrossCheckError(f"no verdict majority: {yes} accept, {no} reject")


def three_way(a: str, b: str, c: str) -> dict:
    """Convenience wrapper for the common 2-of-3 case."""
    winner, dissent = majority_hash((a, b, c), quorum=2)
    return {"winner": winner, "dissent": dissent, "status": "ok" if not dissent else "flagged",
            "results": [a.lower(), b.lower(), c.lower()]}


__all__ = ["CrossCheckError", "majority_hash", "majority_verdict", "three_way"]

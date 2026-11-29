"""What a divergence report costs the peer that files it.

``DuelRegistry.open()`` runs on a *claim*: someone says two deltas diverge. The
registry validates the pair and blocks both deltas until an independent arbiter
signs a verdict, which is the right behaviour for a real divergence and a free
denial of service for a false one. Nothing in the shipped code prices the claim,
and ``blocked_delta_hashes()`` counts an ``UNRESOLVED`` case as blocking, so a
peer can stall an honest pair indefinitely by reporting divergence and waiting
for an arbiter that never arrives.

This ledger makes the claim cost standing: a sliding window of outcomes per
reporter, a cap on how many unresolved reports one peer may hold, and a refusal
once the dismissed share is high on a large enough sample. There is no money in
it -- the "bond" is the right to file more reports, and it is returned in full
when a report is upheld.

Deliberately stdlib-only so the depless CI job can exercise it, and deliberately
not persisted here: the coordinator owns storage, this owns the rule.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, Optional

from .duel import DuelError

DEFAULT_WINDOW_SECONDS = 6 * 3600.0
DEFAULT_MAX_OPEN = 2
DEFAULT_MIN_SAMPLE = 4
DEFAULT_DISMISS_RATIO = 0.5


class DuelRefused(DuelError):
    """This reporter has spent its standing and may not open another duel yet."""


@dataclass
class _Reporter:
    open: set = field(default_factory=set)
    # (timestamp, True=upheld), oldest first. A deque because outcomes are only
    # ever appended in time order, so pruning is a popleft loop: rebuilding the
    # list on every report was O(n^2) and measured 292 us per report at 100k.
    outcomes: Deque[tuple] = field(default_factory=deque)

    def prune(self, now: float, window: float) -> None:
        cutoff = float(now) - float(window)
        while self.outcomes and self.outcomes[0][0] < cutoff:
            self.outcomes.popleft()


class StandingLedger:
    """Per-reporter accountability for divergence claims."""

    def __init__(self, *, window_seconds: float = DEFAULT_WINDOW_SECONDS,
                 max_open: int = DEFAULT_MAX_OPEN,
                 min_sample: int = DEFAULT_MIN_SAMPLE,
                 dismiss_ratio: float = DEFAULT_DISMISS_RATIO) -> None:
        if int(max_open) < 0:
            raise ValueError("max_open must be >= 0")
        if int(min_sample) < 1:
            raise ValueError("min_sample must be >= 1")
        if not 0.0 <= float(dismiss_ratio) <= 1.0:
            raise ValueError("dismiss_ratio must be within [0, 1]")
        if float(window_seconds) <= 0.0:
            raise ValueError("window_seconds must be > 0")
        self.window_seconds = float(window_seconds)
        self.max_open = int(max_open)
        self.min_sample = int(min_sample)
        self.dismiss_ratio = float(dismiss_ratio)
        self._reporters: Dict[str, _Reporter] = {}

    # ---- lookup ---------------------------------------------------------
    def _get(self, reporter: str, now: float) -> _Reporter:
        state = self._reporters.setdefault(str(reporter), _Reporter())
        state.prune(now, self.window_seconds)
        return state

    def standing(self, reporter: str, *, now: Optional[float] = None) -> dict:
        """A reporter's current position, in the shape the coordinator publishes."""
        import time as _time
        now = _time.time() if now is None else float(now)
        state = self._get(reporter, now)
        upheld = sum(1 for _, ok in state.outcomes if ok)
        dismissed = len(state.outcomes) - upheld
        decided = upheld + dismissed
        ratio = (dismissed / decided) if decided else 0.0
        blocked, reason = self._evaluate(state, ratio, decided)
        return {"reporter": str(reporter), "open": len(state.open),
                "upheld": upheld, "dismissed": dismissed,
                "dismissRatio": round(ratio, 4), "blocked": blocked,
                "reason": reason}

    def _evaluate(self, state: _Reporter, ratio: float, decided: int) -> tuple:
        if len(state.open) >= self.max_open:
            return True, f"{len(state.open)} unresolved report(s), cap {self.max_open}"
        if decided >= self.min_sample and ratio > self.dismiss_ratio:
            return True, (f"{ratio:.0%} of {decided} decided report(s) dismissed "
                          f"(limit {self.dismiss_ratio:.0%})")
        return False, ""

    def can_report(self, reporter: str, *, now: Optional[float] = None) -> tuple:
        position = self.standing(reporter, now=now)
        return (not position["blocked"]), position["reason"]

    # ---- record ---------------------------------------------------------
    def record_open(self, reporter: str, duel_id: str, *, now: Optional[float] = None) -> None:
        import time as _time
        now = _time.time() if now is None else float(now)
        ok, reason = self.can_report(reporter, now=now)
        if not ok:
            raise DuelRefused(reason)
        self._get(reporter, now).open.add(str(duel_id))

    def record_upheld(self, reporter: str, duel_id: str, *, now: Optional[float] = None) -> None:
        self._decide(reporter, duel_id, True, now)

    def record_dismissed(self, reporter: str, duel_id: str, *, now: Optional[float] = None) -> None:
        self._decide(reporter, duel_id, False, now)

    def _decide(self, reporter: str, duel_id: str, upheld: bool,
                now: Optional[float]) -> None:
        import time as _time
        now = _time.time() if now is None else float(now)
        state = self._get(reporter, now)
        state.open.discard(str(duel_id))
        state.outcomes.append((now, bool(upheld)))

    def snapshot(self, *, now: Optional[float] = None) -> dict:
        return {name: self.standing(name, now=now) for name in sorted(self._reporters)}


__all__ = ["DuelRefused", "StandingLedger", "DEFAULT_MAX_OPEN",
           "DEFAULT_MIN_SAMPLE", "DEFAULT_DISMISS_RATIO", "DEFAULT_WINDOW_SECONDS"]

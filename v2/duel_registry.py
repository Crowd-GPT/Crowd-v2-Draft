"""Coordinator-side duel assignment state.

The aggregator detects that two client deltas diverge, but it does not choose
between them. It opens a duel here. The coordinator assigns an independent
third client, waits for that client's signed verdict, and only then unblocks the
winner. A pending or unassigned duel blocks both deltas from every merge.

This module is in-memory and dependency-free. Persistence belongs to the
coordinator service; the state transitions and validation live here so they are
testable without a database.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Mapping, Optional, Sequence

from .duel import DuelError, DuelPending, DuelVerdict, validate_arbiter
from .duel_standing import DuelRefused
from .protocol import digest_of


class DuelState(str, Enum):
    PENDING = "pending"          # opened, no arbiter yet
    ASSIGNED = "assigned"        # third client selected, verdict not in
    RESOLVED = "resolved"        # signed verdict recorded
    UNRESOLVED = "unresolved"    # no eligible arbiter, or timed out


@dataclass
class DuelCase:
    duel_id: str
    round: int
    base_revision: str
    delta_a: str
    delta_b: str
    author_a: str
    author_b: str
    eval_hash: str
    reason: str
    bf16_band_a: float = 0.0
    bf16_band_b: float = 0.0
    state: DuelState = DuelState.PENDING
    arbiter_id: Optional[str] = None
    verdict: Optional[DuelVerdict] = None
    created_at: float = field(default_factory=time.time)
    resolved_at: Optional[float] = None
    note: str = ""

    def as_record(self) -> dict:
        return {
            "duel_id": self.duel_id, "round": self.round,
            "base_revision": self.base_revision, "delta_a": self.delta_a,
            "delta_b": self.delta_b, "author_a": self.author_a,
            "author_b": self.author_b, "eval_hash": self.eval_hash,
            "reason": self.reason, "state": self.state.value,
            "bf16_band_a": self.bf16_band_a, "bf16_band_b": self.bf16_band_b,
            "arbiter_id": self.arbiter_id,
            "verdict": self.verdict.as_record() if self.verdict else None,
            "created_at": self.created_at, "resolved_at": self.resolved_at,
            "note": self.note,
        }

    def delta_hashes(self) -> tuple[str, str]:
        return self.delta_a, self.delta_b


class DuelRegistry:
    def __init__(self) -> None:
        self._cases: dict[str, DuelCase] = {}
        self._pairs: dict[tuple, str] = {}
        # Duels released by expire_pending(): nobody could arbitrate them in
        # time, so they stop blocking. Kept out of DuelCase so the persisted
        # record format does not change.
        self._expired: set[str] = set()

    # ---- open -----------------------------------------------------------
    def open(self, *, round_no: int, base_revision: str, delta_a: str, delta_b: str,
             author_a: str, author_b: str, eval_hash: str, reason: str,
             bf16_band_a: float = 0.0, bf16_band_b: float = 0.0,
             reporter: str = "", standing=None) -> DuelCase:
        """Open a duel for a claimed divergence.

        ``reporter`` and ``standing`` are optional. When a ledger is supplied the
        claim is priced: a peer holding too many unresolved reports, or whose
        reports are mostly dismissed, is refused before a pair is blocked.
        """
        if delta_a == delta_b:
            raise DuelError("a duel needs two different deltas")
        if author_a == author_b:
            raise DuelError("a duel needs two different authors")
        if not delta_a or not delta_b:
            raise DuelError("delta hashes must be non-empty")
        if standing is not None and reporter:
            allowed, why = standing.can_report(reporter)
            if not allowed:
                raise DuelRefused(why)
        pair = (int(round_no), str(base_revision), tuple(sorted((delta_a, delta_b))))
        existing = self._pairs.get(pair)
        if existing and existing in self._cases:
            return self._cases[existing]
        duel_id = digest_of({"schema": "duel-1", "round": int(round_no),
                             "base": str(base_revision), "deltas": list(pair[2])})
        case = DuelCase(
            duel_id=duel_id, round=int(round_no), base_revision=str(base_revision),
            delta_a=str(delta_a), delta_b=str(delta_b), author_a=str(author_a),
            author_b=str(author_b), eval_hash=str(eval_hash), reason=str(reason),
            bf16_band_a=float(bf16_band_a), bf16_band_b=float(bf16_band_b),
        )
        self._cases[duel_id] = case
        self._pairs[pair] = duel_id
        if standing is not None and reporter:
            standing.record_open(reporter, duel_id)
        return case

    def load_record(self, record: Mapping) -> DuelCase:
        """Rebuild a case from its persisted ``as_record`` form."""
        verdict_data = record.get("verdict")
        verdict = DuelVerdict(**verdict_data) if verdict_data else None
        case = DuelCase(
            duel_id=str(record["duel_id"]), round=int(record["round"]),
            base_revision=str(record["base_revision"]),
            delta_a=str(record["delta_a"]), delta_b=str(record["delta_b"]),
            author_a=str(record["author_a"]), author_b=str(record["author_b"]),
            eval_hash=str(record["eval_hash"]), reason=str(record.get("reason", "")),
            bf16_band_a=float(record.get("bf16_band_a", 0.0)),
            bf16_band_b=float(record.get("bf16_band_b", 0.0)),
            state=DuelState(record.get("state", "pending")),
            arbiter_id=record.get("arbiter_id"),
            verdict=verdict,
            created_at=float(record.get("created_at") or time.time()),
            resolved_at=record.get("resolved_at"),
            note=str(record.get("note", "")),
        )
        self._cases[case.duel_id] = case
        self._pairs[(case.round, case.base_revision,
                     tuple(sorted((case.delta_a, case.delta_b))))] = case.duel_id
        return case

    # ---- assignment -----------------------------------------------------
    def assign(self, duel_id: str, arbiter_id: str, trust_score: float = 1.0) -> DuelCase:
        case = self.get(duel_id)
        if case.state is DuelState.RESOLVED:
            raise DuelError("duel is already resolved")
        validate_arbiter(arbiter_id=arbiter_id, author_a=case.author_a,
                         author_b=case.author_b, trust_score=trust_score)
        case.arbiter_id = str(arbiter_id)
        case.state = DuelState.ASSIGNED
        case.note = ""
        return case

    def assign_auto(self, duel_id: str, candidates: Mapping[str, float]) -> DuelCase:
        """Pick the lowest-id independent candidate with trust score 1.

        Deterministic assignment matters: every coordinator replica must pick the
        same arbiter from the same candidate map.
        """
        case = self.get(duel_id)
        if case.state is DuelState.RESOLVED:
            return case
        eligible = sorted(
            (str(node), float(trust)) for node, trust in candidates.items()
            if str(node) not in (case.author_a, case.author_b) and float(trust) >= 1.0
        )
        if not eligible:
            case.state = DuelState.UNRESOLVED
            case.arbiter_id = None
            case.note = "no_independent_arbiter"
            return case
        return self.assign(duel_id, eligible[0][0], eligible[0][1])

    # ---- resolution -----------------------------------------------------
    def resolve(self, verdict: DuelVerdict) -> DuelCase:
        case = self.get(delta_a=verdict.delta_a, delta_b=verdict.delta_b,
                        round_no=verdict.round, base_revision=verdict.base_revision)
        if case.state is DuelState.RESOLVED:
            return case
        if case.state is not DuelState.ASSIGNED:
            raise DuelPending("duel has no assigned arbiter yet")
        if verdict.arbiter_id != case.arbiter_id:
            raise DuelError("verdict comes from a different arbiter")
        if not verdict.arbiter_independent:
            raise DuelError("verdict arbiter is not independent")
        if verdict.eval_hash != case.eval_hash:
            raise DuelError("verdict used a different eval set")
        if verdict.status != "resolved":
            raise DuelError("verdict is not in the resolved state")
        if (verdict.delta_a, verdict.delta_b) != (case.delta_a, case.delta_b):
            raise DuelError("verdict delta order differs from the duel case")
        if verdict.winner not in ("a", "b", "both", "none"):
            raise DuelError("verdict has an unknown winner")
        case.verdict = verdict
        case.state = DuelState.RESOLVED
        case.resolved_at = time.time()
        case.note = verdict.reason
        return case

    # ---- queries --------------------------------------------------------
    def get(self, duel_id: str = "", delta_a: str = "", delta_b: str = "",
            round_no: Optional[int] = None, base_revision: Optional[str] = None) -> DuelCase:
        if duel_id:
            if duel_id not in self._cases:
                raise KeyError(f"unknown duel {duel_id}")
            return self._cases[duel_id]
        if delta_a and delta_b:
            key = (int(round_no) if round_no is not None else -1,
                   str(base_revision) if base_revision is not None else "",
                   tuple(sorted((delta_a, delta_b))))
            if key in self._pairs:
                return self._cases[self._pairs[key]]
        raise KeyError("duel not found")

    def cases(self, round_no: Optional[int] = None) -> list[DuelCase]:
        values = [c for c in self._cases.values()
                  if round_no is None or c.round == int(round_no)]
        return sorted(values, key=lambda c: c.duel_id)

    def expire_pending(self, *, timeout_s: float, now: Optional[float] = None) -> list[str]:
        """Release duels nobody could arbitrate within `timeout_s`.

        `UNRESOLVED` counted as blocking, so a pair whose third arbiter never
        arrived stayed out of every merge forever -- safe, and a free way to
        stall an honest pair. Liveness wins after a deadline: the pair is
        released and each delta is judged by the gate alone. The ids are
        returned so the coordinator can mark them in its own store.
        """
        if float(timeout_s) <= 0:
            return []
        now_ts = time.time() if now is None else float(now)
        released: list[str] = []
        for case in self.cases():
            if case.state not in (DuelState.PENDING, DuelState.ASSIGNED, DuelState.UNRESOLVED):
                continue
            if now_ts - float(case.created_at) < float(timeout_s):
                continue
            self._expired.add(case.duel_id)
            case.note = (case.note or "") + f"expired after {float(timeout_s):.0f}s without a verdict"
            released.append(case.duel_id)
        return sorted(released)

    def blocked_delta_hashes(self, round_no: Optional[int] = None) -> set[str]:
        out: set[str] = set()
        for case in self.cases(round_no):
            if case.state in (DuelState.PENDING, DuelState.ASSIGNED, DuelState.UNRESOLVED):
                if case.duel_id in self._expired:
                    continue
                out.update(case.delta_hashes())
        return out

    def loser_delta_hashes(self, round_no: Optional[int] = None) -> set[str]:
        out: set[str] = set()
        for case in self.cases(round_no):
            if case.state is not DuelState.RESOLVED or case.verdict is None:
                continue
            if case.verdict.winner == "a":
                out.add(case.delta_b)
            elif case.verdict.winner == "b":
                out.add(case.delta_a)
            elif case.verdict.winner == "none":
                out.update(case.delta_hashes())
        return out

    def winner(self, duel_id: str) -> str:
        case = self.get(duel_id)
        if case.state is not DuelState.RESOLVED or case.verdict is None:
            raise DuelPending("duel is not resolved")
        return case.verdict.winner

    def pending_cases(self, round_no: Optional[int] = None) -> list[DuelCase]:
        return [c for c in self.cases(round_no)
                if c.state in (DuelState.PENDING, DuelState.ASSIGNED, DuelState.UNRESOLVED)]


__all__ = ["DuelCase", "DuelRegistry", "DuelState"]

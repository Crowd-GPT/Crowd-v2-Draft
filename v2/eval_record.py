"""Content-addressed evaluation evidence, so a verdict has to show its work.

PR #9 made a shard's gate state a consequence of its verdicts: the signed
``ShardResult`` now carries one ``GateVerdict`` per delta, and
``verify_attestation`` checks that the declared state matches them. What it
could not check is the verdict itself. Every verdict names an ``eval_hash``,
and nothing tied that hash to the numbers the verdict came from — a worker
could publish "accepted, gain 0.01, 8 windows" with a hash of its choosing and
the attestation would verify, because it only proves the claim is *consistent
with itself*.

An evaluation record closes that. ``eval_hash`` becomes the content hash of the
record it describes: the base and candidate window values, the floor, sigmas,
minimum window count and bf16 band that ``judge_delta`` used. A record is small
— the windows, not the weights — so a peer can fetch it from the object store,
recompute the hash, re-run the arithmetic, and get either the same verdict or a
mismatch. That is what makes "no harmful delta is merged" checkable rather than
attested.

The record deliberately does not contain the weights. Binding it to the base is
done with ``base_hash`` (the published state hash) and to the delta with
``delta_hash``, both already in the wire format, so the record is a few hundred
bytes and can be published once per delta without a second blob store.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Mapping, Optional, Sequence

from .gate import (
    DEFAULT_FLOOR, DEFAULT_SIGMAS, MIN_PAIRED_WINDOWS, GateVerdict, judge_delta,
)
from .protocol import digest_of

__all__ = [
    "EvaluationRecord",
    "RecordError",
    "build_record",
    "recompute_verdict",
    "verify_attestation_records",
    "verify_record",
]

SCHEMA = "crowd-v2-eval-record/1"


class RecordError(ValueError):
    """An evaluation record does not support the verdict that cites it."""


def _windows(values: Sequence[float], what: str) -> list:
    out = []
    for value in values:
        try:
            number = float(value)
        except (TypeError, ValueError):
            raise RecordError(f"{what} window is not a number: {value!r}")
        if number != number or number in (float("inf"), float("-inf")):
            raise RecordError(f"{what} window is not finite: {value!r}")
        out.append(number)
    return out


@dataclass(frozen=True)
class EvaluationRecord:
    """The inputs a verdict was computed from, addressed by their own hash."""

    delta_hash: str
    base_hash: str
    base_windows: tuple
    candidate_windows: tuple
    eval_hash: str
    codec: str = "bf16"
    bf16_band: float = 0.0
    floor: float = DEFAULT_FLOOR
    sigmas: float = DEFAULT_SIGMAS
    min_windows: int = MIN_PAIRED_WINDOWS
    window_ids: tuple = ()
    schema: str = SCHEMA

    def payload(self) -> dict:
        """Everything the hash commits to, and nothing else."""
        return {
            "schema": self.schema,
            "deltaHash": self.delta_hash,
            "baseHash": self.base_hash,
            "codec": self.codec,
            "baseWindows": list(self.base_windows),
            "candidateWindows": list(self.candidate_windows),
            "bf16Band": self.bf16_band,
            "floor": self.floor,
            "sigmas": self.sigmas,
            "minWindows": self.min_windows,
            "windowIds": list(self.window_ids),
        }

    def computed_hash(self) -> str:
        return digest_of(self.payload())

    def as_dict(self) -> dict:
        out = self.payload()
        out["evalHash"] = self.eval_hash
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "EvaluationRecord":
        try:
            return cls(
                delta_hash=str(data["deltaHash"]),
                base_hash=str(data["baseHash"]),
                base_windows=tuple(float(v) for v in data["baseWindows"]),
                candidate_windows=tuple(float(v)
                                        for v in data["candidateWindows"]),
                eval_hash=str(data["evalHash"]),
                codec=str(data.get("codec", "bf16")),
                bf16_band=float(data.get("bf16Band", 0.0)),
                floor=float(data.get("floor", DEFAULT_FLOOR)),
                sigmas=float(data.get("sigmas", DEFAULT_SIGMAS)),
                min_windows=int(data.get("minWindows", MIN_PAIRED_WINDOWS)),
                window_ids=tuple(data.get("windowIds") or ()),
                schema=str(data.get("schema", SCHEMA)),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise RecordError(f"unreadable evaluation record: {exc}")

    def verdict(self) -> GateVerdict:
        """Re-run the gate on this record's own numbers."""
        return judge_delta(
            self.delta_hash,
            self.base_windows,
            self.candidate_windows,
            eval_hash=self.eval_hash,
            bf16_band=self.bf16_band,
            sigmas=self.sigmas,
            floor=self.floor,
            min_windows=self.min_windows,
        )


def build_record(delta_hash: str, base_hash: str,
                 base_windows: Sequence[float],
                 candidate_windows: Sequence[float], *,
                 codec: str = "bf16", bf16_band: float = 0.0,
                 floor: float = DEFAULT_FLOOR, sigmas: float = DEFAULT_SIGMAS,
                 min_windows: int = MIN_PAIRED_WINDOWS,
                 window_ids: Optional[Sequence[str]] = None) -> EvaluationRecord:
    """Build a record and let its hash be the hash of its contents.

    The two window sequences must cover the same windows: comparing a candidate
    against a different set of windows is not a paired comparison, and letting
    it through would make every downstream number meaningless.
    """
    base = tuple(_windows(base_windows, "base"))
    candidate = tuple(_windows(candidate_windows, "candidate"))
    if len(base) != len(candidate):
        raise RecordError(
            f"paired windows must have equal length, got {len(base)} and "
            f"{len(candidate)}")
    if not base:
        raise RecordError("an evaluation record needs at least one window")
    record = EvaluationRecord(
        delta_hash=str(delta_hash), base_hash=str(base_hash),
        base_windows=base, candidate_windows=candidate, eval_hash="",
        codec=str(codec), bf16_band=float(bf16_band), floor=float(floor),
        sigmas=float(sigmas), min_windows=int(min_windows),
        window_ids=tuple(window_ids or ()),
    )
    return replace(record, eval_hash=record.computed_hash())


def verify_record(record: EvaluationRecord, *,
                  delta_hash: Optional[str] = None,
                  base_hash: Optional[str] = None) -> EvaluationRecord:
    """Check that a record is what it claims to be, and who it is about."""
    if not isinstance(record, EvaluationRecord):
        raise RecordError("expected an EvaluationRecord")
    if record.schema != SCHEMA:
        raise RecordError(f"unsupported record schema {record.schema!r}")
    if record.eval_hash != record.computed_hash():
        raise RecordError(
            "eval_hash does not match the record contents: the windows or "
            "parameters were changed after the verdict was signed")
    if delta_hash is not None and record.delta_hash != delta_hash:
        raise RecordError(
            f"record is about delta {record.delta_hash}, not {delta_hash}")
    if base_hash is not None and record.base_hash != base_hash:
        raise RecordError(
            f"record was evaluated against {record.base_hash}, not {base_hash}")
    if len(record.base_windows) != len(record.candidate_windows):
        raise RecordError("record's window sequences are not paired")
    if not record.base_windows:
        raise RecordError("record has no windows")
    return record


def recompute_verdict(record: EvaluationRecord, verdict: GateVerdict) -> GateVerdict:
    """Re-run the gate and require it to produce the verdict that was cited.

    Exact equality is the right bar here: the gate is deterministic float
    arithmetic over the same inputs, so any difference is tampering or a
    different code path, not rounding.
    """
    verify_record(record, delta_hash=verdict.delta_hash)
    fresh = record.verdict()
    if fresh.as_record() != verdict.as_record():
        differing = sorted(
            key for key in fresh.as_record()
            if fresh.as_record().get(key) != verdict.as_record().get(key))
        raise RecordError(
            f"verdict does not match its evaluation record (differs in "
            f"{', '.join(differing)})")
    return fresh


def verify_attestation_records(verdicts: Mapping[str, Mapping[str, Any]],
                               records: Mapping[str, EvaluationRecord]) -> int:
    """Anchor every published verdict to a record that reproduces it.

    ``records`` is keyed by ``eval_hash``. A verdict whose hash has no record is
    refused rather than skipped: the whole point is that a verdict without
    evidence is an assertion, which is the bug this exists to prevent.
    """
    checked = 0
    for delta_hash, published in sorted(verdicts.items()):
        if not isinstance(published, Mapping):
            raise RecordError(f"verdict for {delta_hash} is not a record")
        try:
            eval_hash = str(published["eval_hash"])
        except KeyError:
            raise RecordError(f"verdict for {delta_hash} names no eval_hash")
        record = records.get(eval_hash)
        if record is None:
            raise RecordError(
                f"verdict for {delta_hash} cites eval_hash {eval_hash[:12]}… "
                f"but no evaluation record with that hash was published")
        recompute_verdict(record, GateVerdict(**dict(published)))
        checked += 1
    return checked



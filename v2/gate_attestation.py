"""Per-delta gate attestation: make ``gate_state`` a consequence, not a claim.

v1 shipped an evaluator hook (``set_replay_evaluator``) with a definition and no
call site, so deltas were merged without ever being measured. The v2 draft fixed
the evaluator but left the same hole in the record format: ``ShardResult``
carried ``gate_state`` as a free-form label, ``apply_round`` defaulted it to the
reassuring value ``"measured"``, and the signed record therefore attested to a
measurement that nobody could check. A single word in a payload is not evidence.

This module replaces the word with something a reader can recompute:

- every delta the shard judged carries its own verdict (accepted, gain, margin,
  window count, eval hash), so a witness can see what was measured and on which
  eval slice;
- ``gate_state`` is *derived* from those verdicts — ``measured`` when every
  delta the shard admitted was measured, ``degraded`` when some were not,
  ``unmeasured`` when none were — and a declared label that the evidence does
  not support is refused rather than published;
- ``verdict_root`` commits to the whole set, so a record whose verdicts were
  edited after signing fails verification.

The accounting is deliberately conservative. It counts the deltas a shard
*admitted*, not only the ones that survived duel filtering into the mean, so a
delta held back by a duel still has to be measured to keep the label. Being
pessimistic here costs a ``degraded`` label; being optimistic would recreate the
bug.

Records signed before this existed carry no verdicts. They keep the ``v2-1``
``verdict_root`` formula byte for byte, and :func:`verify_attestation` treats
them as unattested unless the caller says it accepts that.
"""
from __future__ import annotations

from typing import Any, Mapping, Optional

from .eval_record import verify_attestation_records
from .gate import GateVerdict
from .protocol import ProtocolError, digest_of

GATE_STATES = ("measured", "unmeasured", "degraded")


class AttestationError(ProtocolError):
    """A shard record does not support the gate state it declares."""


def build_attestation(verdicts: Mapping[str, GateVerdict]) -> dict[str, dict]:
    """The per-delta records that a shard result publishes."""
    return {str(h): v.as_record() for h, v in sorted(verdicts.items())}


def derive_gate_state(verdicts: Mapping[str, Mapping[str, Any]]) -> str:
    """What the verdicts support, over the deltas the shard admitted."""
    admitted = [v for v in verdicts.values() if bool(v.get("accepted"))]
    if not admitted:
        return "measured"
    measured = sum(1 for v in admitted if bool(v.get("measured")))
    if measured == len(admitted):
        return "measured"
    if measured:
        return "degraded"
    return "unmeasured"


def attestation_root(*, round_no: int, gate_state: str,
                     verdicts: Optional[Mapping[str, Any]] = None) -> str:
    """The root a shard result publishes over its own gate evidence.

    Defined over fields the signed result already carries, so a reader holding
    the record can recompute it without any other artifact.
    """
    body: dict[str, Any] = {"round": int(round_no), "gate": str(gate_state)}
    if verdicts:
        body["verdicts"] = {str(h): dict(verdicts[h]) for h in sorted(verdicts)}
    return digest_of(body)


def legacy_root(record: Mapping[str, Any]) -> Optional[str]:
    """The ``v2-1`` root, for records that predate attestation.

    Returns ``None`` when the record does not carry the lists that formula
    commits to, which is the case for a bare :class:`~v2.protocol.ShardResult`.
    """
    keys = ("round", "merged", "blocked", "losers", "gate_state")
    if not all(k in record for k in keys):
        return None
    return digest_of({
        "round": int(record["round"]),
        "merged": list(record["merged"]),
        "blocked": list(record["blocked"]),
        "losers": list(record["losers"]),
        "gate": str(record["gate_state"]),
    })


def verify_attestation(record: Mapping[str, Any], *,
                       allow_unattested: bool = False,
                       records: Optional[Mapping[str, Any]] = None) -> str:
    """Check a shard record's gate evidence and return the derived state.

    Raises :class:`AttestationError` naming the delta or field that does not
    support the record's claim. Anything reading a published shard result can
    call this, so "measured" becomes a property of the payload rather than a
    string the author typed.
    """
    state = str(record.get("gate_state", ""))
    if state not in GATE_STATES:
        raise AttestationError(f"unknown gate_state {state!r}")
    if "verdict_root" not in record:
        raise AttestationError("record has no verdict_root")

    verdicts = dict(record.get("verdicts") or {})
    if not verdicts:
        if not allow_unattested:
            raise AttestationError(
                "record carries no per-delta verdicts; its gate state is a "
                "claim, not evidence")
        root = legacy_root(record)
        if root is not None and root != record["verdict_root"]:
            raise AttestationError("verdict_root does not match a v2-1 record")
        return state

    for h, verdict in verdicts.items():
        if not isinstance(verdict, Mapping):
            raise AttestationError(f"verdict for {h} is not a mapping")
        if str(verdict.get("delta_hash", h)) != h:
            raise AttestationError(f"verdict for {h} names another delta")
        for key in ("accepted", "measured"):
            if key not in verdict:
                raise AttestationError(f"verdict for {h} has no {key}")

    derived = derive_gate_state(verdicts)
    if derived != state:
        raise AttestationError(
            f"gate_state is {state!r} but the verdicts support {derived!r}")

    root = attestation_root(round_no=int(record.get("round", 0)),
                            gate_state=state, verdicts=verdicts)
    if root != record["verdict_root"]:
        raise AttestationError("verdict_root does not commit to these verdicts")
    if records is not None:
        # Without this the verdicts are consistent with themselves and with
        # nothing else: each names an eval_hash no one can open. With it, every
        # verdict has to be backed by a record whose hash matches and whose
        # arithmetic reproduces the claim.
        verify_attestation_records(verdicts, records)
    return derived


__all__ = [
    "AttestationError", "GATE_STATES", "attestation_root", "build_attestation",
    "derive_gate_state", "legacy_root", "verify_attestation",
]

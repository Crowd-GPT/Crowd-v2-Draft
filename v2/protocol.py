"""Canonical Crowd-v2 wire objects.

This module is deliberately dependency-free: the coordinator must run on a
1 GB VPS without torch, numpy, or the model. It defines the manifest, the
submission, and the shard claim/result records that the aggregators sign.

The rules encoded here are the ones that make mixed-mode cross-checks possible:

- every submission has a mode and a track, and the track policy is enforced;
- a shard result names the exact parameter range, input root, output hash, and
  gate state, so a witness can replay it and the coordinator can compare;
- all hashes are SHA-256 over sorted-key compact JSON, so signatures survive a
  round trip through the database or object storage.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Mapping, Optional, Sequence

from .tracks import Mode, Track, TrackError, validate_mode_track

SCHEMA = "v2-1"
_HEX64 = re.compile(r"^[0-9a-f]{64}$")


class ProtocolError(ValueError):
    """A record violates the v2 wire contract."""


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def digest_of(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def _hex(value: str, field_name: str) -> str:
    if not isinstance(value, str) or not _HEX64.match(value.lower()):
        raise ProtocolError(f"{field_name} must be a 64-character hex digest")
    return value.lower()


def _non_negative(value: int, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ProtocolError(f"{field_name} must be a non-negative integer")
    return value


def _positive(value: int, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ProtocolError(f"{field_name} must be a positive integer")
    return value


def _enum(value: Any, enum_type, field_name: str):
    try:
        return enum_type(value)
    except ValueError as exc:
        raise ProtocolError(f"{field_name} has unknown value {value!r}") from exc


def _payload(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _payload(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_payload(v) for v in value]
    if isinstance(value, (Mode, Track)):
        return value.value
    return value


@dataclass(frozen=True)
class RoundManifest:
    round: int
    base_revision: str
    base_hash: str
    codec: str
    delta_hashes: Sequence[str]
    weights: Mapping[str, float]
    shard_count: int
    witnesses: int
    deadline: float
    eval_hash: str
    created_at: float
    schema: str = SCHEMA
    tracks: Sequence[str] = ("base", "adapter")

    def as_dict(self) -> dict:
        return _payload(asdict(self))

    def content_hash(self) -> str:
        return digest_of({k: v for k, v in self.as_dict().items() if k != "signature"})

    def validate(self) -> "RoundManifest":
        _non_negative(self.round, "round")
        if not isinstance(self.base_revision, str) or not self.base_revision:
            raise ProtocolError("base_revision must be a non-empty string")
        _hex(self.base_hash, "base_hash")
        _hex(self.eval_hash, "eval_hash")
        if not isinstance(self.codec, str) or not self.codec:
            raise ProtocolError("codec must be a non-empty string")
        hashes = tuple(_hex(h, "delta_hash") for h in self.delta_hashes)
        if len(set(hashes)) != len(hashes):
            raise ProtocolError("delta_hashes must be unique")
        if tuple(sorted(hashes)) != hashes:
            raise ProtocolError("delta_hashes must be sorted")
        for h, w in self.weights.items():
            _hex(h, "weights key")
            if not isinstance(w, (int, float)) or isinstance(w, bool) or w < 0:
                raise ProtocolError(f"weight for {h} must be a non-negative number")
        _positive(self.shard_count, "shard_count")
        _positive(self.witnesses, "witnesses")
        if not isinstance(self.deadline, (int, float)) or self.deadline <= 0:
            raise ProtocolError("deadline must be a positive timestamp")
        if not isinstance(self.created_at, (int, float)) or self.created_at <= 0:
            raise ProtocolError("created_at must be a positive timestamp")
        for track in self.tracks:
            _enum(track, Track, "tracks")
        return self


@dataclass(frozen=True)
class Submission:
    submission_id: str
    client_id: str
    round: int
    mode: str
    track: str
    delta_hash: str
    delta_bytes: int
    tokens: int
    steps: int
    loss_mean: Optional[float]
    dtype: str
    device: str
    module_scope: Optional[str] = None
    head_on_gpu: Optional[bool] = None
    signature: str = ""
    schema: str = SCHEMA

    def as_dict(self) -> dict:
        return _payload(asdict(self))

    def content_hash(self) -> str:
        body = {k: v for k, v in self.as_dict().items() if k != "signature"}
        return digest_of(body)

    def validate(self) -> "Submission":
        if not isinstance(self.submission_id, str) or not self.submission_id:
            raise ProtocolError("submission_id must be a non-empty string")
        if not isinstance(self.client_id, str) or not self.client_id:
            raise ProtocolError("client_id must be a non-empty string")
        _non_negative(self.round, "round")
        try:
            mode, track = validate_mode_track(self.mode, self.track)
        except TrackError as exc:
            raise ProtocolError(str(exc)) from exc
        _hex(self.delta_hash, "delta_hash")
        _positive(self.delta_bytes, "delta_bytes")
        _non_negative(self.tokens, "tokens")
        _non_negative(self.steps, "steps")
        if self.loss_mean is not None and not isinstance(self.loss_mean, (int, float)):
            raise ProtocolError("loss_mean must be a number or null")
        if not isinstance(self.dtype, str) or not self.dtype:
            raise ProtocolError("dtype must be a non-empty string")
        if not isinstance(self.device, str) or not self.device:
            raise ProtocolError("device must be a non-empty string")
        if mode is Mode.BACKPROP and self.module_scope is not None:
            raise ProtocolError("backprop submissions cannot declare a module scope")
        if mode is Mode.RELORA and self.module_scope is not None:
            raise ProtocolError("relora submissions are not module-scoped")
        if self.module_scope is not None and not isinstance(self.module_scope, str):
            raise ProtocolError("module_scope must be a string or null")
        if self.head_on_gpu is not None and not isinstance(self.head_on_gpu, bool):
            raise ProtocolError("head_on_gpu must be a boolean or null")
        return self


@dataclass(frozen=True)
class ShardClaim:
    shard_id: str
    round: int
    param_start: int
    param_end: int
    aggregator_id: str
    base_revision: str
    input_root: str
    deadline: float
    signature: str = ""
    schema: str = SCHEMA

    def as_dict(self) -> dict:
        return _payload(asdict(self))

    def content_hash(self) -> str:
        body = {k: v for k, v in self.as_dict().items() if k != "signature"}
        return digest_of(body)

    def validate(self) -> "ShardClaim":
        if not isinstance(self.shard_id, str) or not self.shard_id:
            raise ProtocolError("shard_id must be a non-empty string")
        _non_negative(self.round, "round")
        _non_negative(self.param_start, "param_start")
        _positive(self.param_end, "param_end")
        if self.param_end <= self.param_start:
            raise ProtocolError("param_end must be greater than param_start")
        if not isinstance(self.aggregator_id, str) or not self.aggregator_id:
            raise ProtocolError("aggregator_id must be a non-empty string")
        if not isinstance(self.base_revision, str) or not self.base_revision:
            raise ProtocolError("base_revision must be a non-empty string")
        _hex(self.input_root, "input_root")
        if not isinstance(self.deadline, (int, float)) or self.deadline <= 0:
            raise ProtocolError("deadline must be a positive timestamp")
        return self


@dataclass(frozen=True)
class ShardResult:
    shard_id: str
    round: int
    param_start: int
    param_end: int
    aggregator_id: str
    base_revision: str
    input_root: str
    output_hash: str
    output_bytes: int
    verdict_root: str
    gate_state: str
    signature: str = ""
    schema: str = SCHEMA
    # Per-delta gate verdicts, keyed by delta hash, exactly as published. Empty
    # for records signed before attestation existed, and omitted from the
    # payload in that case so their digests do not change.
    verdicts: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)

    def as_dict(self) -> dict:
        body = _payload(asdict(self))
        if not body.get("verdicts"):
            body.pop("verdicts", None)
        return body

    def content_hash(self) -> str:
        body = {k: v for k, v in self.as_dict().items() if k != "signature"}
        return digest_of(body)

    def validate(self) -> "ShardResult":
        ShardClaim(shard_id=self.shard_id, round=self.round,
                   param_start=self.param_start, param_end=self.param_end,
                   aggregator_id=self.aggregator_id, base_revision=self.base_revision,
                   input_root=self.input_root, deadline=1.0).validate()
        _hex(self.output_hash, "output_hash")
        _positive(self.output_bytes, "output_bytes")
        _hex(self.verdict_root, "verdict_root")
        if self.gate_state not in {"measured", "unmeasured", "degraded"}:
            raise ProtocolError("gate_state must be measured, unmeasured, or degraded")
        if not isinstance(self.verdicts, Mapping):
            raise ProtocolError("verdicts must be a mapping of delta hash to verdict")
        for h, verdict in self.verdicts.items():
            if not isinstance(h, str) or not _HEX64.match(h):
                raise ProtocolError("verdict keys must be delta hashes")
            if not isinstance(verdict, Mapping):
                raise ProtocolError("each verdict must be a mapping")
            for key in ("accepted", "measured"):
                if key not in verdict:
                    raise ProtocolError(f"verdict for {h} has no {key}")
        return self


__all__ = [
    "SCHEMA", "ProtocolError", "RoundManifest", "Submission", "ShardClaim",
    "ShardResult", "canonical_json", "digest_of",
]

"""Sharded running-mean aggregation with duel-aware filtering.

Each trusted aggregator owns a parameter shard. It downloads only that shard's
deltas, computes a token-weighted mean, folds it into a running mean, and
publishes a signed shard hash. The canonical arithmetic is in
``v2.determinism``.

A delta that is part of an unresolved duel is skipped. A resolved duel keeps its
winner and drops its loser. That is how "no harmful delta is ever merged" and
"the aggregator never picks the safer one" become executable rules instead of
comments.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence

from .determinism import (DeterminismError, apply_delta, ema, hash_bits,
                          nesterov_step, weighted_mean)
from .governor import Governor
from .gate_attestation import GATE_STATES, attestation_root, derive_gate_state
from .master_state import MasterState
from .duel_registry import DuelRegistry
from .protocol import ShardResult, digest_of


class ShardError(ValueError):
    """A shard specification or delta does not fit the contract."""


@dataclass(frozen=True)
class ShardSpec:
    shard_id: str
    param_start: int
    param_end: int

    def validate(self) -> "ShardSpec":
        if not self.shard_id:
            raise ShardError("shard_id must be non-empty")
        if self.param_start < 0 or self.param_end <= self.param_start:
            raise ShardError("invalid shard range")
        return self

    @property
    def size(self) -> int:
        return self.param_end - self.param_start


@dataclass(frozen=True)
class DeltaProposal:
    delta_hash: str
    author_id: str
    bits: Sequence[int]
    weight: int = 1

    def validate(self, total_size: int) -> "DeltaProposal":
        if len(self.bits) != total_size:
            raise ShardError(f"delta {self.delta_hash} has {len(self.bits)} values, expected {total_size}")
        if self.weight <= 0:
            raise ShardError("delta weight must be a positive token count")
        return self


@dataclass(frozen=True)
class MergeReport:
    round: int
    base_revision: str
    results: Sequence[ShardResult]
    merged: Sequence[str]
    blocked: Sequence[str]
    losers: Sequence[str]
    base_hash: str
    base_bits: Sequence[int]
    gate_state: str

    def as_record(self) -> dict:
        return {
            "round": self.round, "base_revision": self.base_revision,
            "results": [r.as_dict() for r in self.results],
            "merged": list(self.merged), "blocked": list(self.blocked),
            "losers": list(self.losers), "base_hash": self.base_hash,
            "gate_state": self.gate_state,
        }


class ShardAggregator:
    def __init__(self, spec: ShardSpec, base_bits: Sequence[int], *,
                 beta: float = 0.9, base_revision: str = "",
                 total_size: Optional[int] = None,
                 aggregator_id: str = "shard",
                 momentum: str = "ema",
                 master_dtype: Optional[str] = None) -> None:
        self.spec = spec.validate()
        self.total_size = int(total_size) if total_size is not None else spec.param_end
        if self.total_size < spec.param_end:
            raise ShardError("total_size must cover the shard range")
        self.base_bits = tuple(int(b) for b in base_bits)
        if len(self.base_bits) != spec.size:
            raise ShardError("base shard length does not match spec")
        if not 0.0 <= float(beta) <= 1.0:
            raise ShardError("beta must be in [0, 1]")
        if not base_revision:
            raise ShardError("base_revision must be non-empty")
        if momentum not in {"ema", "nesterov"}:
            raise ShardError("momentum must be 'ema' or 'nesterov'")
        if master_dtype is not None and master_dtype not in {"float32", "float64"}:
            raise ShardError("master_dtype must be None, 'float32' or 'float64'")
        self.beta = float(beta)
        self.momentum = momentum
        self.master_dtype = master_dtype
        self._master: Optional[MasterState] = (
            MasterState(self.base_bits, dtype=master_dtype) if master_dtype else None)
        self.prev_mean_bits: Optional[tuple[int, ...]] = None
        self.base_revision = str(base_revision)
        self.aggregator_id = str(aggregator_id)
        self.running_bits: Optional[tuple[int, ...]] = None
        self.round = 0
        self.last_result: Optional[ShardResult] = None

    def _filter(self, deltas: Sequence[DeltaProposal], round_no: int,
                duels: Optional[DuelRegistry]) -> tuple[list[DeltaProposal], list[str], list[str]]:
        blocked = duels.blocked_delta_hashes(round_no) if duels else set()
        losers = duels.loser_delta_hashes(round_no) if duels else set()
        seen: set[str] = set()
        allowed: list[DeltaProposal] = []
        for d in deltas:
            if d.delta_hash in seen:
                continue
            seen.add(d.delta_hash)
            if d.delta_hash in blocked or d.delta_hash in losers:
                continue
            allowed.append(d)
        return allowed, sorted(blocked), sorted(losers)

    def _resolve_gate(self, gate_state: Optional[str],
                      verdicts: Optional[Mapping[str, Mapping[str, Any]]]
                      ) -> tuple[str, dict[str, dict]]:
        """The gate state to publish, and the per-delta verdicts backing it.

        With no verdicts the caller's label stands, defaulting to ``measured``
        so a record written against the v2-1 format is unchanged. With verdicts
        the label is a consequence of them, and a caller that declares something
        the evidence does not support is refused rather than published.
        """
        if verdicts is None:
            state = "measured" if gate_state is None else str(gate_state)
            if state not in GATE_STATES:
                raise ShardError("unknown gate state")
            return state, {}
        published = {str(h): dict(v) for h, v in verdicts.items()}
        state = derive_gate_state(published)
        if gate_state is not None:
            declared = str(gate_state)
            if declared not in GATE_STATES:
                raise ShardError("unknown gate state")
            if declared != state:
                raise ShardError(
                    f"declared gate_state {declared!r} but the verdicts support "
                    f"{state!r}")
        return state, published

    def apply_round(self, deltas: Sequence[DeltaProposal], round_no: int, *,
                    duels: Optional[DuelRegistry] = None,
                    gate_state: Optional[str] = None,
                    verdicts: Optional[Mapping[str, Mapping[str, Any]]] = None
                    ) -> ShardResult:
        for d in deltas:
            d.validate(self.total_size)
        allowed, blocked, losers = self._filter(deltas, round_no, duels)
        merged = sorted(d.delta_hash for d in allowed)
        gate_state, published = self._resolve_gate(gate_state, verdicts)
        if published:
            # An attested record commits to its own verdicts, so a reader can
            # recompute the root from the payload alone.
            verdict_root = attestation_root(round_no=round_no,
                                            gate_state=gate_state,
                                            verdicts=published)
        else:
            # The v2-1 formula, unchanged, for records with no attestation.
            verdict_root = digest_of({"round": int(round_no), "merged": merged,
                                      "blocked": blocked, "losers": losers,
                                      "gate": gate_state})

        if not allowed:
            output_hash = hash_bits(self.base_bits)
            result = ShardResult(
                shard_id=self.spec.shard_id, round=int(round_no),
                param_start=self.spec.param_start, param_end=self.spec.param_end,
                aggregator_id=self.aggregator_id, base_revision=self.base_revision,
                input_root=digest_of([]), output_hash=output_hash,
                output_bytes=len(self.base_bits) * 2, verdict_root=verdict_root,
                gate_state=gate_state, verdicts=published,
            ).validate()
            self.last_result = result
            return result

        slices = [d.bits[self.spec.param_start:self.spec.param_end] for d in allowed]
        weights = [int(d.weight) for d in allowed]
        mean = weighted_mean(slices, weights)
        # The first observed round takes the mean whole in both conventions.
        # Starting from bf16 zero and applying (1 - beta) would silently shrink
        # the first update by a factor of ten.
        if self.momentum == "ema":
            self.running_bits = mean if self.running_bits is None else ema(
                self.running_bits, mean, self.beta)
            step = self.running_bits
        else:
            prev = self.prev_mean_bits
            step = mean if prev is None else nesterov_step(mean, prev, self.beta)
            self.prev_mean_bits = tuple(mean)
        if self._master is None:
            self.base_bits = apply_delta(self.base_bits, step)
        else:
            # The published bf16 state is derived from an exact accumulator, so
            # a step smaller than half an ulp accumulates instead of vanishing.
            self.base_bits = self._master.apply(step)
        self.round = max(self.round, int(round_no))
        result = ShardResult(
            shard_id=self.spec.shard_id, round=int(round_no),
            param_start=self.spec.param_start, param_end=self.spec.param_end,
            aggregator_id=self.aggregator_id, base_revision=self.base_revision,
            input_root=digest_of(merged), output_hash=hash_bits(self.base_bits),
            output_bytes=len(self.base_bits) * 2, verdict_root=verdict_root,
            gate_state=gate_state, verdicts=published,
        ).validate()
        self.last_result = result
        return result

    def state_hash(self) -> str:
        return hash_bits(self.base_bits)


class ShardedAggregator:
    def __init__(self, specs: Sequence[ShardSpec], base_bits: Sequence[int], *,
                 beta: float = 0.9, base_revision: str = "",
                 aggregator_id: str = "shard", momentum: str = "ema",
                 master_dtype: Optional[str] = None) -> None:
        self.specs = [s.validate() for s in specs]
        total = sum(s.size for s in self.specs)
        self.base_bits = tuple(int(b) for b in base_bits)
        if len(self.base_bits) != total:
            raise ShardError("base length does not match the shard coverage")
        self.base_revision = str(base_revision)
        self.shards: list[ShardAggregator] = []
        offset = 0
        for spec in self.specs:
            if spec.param_start != offset:
                raise ShardError("shards must cover the parameter vector contiguously")
            self.shards.append(ShardAggregator(
                spec, self.base_bits[spec.param_start:spec.param_end],
                beta=beta, base_revision=base_revision, total_size=total,
                aggregator_id=aggregator_id, momentum=momentum,
                master_dtype=master_dtype))
            offset = spec.param_end

    def apply_round(self, deltas: Sequence[DeltaProposal], round_no: int, *,
                    duels: Optional[DuelRegistry] = None,
                    gate_state: Optional[str] = None,
                    verdicts: Optional[Mapping[str, Mapping[str, Any]]] = None,
                    governor: Optional[Governor] = None
                    ) -> MergeReport:
        # One unit of work is one shard: large enough that pacing means
        # something, small enough that a game waiting on us does not wait for a
        # whole round. The governor changes when a shard runs, never what it
        # computes, so the published hash is unaffected either way.
        results = []
        for shard in self.shards:
            if governor is None:
                results.append(shard.apply_round(
                    deltas, round_no, duels=duels, gate_state=gate_state,
                    verdicts=verdicts))
            else:
                with governor.pace():
                    results.append(shard.apply_round(
                        deltas, round_no, duels=duels, gate_state=gate_state,
                        verdicts=verdicts))
        self.base_bits = tuple(b for shard in self.shards for b in shard.base_bits)
        blocked = duels.blocked_delta_hashes(round_no) if duels else set()
        losers = duels.loser_delta_hashes(round_no) if duels else set()
        merged = sorted({d.delta_hash for d in deltas
                         if d.delta_hash not in blocked and d.delta_hash not in losers})
        return MergeReport(
            round=int(round_no), base_revision=self.base_revision,
            results=results, merged=merged, blocked=sorted(blocked),
            losers=sorted(losers), base_hash=hash_bits(self.base_bits),
            base_bits=self.base_bits, gate_state=gate_state,
        )

    def state_hash(self) -> str:
        return hash_bits(self.base_bits)

    def materialize(self) -> tuple[int, ...]:
        return self.base_bits


__all__ = [
    "DeltaProposal", "MergeReport", "ShardAggregator", "ShardError",
    "ShardSpec", "ShardedAggregator",
]

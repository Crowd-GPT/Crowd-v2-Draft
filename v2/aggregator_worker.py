"""Trusted shard worker: gate, duel filter, deterministic EMA, HF publish.

One trusted PC owns one shard. It evaluates each delta with the paired gate,
passes only accepted deltas to ``ShardAggregator``, which also excludes any pair
held by an unresolved duel and any resolved loser. The worker then commits a
signed shard record to Hugging Face under the round's prefix.
"""
from __future__ import annotations

from typing import Callable, Mapping, Optional, Sequence, Union

from .determinism import hash_bits
from .duel_registry import DuelRegistry
from .governor import Governor
from .gate import GateVerdict
from .hf_store import ObjectStore, shard_result_key
from .protocol import canonical_json
from .shard_aggregator import DeltaProposal, ShardAggregator, ShardSpec

GateSource = Union[Mapping[str, GateVerdict], Callable[[DeltaProposal], GateVerdict]]


class AggregatorError(ValueError):
    """The shard worker cannot accept the round."""


class ShardWorker:
    def __init__(self, spec: ShardSpec, base_bits: Sequence[int], *,
                 beta: float = 0.9, base_revision: str,
                 object_store: ObjectStore, aggregator_id: str,
                 total_size: Optional[int] = None,
                 momentum: str = "ema",
                 master_dtype: Optional[str] = None) -> None:
        # The worker is where a round actually runs, so the conventions the
        # merge contract grew in #5 (momentum) and #6 (master precision) have to
        # be reachable from here. They were not: ShardedAggregator accepted both
        # while this class forwarded neither, so a worker could not run the
        # Nesterov convention the measured 306 M runs used, nor keep an fp32
        # master. Defaults are unchanged, because flipping one silently would
        # move every published state hash.
        self.aggregator = ShardAggregator(
            spec, base_bits, beta=beta, base_revision=base_revision,
            total_size=total_size, aggregator_id=aggregator_id,
            momentum=momentum, master_dtype=master_dtype,
        )
        self.object_store = object_store
        self.aggregator_id = str(aggregator_id)

    @property
    def base_bits(self) -> tuple[int, ...]:
        return self.aggregator.base_bits

    def state_hash(self) -> str:
        return hash_bits(self.aggregator.base_bits)

    def _gate(self, proposal: DeltaProposal, gate: GateSource) -> GateVerdict:
        verdict = gate(proposal) if callable(gate) else gate.get(proposal.delta_hash)
        if verdict is None:
            raise AggregatorError(f"missing gate verdict for {proposal.delta_hash}")
        if verdict.delta_hash != proposal.delta_hash:
            raise AggregatorError("gate verdict names a different delta")
        return verdict

    def run_round(self, proposals: Sequence[DeltaProposal], round_no: int, *,
                  gate: GateSource, duels: Optional[DuelRegistry] = None,
                  gate_state: Optional[str] = None,
                  governor: Optional[Governor] = None) -> dict:
        verdicts: dict[str, dict] = {}
        accepted: list[DeltaProposal] = []
        rejected: list[str] = []
        for proposal in proposals:
            # Gating is the CPU-heavy part of a round, so it is paced per
            # delta; the verdicts themselves do not depend on the schedule.
            if governor is not None:
                with governor.pace():
                    verdict = self._gate(proposal, gate)
            else:
                verdict = self._gate(proposal, gate)
            verdicts[proposal.delta_hash] = verdict.as_record()
            if verdict.accepted:
                accepted.append(proposal)
            else:
                rejected.append(proposal.delta_hash)

        blocked = sorted(duels.blocked_delta_hashes(round_no)) if duels else []
        losers = sorted(duels.loser_delta_hashes(round_no)) if duels else []
        merged = sorted(p.delta_hash for p in accepted
                        if p.delta_hash not in blocked and p.delta_hash not in losers)
        # The verdicts the gate just produced are published with the result, so
        # the record supports its gate state instead of asserting it.
        if governor is None:
            result = self.aggregator.apply_round(
                accepted, round_no, duels=duels, gate_state=gate_state,
                verdicts=verdicts)
        else:
            # The merge is one unit; a single-shard worker has no inner loop
            # to pace between, so the governor brackets the whole call.
            with governor.pace():
                result = self.aggregator.apply_round(
                    accepted, round_no, duels=duels, gate_state=gate_state,
                    verdicts=verdicts)
        key = shard_result_key(round_no, self.aggregator.spec.shard_id,
                               self.aggregator_id)
        record = dict(result.as_dict())
        record.update({
            "aggregator_id": self.aggregator_id,
            "merged": merged,
            "rejected": sorted(rejected),
            "blocked": blocked,
            "losers": losers,
            "gate": verdicts,
        })
        commit = self.object_store.commit_batch(
            {key: canonical_json(record).encode("utf-8")},
            message=f"v2 round {round_no} shard {self.aggregator.spec.shard_id} "
                    f"by {self.aggregator_id}",
        )
        return {
            "key": key,
            "revision": str(commit.get("revision") or ""),
            "result": result.as_dict(),
            "merged": merged,
            "rejected": sorted(rejected),
            "blocked": blocked,
            "losers": losers,
            "gate_state": result.gate_state,
            "state_hash": self.state_hash(),
        }


__all__ = ["AggregatorError", "GateSource", "ShardWorker"]

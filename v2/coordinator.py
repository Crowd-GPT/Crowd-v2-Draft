"""Minimal Crowd-v2 coordinator core, without torch.

This is the state machine the HTTP service will wrap: submissions, duel
assignment, signed verdicts, and a sharded merge that refuses to touch a delta
held by an unresolved duel.
"""
from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence

from .determinism import hash_bits
from .duel import DuelVerdict
from .duel_registry import DuelCase, DuelRegistry
from .protocol import Submission
from .shard_manifest import ShardManifest, manifest_from_hashes
from .shard_aggregator import (
    DeltaProposal,
    MergeReport,
    ShardedAggregator,
    ShardSpec,
)


class Coordinator:
    def __init__(self, specs: Sequence[ShardSpec], base_bits: Sequence[int], *,
                 base_revision: str, beta: float = 0.9,
                 momentum: str = "ema",
                 master_dtype: Optional[str] = None) -> None:
        self.base_revision = str(base_revision)
        self.duels = DuelRegistry()
        # The contract grew two conventions (Nesterov outer steps and an fp32
        # master) but the coordinating entry point forwarded neither, so a
        # deployment could not select what it had been told exists.
        self.aggregator = ShardedAggregator(specs, base_bits, beta=beta,
                                            base_revision=base_revision,
                                            momentum=momentum,
                                            master_dtype=master_dtype)
        self.submissions: dict[str, Submission] = {}
        self.round = 0

    # ---- submissions ----------------------------------------------------
    def submit(self, submission: Submission) -> Submission:
        submission.validate()
        if submission.round < self.round:
            raise ValueError("submission is for a closed round")
        existing = self.submissions.get(submission.delta_hash)
        if existing is not None:
            return existing
        self.round = max(self.round, int(submission.round))
        self.submissions[submission.delta_hash] = submission
        return submission

    # ---- duels ----------------------------------------------------------
    def report_divergence(self, *, round_no: int, delta_a: str, delta_b: str,
                          author_a: str, author_b: str, eval_hash: str,
                          reason: str, bf16_band_a: float = 0.0,
                          bf16_band_b: float = 0.0) -> DuelCase:
        for h in (delta_a, delta_b):
            if h not in self.submissions:
                raise KeyError(f"unknown submission {h}")
        return self.duels.open(
            round_no=round_no, base_revision=self.base_revision,
            delta_a=delta_a, delta_b=delta_b, author_a=author_a,
            author_b=author_b, eval_hash=eval_hash, reason=reason,
            bf16_band_a=bf16_band_a, bf16_band_b=bf16_band_b,
        )

    def assign_arbiter(self, duel_id: str, candidates: Mapping[str, float]) -> DuelCase:
        return self.duels.assign_auto(duel_id, candidates)

    def resolve(self, verdict: DuelVerdict) -> DuelCase:
        return self.duels.resolve(verdict)

    def winner(self, duel_id: str) -> str:
        return self.duels.winner(duel_id)

    # ---- merge ----------------------------------------------------------
    def merge(self, deltas: Sequence[DeltaProposal], round_no: int, *,
              gate_state: Optional[str] = None,
              verdicts: Optional[Mapping[str, Mapping[str, Any]]] = None
              ) -> MergeReport:
        return self.aggregator.apply_round(deltas, round_no, duels=self.duels,
                                           gate_state=gate_state,
                                           verdicts=verdicts)

    # ---- verification ---------------------------------------------------
    def shard_manifest(self, round_no: Optional[int] = None) -> ShardManifest:
        """The round root and per-shard proofs, from published shard results.

        A shard whose last result is for this round is committed by that
        result's ``output_hash``; the weights are only hashed for shards that
        have not produced one, so the normal path costs no extra pass.
        """
        # Default to the last round the aggregator actually merged: that is what
        # the published state reflects, and it is what the shard results commit
        # to. `self.round` tracks submissions, which can be ahead of a merge.
        r = (max((s.round for s in self.aggregator.shards), default=0)
             if round_no is None else int(round_no))
        entries = []
        for shard in self.aggregator.shards:
            last = shard.last_result
            digest = (last.output_hash if last is not None and last.round == r
                      else hash_bits(shard.base_bits))
            entries.append((shard.spec.shard_id, shard.spec.param_start,
                            shard.spec.param_end, digest))
        return manifest_from_hashes(r, self.base_revision, entries)

    # ---- status ---------------------------------------------------------
    def status(self, round_no: Optional[int] = None) -> dict:
        r = self.round if round_no is None else int(round_no)
        pending = self.duels.pending_cases(r)
        return {
            "round": r,
            "base_revision": self.base_revision,
            "submissions": len([s for s in self.submissions.values() if s.round == r]),
            "pending_duels": [c.duel_id for c in pending],
            "blocked": sorted(self.duels.blocked_delta_hashes(r)),
            "losers": sorted(self.duels.loser_delta_hashes(r)),
            "base_hash": self.aggregator.state_hash(),
        }


__all__ = ["Coordinator"]

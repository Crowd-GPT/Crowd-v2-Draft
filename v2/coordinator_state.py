"""Coordinator state without model math.

This is the object the FastAPI service wraps. It persists submissions, duel
cases, verdicts, shard results, and manifests in SQLite. It never loads a model
and never loads a model. The delta bytes themselves go to the object store
(Hugging Face in production, memory in tests) under the hash that names them,
so an arbiter can fetch the exact bytes it is asked to judge instead of only
being told how many bytes there were.

Publishing a round is a read-back, not just a write: the manifest is committed,
then fetched again *at the revision the commit returned* and compared with what
the database holds. A store that overwrites a file at head, a truncated upload,
or a client reading a mutable branch instead of the pinned commit all show up
here instead of in a merge three rounds later.
"""
from __future__ import annotations

import json
import time
from typing import Mapping, Optional

from .crosscheck import CrossCheckError, majority_hash
from .duel import DuelPending, DuelVerdict
from .duel_registry import DuelCase, DuelRegistry
from .hf_store import (ObjectStore, StoreError, delta_key, duel_key,
                       manifest_key, round_prefix)
from .protocol import (
    RoundManifest,
    ShardResult,
    Submission,
    canonical_json,
)
from .state_store import SQLiteStore


class CoordinatorState:
    def __init__(self, store: SQLiteStore, object_store: ObjectStore, *,
                 base_revision: str, shard_count: int = 8, witnesses: int = 2,
                 codec: str = "sparseloco-2bit",
                 round_seconds: float = 4 * 3600) -> None:
        self.store = store
        self.object_store = object_store
        self.base_revision = str(base_revision)
        self.shard_count = int(shard_count)
        self.witnesses = int(witnesses)
        self.codec = str(codec)
        self.round_seconds = float(round_seconds)
        self.duels = DuelRegistry()
        for record in self.store.list_duels():
            self.duels.load_record(record)

    # ---- submissions ----------------------------------------------------
    def submit(self, submission: Submission, *, payload: Optional[bytes] = None) -> Submission:
        """Record a submission, and its bytes when the caller has them.

        ``payload`` is optional so a metadata-only path keeps working, but a
        submission with no stored bytes cannot be arbitrated: the duel is then
        structural rather than material. When bytes are supplied they have to
        be exactly ``delta_bytes`` long and hash to ``delta_hash``.
        """
        submission.validate()
        # Blob first: a rejected payload must not leave a submission that
        # claims bytes nobody can fetch.
        if payload is not None:
            self.put_delta(submission.round, submission.delta_hash, payload,
                           expected_bytes=submission.delta_bytes)
        self.store.put_submission(submission)
        return submission

    # ---- delta blobs ----------------------------------------------------
    def put_delta(self, round_no: int, delta_hash: str, payload: bytes, *,
                  expected_bytes: Optional[int] = None) -> dict:
        """Store canonical delta bytes under the hash that names them.

        Rejecting a mismatch here is the whole point: a blob whose content does
        not hash to its key is worse than a missing blob, because a reader would
        trust it.
        """
        import hashlib
        if not isinstance(payload, (bytes, bytearray)):
            raise StoreError("delta payload must be bytes")
        if hashlib.sha256(payload).hexdigest() != delta_hash:
            raise StoreError(
                f"delta bytes do not hash to {delta_hash[:12]}...")
        if expected_bytes is not None and len(payload) != int(expected_bytes):
            raise StoreError(
                f"delta is {len(payload)} bytes but the submission declared "
                f"{expected_bytes}")
        return self.object_store.put_bytes(
            delta_key(int(round_no), delta_hash), bytes(payload),
            message=f"v2 round {round_no} delta {delta_hash[:12]}")

    def fetch_delta(self, round_no: int, delta_hash: str) -> bytes:
        """Read delta bytes back, and refuse a blob that no longer matches."""
        import hashlib
        data = self.object_store.get_bytes(delta_key(int(round_no), delta_hash))
        if hashlib.sha256(data).hexdigest() != delta_hash:
            raise StoreError(
                f"stored delta for {delta_hash[:12]} does not match its hash")
        return data

    def duel_payloads(self, duel_id: str) -> dict:
        """Both sides' bytes, so an arbiter judges data rather than a claim."""
        case = self.duels.get(duel_id=duel_id)
        return {"a": self.fetch_delta(case.round, case.delta_a),
                "b": self.fetch_delta(case.round, case.delta_b)}

    def get_submission(self, delta_hash: str) -> Optional[Submission]:
        return self.store.get_submission(delta_hash)

    def submissions(self, round_no: int) -> list[Submission]:
        return self.store.list_submissions(round_no)

    # ---- duels ----------------------------------------------------------
    def report_divergence(self, *, round_no: int, delta_a: str, delta_b: str,
                          author_a: str, author_b: str, eval_hash: str,
                          reason: str, bf16_band_a: float = 0.0,
                          bf16_band_b: float = 0.0) -> DuelCase:
        for h in (delta_a, delta_b):
            if self.store.get_submission(h) is None:
                raise KeyError(f"unknown submission {h}")
        case = self.duels.open(
            round_no=round_no, base_revision=self.base_revision,
            delta_a=delta_a, delta_b=delta_b, author_a=author_a,
            author_b=author_b, eval_hash=eval_hash, reason=reason,
            bf16_band_a=bf16_band_a, bf16_band_b=bf16_band_b,
        )
        self.store.put_duel(case)
        return case

    def assign_arbiter(self, duel_id: str,
                       candidates: Optional[Mapping[str, float]] = None) -> DuelCase:
        if candidates is None:
            candidates = self.store.node_trust()
        case = self.duels.assign_auto(duel_id, candidates)
        self.store.put_duel(case)
        return case

    def resolve(self, verdict: DuelVerdict) -> DuelCase:
        case = self.duels.resolve(verdict)
        self.store.put_duel(case)
        return case

    def duel(self, duel_id: str) -> dict:
        record = self.store.get_duel(duel_id)
        if record is None:
            raise KeyError(f"unknown duel {duel_id}")
        return record

    def pending_duels(self, round_no: int) -> list[DuelCase]:
        return self.duels.pending_cases(round_no)

    # ---- shard results --------------------------------------------------
    def add_shard_result(self, result: ShardResult) -> dict:
        result.validate()
        self.store.put_shard_result(result)
        results = self.store.list_shard_results(result.round, result.shard_id)
        hashes = [r.output_hash for r in results]
        out = {"shard_id": result.shard_id, "round": result.round,
               "results": len(results), "hashes": hashes}
        if len(hashes) >= 2:
            try:
                winner, dissent = majority_hash(hashes, quorum=2)
                out.update({"majority": winner, "dissent": list(dissent),
                            "status": "ok" if not dissent else "flagged"})
            except CrossCheckError as exc:
                out.update({"majority": None, "dissent": [], "status": str(exc)})
        else:
            out.update({"majority": None, "dissent": [], "status": "pending"})
        return out

    def shard_results(self, round_no: int, shard_id: str) -> list[ShardResult]:
        return self.store.list_shard_results(round_no, shard_id)

    # ---- manifests ------------------------------------------------------
    def publish_manifest(self, *, round_no: int, base_hash: str, eval_hash: str,
                         deadline: Optional[float] = None,
                         tracks: Optional[tuple[str, ...]] = None,
                         verify: bool = True) -> dict:
        subs = self.store.list_submissions(round_no)
        if not subs:
            raise ValueError("cannot publish a round with no submissions")
        delta_hashes = tuple(sorted(s.delta_hash for s in subs))
        weights = {h: max(1, int(s.tokens)) for s in subs
                   for h in [s.delta_hash]}
        tracks = tracks or tuple(sorted({s.track for s in subs}))
        manifest = RoundManifest(
            round=int(round_no), base_revision=self.base_revision,
            base_hash=base_hash, codec=self.codec, delta_hashes=delta_hashes,
            weights=weights, shard_count=self.shard_count,
            witnesses=self.witnesses,
            deadline=float(deadline if deadline is not None
                           else time.time() + self.round_seconds),
            eval_hash=eval_hash, created_at=time.time(), tracks=tuple(tracks),
        ).validate()
        files = {manifest_key(round_no): canonical_json(manifest.as_dict()).encode("utf-8")}
        for case in self.duels.cases(round_no):
            files[duel_key(round_no, case.duel_id)] = canonical_json(case.as_record()).encode("utf-8")
        commit = self.object_store.commit_batch(files, message=f"v2 round {round_no}")
        revision = str(commit.get("revision") or "")
        self.store.put_manifest(manifest, revision)
        out = {"manifest": manifest.as_dict(), "revision": revision,
               "keys": sorted(files)}
        if verify:
            checked = self.verify_round(round_no, revision=revision)
            if not checked["ok"]:
                raise StoreError(
                    f"round {round_no} did not read back from {revision}: "
                    f"content match={checked['content_match']} "
                    f"missing={checked['missing']}")
            out["verified"] = checked
        return out

    def manifest(self, round_no: int) -> Optional[dict]:
        return self.store.get_manifest(round_no)

    def verify_round(self, round_no: int, *,
                     revision: Optional[str] = None) -> dict:
        """Re-read a published round at its pinned revision and check it.

        The revision is the one recorded when the round was committed, never the
        store's default branch: reading a mutable head is exactly the failure
        this exists to catch. Returns a report instead of raising so an auditor
        can collect mismatches across rounds.
        """
        stored = self.store.get_manifest(round_no)
        if stored is None:
            raise KeyError(f"no manifest for round {round_no}")
        payload = dict(stored)
        pinned = str(revision or payload.pop("revision", "") or "")
        if not pinned:
            raise StoreError(f"round {round_no} has no pinned store revision")
        local = RoundManifest(**{k: v for k, v in payload.items() if k != "revision"})
        blob = self.object_store.get_bytes(manifest_key(round_no), revision=pinned)
        try:
            remote = RoundManifest(**json.loads(blob.decode("utf-8")))
            remote.validate()
        except (ValueError, TypeError) as exc:
            raise StoreError(
                f"round {round_no} manifest at {pinned} is unreadable: {exc}") from exc
        content_match = canonical_json(remote.as_dict()) == canonical_json(local.as_dict())
        present = set(self.object_store.list(round_prefix(round_no), revision=pinned))
        expected = {manifest_key(round_no)}
        for case in self.duels.cases(round_no):
            # Only duels that existed when the manifest was written were part of
            # that commit; a duel opened later belongs to a later publication.
            if case.created_at <= local.created_at:
                expected.add(duel_key(round_no, case.duel_id))
        missing = sorted(expected - present)
        return {"round": int(round_no), "revision": pinned,
                "ok": content_match and not missing,
                "content_match": content_match,
                "content_hash": remote.content_hash(),
                "expected_hash": local.content_hash(),
                "files": len(present), "missing": missing}

    # ---- status ---------------------------------------------------------
    def status(self, round_no: int) -> dict:
        subs = self.store.list_submissions(round_no)
        pending = self.duels.pending_cases(round_no)
        return {
            "round": int(round_no),
            "base_revision": self.base_revision,
            "submissions": len(subs),
            "pending_duels": [c.duel_id for c in pending],
            "blocked": sorted(self.duels.blocked_delta_hashes(round_no)),
            "losers": sorted(self.duels.loser_delta_hashes(round_no)),
            "manifest": self.store.get_manifest(round_no),
        }


__all__ = ["CoordinatorState"]

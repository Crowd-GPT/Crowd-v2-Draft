"""Revision pinning is a promise, so it needs code that can keep it.

The store contract says a round manifest names the commit it was built from and
clients fetch from that commit. Two things were missing for that to be true: the
reference store answered every revision with the head of the branch, and nothing
in the coordinator ever read a published round back. These tests pin both halves
-- an old revision still serves the old bytes after an overwrite, and a round
that cannot be read back at its own commit is refused at publish time.
"""
from __future__ import annotations

import hashlib
import unittest

from v2.coordinator_state import CoordinatorState
from v2.determinism import hash_bits, quantize
from v2.hf_store import MemoryObjectStore, StoreError, duel_key, manifest_key
from v2.protocol import RoundManifest, Submission
from v2.state_store import SQLiteStore


def h(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


class TamperingStore(MemoryObjectStore):
    """Serves a manifest whose bytes no longer match what was committed."""

    def get_bytes(self, key, *, revision=None):
        data = super().get_bytes(key, revision=revision)
        if key.endswith("manifest.json"):
            return data.replace(b'"witnesses":2', b'"witnesses":3')
        return data


class HidingStore(MemoryObjectStore):
    """Lists a round as if one of its blobs had never been uploaded."""

    def list(self, prefix="", *, revision=None):
        return [k for k in super().list(prefix, revision=revision)
                if "/duels/" not in k]


def submission(delta_hash: str, author: str, round_no: int = 1) -> Submission:
    return Submission(
        submission_id="s-" + delta_hash[:8], client_id=author, round=round_no,
        mode="backprop", track="base", delta_hash=delta_hash, delta_bytes=16,
        tokens=100, steps=10, loss_mean=3.0, dtype="bf16", device="cuda",
    ).validate()


class RevisionHistoryTest(unittest.TestCase):
    def setUp(self):
        self.store = MemoryObjectStore()

    def test_a_pinned_read_survives_an_overwrite(self):
        first = self.store.put_bytes("v2/x.json", b"one")["revision"]
        second = self.store.put_bytes("v2/x.json", b"two")["revision"]
        self.assertNotEqual(first, second)
        self.assertEqual(self.store.get_bytes("v2/x.json", revision=first), b"one")
        self.assertEqual(self.store.get_bytes("v2/x.json", revision=second), b"two")
        self.assertEqual(self.store.get_bytes("v2/x.json"), b"two")

    def test_an_unknown_revision_is_refused(self):
        with self.assertRaises(StoreError) as caught:
            self.store.get_bytes("v2/x.json", revision="mem-99")
        self.assertIn("unknown revision mem-99", str(caught.exception))

    def test_exists_and_list_resolve_the_revision(self):
        first = self.store.put_bytes("v2/a.json", b"a")["revision"]
        second = self.store.commit_batch({"v2/b.json": b"b"})["revision"]
        self.assertTrue(self.store.exists("v2/a.json", revision=first))
        self.assertFalse(self.store.exists("v2/b.json", revision=first))
        self.assertEqual(self.store.list("v2/", revision=first), ["v2/a.json"])
        self.assertEqual(self.store.list("v2/", revision=second),
                         ["v2/a.json", "v2/b.json"])

    def test_a_batch_is_one_revision(self):
        rev = self.store.commit_batch({"v2/a.json": b"a", "v2/b.json": b"b"})["revision"]
        self.assertEqual(self.store.list("v2/", revision=rev), ["v2/a.json", "v2/b.json"])
        self.assertEqual(self.store.url("v2/a.json", revision=rev),
                         f"memory://{rev}/v2/a.json")

    def test_a_delete_leaves_the_old_revision_readable(self):
        rev = self.store.put_bytes("v2/a.json", b"a")["revision"]
        self.store.delete("v2/a.json")
        self.assertFalse(self.store.exists("v2/a.json"))
        self.assertEqual(self.store.get_bytes("v2/a.json", revision=rev), b"a")


class CoordinatorReadBackTest(unittest.TestCase):
    def _state(self, blobs=None, verify: bool = True):
        store = SQLiteStore(":memory:")
        blobs = blobs if blobs is not None else MemoryObjectStore()
        state = CoordinatorState(store, blobs, base_revision="rev-1",
                                 shard_count=2, witnesses=2)
        self.a, self.b = h("a"), h("b")
        state.submit(submission(self.a, "author-a"))
        state.submit(submission(self.b, "author-b"))
        state.report_divergence(round_no=1, delta_a=self.a, delta_b=self.b,
                                author_a="author-a", author_b="author-b",
                                eval_hash=h("eval"), reason="one_accepted_one_rejected")
        self.blobs = blobs
        self.state = state
        return state

    def _publish(self, verify: bool = True):
        return self.state.publish_manifest(
            round_no=1, base_hash=hash_bits(quantize([0.0] * 8)),
            eval_hash=h("eval"), verify=verify)

    def test_publish_reads_the_round_back_at_its_own_commit(self):
        state = self._state()
        out = self._publish()
        checked = out["verified"]
        self.assertTrue(checked["ok"])
        self.assertEqual(checked["revision"], out["revision"])
        self.assertTrue(checked["content_match"])
        self.assertTrue(out["revision"])
        # the manifest and the duel record that existed when it was written
        self.assertGreaterEqual(checked["files"], 2)
        self.assertEqual(checked["missing"], [])

    def test_the_database_records_the_commit_it_can_be_read_from(self):
        state = self._state()
        out = self._publish()
        self.assertEqual(state.manifest(1)["revision"], out["revision"])

    def test_an_overwrite_at_head_does_not_change_the_pinned_round(self):
        state = self._state()
        out = self._publish()
        pinned = out["revision"]
        original = self.blobs.get_bytes(manifest_key(1), revision=pinned)
        self.blobs.put_bytes(manifest_key(1), b'{"overwritten":true}')
        # the branch now serves someone else's bytes; the commit still holds the round
        self.assertEqual(self.blobs.get_bytes(manifest_key(1)), b'{"overwritten":true}')
        self.assertEqual(self.blobs.get_bytes(manifest_key(1), revision=pinned), original)
        self.assertIn(b'"round":1', original)
        self.assertTrue(state.verify_round(1)["ok"])

    def test_a_tampered_manifest_is_reported_not_swallowed(self):
        state = self._state(blobs=TamperingStore(), verify=False)
        self._publish(verify=False)
        checked = state.verify_round(1)
        self.assertFalse(checked["ok"])
        self.assertFalse(checked["content_match"])
        self.assertNotEqual(checked["content_hash"], checked["expected_hash"])

    def test_publish_refuses_a_round_it_cannot_read_back(self):
        state = self._state(blobs=TamperingStore())
        with self.assertRaises(StoreError) as caught:
            self._publish()
        self.assertIn("did not read back", str(caught.exception))
        self.assertFalse(state.manifest(1) is None)

    def test_a_missing_duel_blob_is_reported(self):
        state = self._state(blobs=HidingStore(), verify=False)
        self._publish(verify=False)
        checked = state.verify_round(1)
        self.assertFalse(checked["ok"])
        self.assertTrue(checked["content_match"])
        self.assertEqual(len(checked["missing"]), 1)
        self.assertIn("/duels/", checked["missing"][0])

    def test_a_duel_opened_after_publishing_is_not_a_missing_file(self):
        state = self._state()
        self._publish()
        state.report_divergence(round_no=1, delta_a=self.a, delta_b=self.b,
                                author_a="author-a", author_b="author-b",
                                eval_hash=h("eval2"), reason="late_report")
        self.assertTrue(state.verify_round(1)["ok"])

    def test_verify_round_needs_a_manifest(self):
        state = self._state()
        with self.assertRaises(KeyError):
            state.verify_round(7)

    def test_verify_round_refuses_a_round_with_no_revision(self):
        state = self._state()
        out = self._publish()
        state.store.put_manifest(RoundManifest(**out["manifest"]), "")
        with self.assertRaises(StoreError) as caught:
            state.verify_round(1)
        self.assertIn("no pinned store revision", str(caught.exception))

    def test_publish_can_skip_the_read_back(self):
        state = self._state()
        out = self._publish(verify=False)
        self.assertNotIn("verified", out)
        self.assertTrue(out["revision"])


if __name__ == "__main__":
    unittest.main()

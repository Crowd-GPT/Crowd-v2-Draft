"""Delta bytes are stored, fetched back, and checked against their own hash.

Before this, a submission carried a hash and a byte count and nothing else: an
arbiter asked to settle a duel could see that two deltas existed but could not
read either one, so a duel was structural — two claims, not two pieces of
evidence. These tests pin the two properties that make storage worth having:
the bytes are addressed by their hash, and a blob that no longer matches its
address is refused rather than returned.
"""
from __future__ import annotations

import hashlib
import unittest

from v2.coordinator_state import CoordinatorState
from v2.hf_store import (MemoryObjectStore, StoreError, delta_key,
                         round_prefix)
from v2.protocol import Submission
from v2.state_store import SQLiteStore

ROUND = 1


def payload(text: str) -> bytes:
    return text.encode()


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def submission(data: bytes, author: str = "peer-1", round_no: int = ROUND) -> Submission:
    return Submission(
        submission_id="s-" + digest(data)[:8], client_id=author, round=round_no,
        mode="backprop", track="base", delta_hash=digest(data),
        delta_bytes=len(data), tokens=100, steps=10, loss_mean=3.0,
        dtype="bf16", device="cuda",
    ).validate()


class BlobCase(unittest.TestCase):
    def setUp(self):
        self.store = SQLiteStore(":memory:")
        self.addCleanup(self.store.close)
        self.objects = MemoryObjectStore()
        self.state = CoordinatorState(self.store, self.objects,
                                      base_revision="rev-1")

class BlobTest(BlobCase):
    def test_bytes_round_trip_under_their_hash(self):
        data = payload("weights")
        self.state.put_delta(ROUND, digest(data), data)
        self.assertEqual(self.state.fetch_delta(ROUND, digest(data)), data)
        self.assertIn(delta_key(ROUND, digest(data)),
                      self.objects.list(round_prefix(ROUND)))

    def test_bytes_that_do_not_hash_to_the_key_are_refused(self):
        data = payload("weights")
        with self.assertRaises(StoreError) as caught:
            self.state.put_delta(ROUND, digest(payload("other")), data)
        self.assertIn("do not hash", str(caught.exception))

    def test_a_wrong_length_is_refused(self):
        data = payload("weights")
        with self.assertRaises(StoreError) as caught:
            self.state.put_delta(ROUND, digest(data), data, expected_bytes=len(data) + 1)
        self.assertIn("declared", str(caught.exception))

    def test_a_non_bytes_payload_is_refused(self):
        with self.assertRaises(StoreError):
            self.state.put_delta(ROUND, digest(b"x"), "not bytes")  # type: ignore[arg-type]

    def test_fetching_an_unknown_delta_fails_loudly(self):
        with self.assertRaises(StoreError):
            self.state.fetch_delta(ROUND, "a" * 64)

    def test_a_tampered_blob_is_refused_not_returned(self):
        data = payload("weights")
        self.state.put_delta(ROUND, digest(data), data)
        key = delta_key(ROUND, digest(data))
        # Rewrite the object behind the key, as a bad actor with write access
        # to the bucket could.
        self.objects.put_bytes(key, payload("tampered"))
        with self.assertRaises(StoreError) as caught:
            self.state.fetch_delta(ROUND, digest(data))
        self.assertIn("does not match its hash", str(caught.exception))


class SubmitTest(BlobCase):
    def test_a_submission_can_carry_its_bytes(self):
        data = payload("weights")
        self.state.submit(submission(data), payload=data)
        self.assertEqual(self.state.fetch_delta(ROUND, digest(data)), data)

    def test_a_metadata_only_submission_still_works(self):
        data = payload("weights")
        self.state.submit(submission(data))
        with self.assertRaises(StoreError):
            self.state.fetch_delta(ROUND, digest(data))

    def test_a_rejected_payload_leaves_no_submission_behind(self):
        data = payload("weights")
        with self.assertRaises(StoreError):
            self.state.submit(submission(data), payload=payload("weights!"))
        self.assertIsNone(self.state.get_submission(digest(data)))


class DuelPayloadTest(BlobCase):
    def open_duel(self):
        a, b = payload("alpha"), payload("beta")
        self.state.submit(submission(a, "peer-1"), payload=a)
        self.state.submit(submission(b, "peer-2"), payload=b)
        case = self.state.report_divergence(
            round_no=ROUND, delta_a=digest(a), delta_b=digest(b),
            author_a="peer-1", author_b="peer-2", eval_hash="e" * 64,
            reason="loss moved in opposite directions")
        return case, a, b

    def test_an_arbiter_can_fetch_both_sides(self):
        case, a, b = self.open_duel()
        self.assertEqual(self.state.duel_payloads(case.duel_id),
                         {"a": a, "b": b})

    def test_an_unknown_duel_is_a_key_error(self):
        with self.assertRaises(KeyError):
            self.state.duel_payloads("duel-does-not-exist")

    def test_a_duel_whose_blob_is_missing_cannot_be_settled(self):
        case, a, _ = self.open_duel()
        self.objects.delete(delta_key(ROUND, digest(a)))
        with self.assertRaises(StoreError):
            self.state.duel_payloads(case.duel_id)


if __name__ == "__main__":
    unittest.main()

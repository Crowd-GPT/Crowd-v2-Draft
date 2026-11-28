"""Sparse transport: bytes, ordering, and what error feedback really buys.

The byte budget is the point of this codec, so the tests pin the wire size
exactly (8-byte header plus 6 bytes per sent element) and the selection order,
because two volunteers must produce byte-identical payloads from the same
delta.

Error feedback is tested for the claim the bench supports: at a fixed budget it
spreads transmission across the vector instead of resending the same slice.
It is *not* tested for beating the budget, because nothing can.
"""
from __future__ import annotations

import json
import unittest

from v2 import determinism as D
from v2 import sparse
from v2.sparse import (
    FeedbackEncoder, SparseDelta, SparseError, decode, encode,
    rounds_until_empty, select_topk,
)

HAS_NUMPY = sparse.np is not None


def bits(values) -> tuple:
    return tuple(D.float_to_bf16_bits(float(v)) for v in values)


@unittest.skipUnless(HAS_NUMPY, "sparse transport needs numpy")
class SelectionTest(unittest.TestCase):
    def test_largest_magnitudes_first_and_indices_ascending(self):
        indices, values = select_topk(
            [0.1, -3.0, 0.2, 2.5, 0.05], 2)
        self.assertEqual(list(indices), [1, 3])
        self.assertAlmostEqual(values[0], -3.0)
        self.assertAlmostEqual(values[1], 2.5)

    def test_ties_break_by_index_so_two_hosts_agree(self):
        indices, _ = select_topk([1.0, 1.0, 1.0, 1.0], 2)
        self.assertEqual(list(indices), [0, 1])

    def test_a_full_budget_sends_everything(self):
        indices, _ = select_topk([0.1, 0.2, 0.3], 3)
        self.assertEqual(list(indices), [0, 1, 2])

    def test_an_empty_budget_sends_nothing(self):
        indices, values = select_topk([0.1, 0.2], 0)
        self.assertEqual(len(indices), 0)
        self.assertEqual(len(values), 0)

    def test_a_budget_beyond_the_vector_is_refused(self):
        with self.assertRaises(SparseError):
            select_topk([0.1, 0.2], 3)
        with self.assertRaises(SparseError):
            select_topk([0.1, 0.2], -1)


@unittest.skipUnless(HAS_NUMPY, "sparse transport needs numpy")
class WireTest(unittest.TestCase):
    def delta(self, keep: int = 2) -> SparseDelta:
        return encode(bits([1.0, -2.0, 0.5, 0.25]), keep)

    def test_the_byte_count_is_the_header_plus_six_each(self):
        delta = self.delta()
        self.assertEqual(delta.count, 2)
        self.assertEqual(delta.wire_bytes, 8 + 6 * 2)
        self.assertAlmostEqual(delta.ratio, 20 / (2 * 4))

    def test_payloads_round_trip_through_bytes(self):
        delta = self.delta()
        again = SparseDelta.from_bytes(delta.to_bytes())
        self.assertEqual(list(again.indices), list(delta.indices))
        self.assertEqual(list(again.values), list(delta.values))
        self.assertEqual(again.size, delta.size)

    def test_a_truncated_payload_is_refused(self):
        raw = self.delta().to_bytes()
        with self.assertRaises(SparseError):
            SparseDelta.from_bytes(raw[:-1])
        with self.assertRaises(SparseError):
            SparseDelta.from_bytes(raw[:4])

    def test_json_round_trip_keeps_the_delta(self):
        delta = self.delta()
        text = json.dumps(delta.as_dict())
        again = SparseDelta.from_dict(json.loads(text))
        self.assertEqual(list(again.indices), list(delta.indices))
        self.assertEqual(again.wire_bytes, delta.wire_bytes)

    def test_decoding_fills_the_vector_with_zeros(self):
        delta = encode(bits([0.0, 3.0, 0.0, 0.0]), 1)
        values = decode(delta)
        self.assertEqual(list(values.shape), [4])
        self.assertEqual(values[1], 3.0)
        self.assertEqual(values[0], 0.0)
        self.assertEqual(values[3], 0.0)

    def test_a_full_budget_reproduces_the_published_bits(self):
        original = [1.0, -2.0, 0.5, 0.25]
        delta = encode(bits(original), 4)
        values = decode(delta)
        self.assertEqual(list(values), list(D.dequantize(bits(original))))


@unittest.skipUnless(HAS_NUMPY, "sparse transport needs numpy")
class ValidationTest(unittest.TestCase):
    def valid(self) -> dict:
        return {"size": 4, "indices": [0, 2], "values": [1, 2]}

    def test_the_good_shape_validates(self):
        SparseDelta(**self.valid()).validate()

    def test_bad_fields_are_refused(self):
        cases = [
            {"size": 0},
            {"size": 4, "indices": [0], "values": [1, 2]},
            {"size": 4, "indices": [2, 0], "values": [1, 2]},
            {"size": 4, "indices": [0, 0], "values": [1, 2]},
            {"size": 4, "indices": [0, 9], "values": [1, 2]},
            {"size": 4, "indices": [-1, 0], "values": [1, 2]},
            {"size": 4, "indices": [0, 1], "values": [1, 70000]},
            {"size": 4, "indices": [0, 1, 2, 3, 4], "values": [1, 2, 3, 4, 5]},
            {"schema": "crowd-v2-sparse/0"},
        ]
        for case in cases:
            with self.subTest(case=case):
                kwargs = {**self.valid(), **case}
                with self.assertRaises(SparseError):
                    SparseDelta(**kwargs).validate()

    def test_a_count_larger_than_the_vector_is_refused(self):
        indices = list(range(5))
        with self.assertRaises(SparseError):
            SparseDelta(size=4, indices=indices, values=[1] * 5).validate()


@unittest.skipUnless(HAS_NUMPY, "sparse transport needs numpy")
class SweepTest(unittest.TestCase):
    def test_rounds_until_every_element_is_sent(self):
        self.assertEqual(rounds_until_empty(1, 8), 8)
        self.assertEqual(rounds_until_empty(3, 7), 3)
        self.assertEqual(rounds_until_empty(8, 8), 1)

    def test_nonsense_sizes_are_refused(self):
        for keep, size in ((0, 8), (8, 0), (-1, 8)):
            with self.subTest(keep=keep, size=size):
                with self.assertRaises(SparseError):
                    rounds_until_empty(keep, size)


@unittest.skipUnless(HAS_NUMPY, "sparse transport needs numpy")
class FeedbackTest(unittest.TestCase):
    """The measured claim: coverage, not mass, is what feedback changes."""

    def run_encoder(self, feedback: bool, rounds: int = 8, size: int = 64):
        keep = max(1, size // 64)
        values = [1e-5] * size
        encoder = FeedbackEncoder(size) if feedback else None
        seen = set()
        for _ in range(rounds):
            delta = (encoder.encode if encoder else encode)(bits(values), keep)
            seen.update(int(i) for i in sparse.np.ravel(delta.indices))
        return len(seen) / size, encoder

    def test_feedback_covers_more_of_the_vector_at_the_same_budget(self):
        plain_cov, _ = self.run_encoder(False)
        feedback_cov, encoder = self.run_encoder(True)
        self.assertAlmostEqual(plain_cov, 1 / 64, places=6)
        self.assertGreater(feedback_cov, 4 * plain_cov)
        self.assertAlmostEqual(feedback_cov, 8 / 64, places=6)
        self.assertTrue(encoder.rounds == 8)

    def test_the_residual_stays_bounded(self):
        # Everything it could not send is still small; a residual that grew with
        # the round count would mean the encoder is losing the delta, not
        # deferring it.
        size = 64
        encoder = FeedbackEncoder(size)
        for _ in range(8):
            encoder.encode(bits([1e-5] * size), 1)
        self.assertLess(encoder.error_norm(), 1e-3)
        self.assertEqual(encoder.stats()["rounds"], 8)

    def test_a_fresh_encoder_has_no_error(self):
        encoder = FeedbackEncoder(16)
        self.assertEqual(encoder.error_norm(), 0.0)
        self.assertEqual(encoder.rounds, 0)

    def test_nonsense_sizes_are_refused(self):
        for size in (0, -4):
            with self.subTest(size=size):
                with self.assertRaises(SparseError):
                    FeedbackEncoder(size)


if __name__ == "__main__":
    unittest.main()

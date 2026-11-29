"""An `eval_hash` is only worth something if it names the numbers.

PR #9 made a shard's gate state a consequence of its verdicts. It could not make
the verdicts themselves checkable: each one names an `eval_hash`, and nothing
bound that hash to the windows it was computed from, so a worker could publish
"accepted, gain 0.01, 8 windows" plus a hash of its choosing and the attestation
would pass — the claim was internally consistent and externally unfalsifiable.

These tests pin the missing link: the hash is the content hash of the record, a
peer can recompute it, and re-running the gate over the recorded windows
reproduces the verdict exactly or reports the disagreement.
"""
from __future__ import annotations

import json
import unittest

from v2.eval_record import (
    EvaluationRecord, RecordError, build_record, recompute_verdict,
    verify_attestation_records, verify_record,
)
from v2.gate import DEFAULT_FLOOR, DEFAULT_SIGMAS, judge_delta
from v2.gate_attestation import (
    attestation_root, derive_gate_state, verify_attestation,
)
from v2.protocol import canonical_json

DELTA = "a" * 64
BASE = "b" * 64
BASE_WINDOWS = [3.00, 3.10, 3.05, 3.02, 3.08, 3.01]
CAND_WINDOWS = [2.90, 3.00, 2.95, 2.92, 2.98, 2.91]


def record(**kwargs) -> EvaluationRecord:
    kwargs.setdefault("codec", "bf16")
    return build_record(DELTA, BASE, BASE_WINDOWS, CAND_WINDOWS, **kwargs)


class HashingTest(unittest.TestCase):
    def test_the_same_numbers_hash_the_same_way(self):
        self.assertEqual(record().eval_hash, record().eval_hash)

    def test_the_hash_is_sha256_hex(self):
        value = record().eval_hash
        self.assertEqual(len(value), 64)
        int(value, 16)

    def test_every_input_that_changes_the_verdict_changes_the_hash(self):
        base = record()
        variants = {
            "a window": build_record(DELTA, BASE, BASE_WINDOWS[:-1] + [3.5],
                                     CAND_WINDOWS),
            "the band": record(bf16_band=1e-3),
            "the floor": record(floor=DEFAULT_FLOOR / 2),
            "the sigmas": record(sigmas=DEFAULT_SIGMAS + 1),
            "the window count": record(min_windows=8),
            "the delta": build_record("c" * 64, BASE, BASE_WINDOWS,
                                      CAND_WINDOWS),
            "the base": build_record(DELTA, "d" * 64, BASE_WINDOWS,
                                     CAND_WINDOWS),
            "the codec": record(codec="fp16"),
            "the window ids": record(window_ids=("w1", "w2", "w3")),
        }
        for label, other in variants.items():
            with self.subTest(changed=label):
                self.assertNotEqual(base.eval_hash, other.eval_hash)

    def test_floating_point_shape_does_not_change_it(self):
        # Tuples and lists are the same numbers; a peer must not disagree
        # because it deserialised JSON.
        other = build_record(DELTA, BASE, list(BASE_WINDOWS),
                             list(CAND_WINDOWS))
        self.assertEqual(record().eval_hash, other.eval_hash)


class VerdictTest(unittest.TestCase):
    def test_reproducing_the_gate_is_the_whole_point(self):
        rec = record()
        direct = judge_delta(DELTA, BASE_WINDOWS, CAND_WINDOWS,
                             eval_hash=rec.eval_hash)
        self.assertEqual(rec.verdict().as_record(), direct.as_record())

    def test_the_verdict_names_this_record(self):
        rec = record()
        self.assertEqual(rec.verdict().eval_hash, rec.eval_hash)

    def test_a_short_record_measures_nothing(self):
        rec = build_record(DELTA, BASE, [3.0], [2.9])
        verdict = rec.verdict()
        self.assertFalse(verdict.measured)

    def test_the_gate_parameters_travel_with_the_windows(self):
        rec = record(floor=0.5, sigmas=1.0)
        self.assertEqual(recompute_verdict(rec, rec.verdict()).eval_hash,
                         rec.eval_hash)


class VerifyTest(unittest.TestCase):
    def test_a_fresh_record_verifies(self):
        verify_record(record(), delta_hash=DELTA, base_hash=BASE)

    def test_a_tampered_window_is_caught(self):
        rec = record()
        broken = EvaluationRecord(**{**rec.__dict__,
                                     "base_windows": (99.0, *(rec.base_windows[1:]))})
        with self.assertRaises(RecordError):
            verify_record(broken)

    def test_a_record_cannot_be_reused_for_another_delta(self):
        with self.assertRaises(RecordError):
            verify_record(record(), delta_hash="e" * 64)

    def test_a_record_cannot_be_reused_for_another_base(self):
        with self.assertRaises(RecordError):
            verify_record(record(), base_hash="f" * 64)

    def test_an_unpaired_record_is_refused(self):
        with self.assertRaises(RecordError):
            build_record(DELTA, BASE, [3.0, 3.1], [2.9])

    def test_an_empty_record_is_refused(self):
        with self.assertRaises(RecordError):
            build_record(DELTA, BASE, [], [])

    def test_a_non_finite_window_is_refused(self):
        for bad in (float("nan"), float("inf")):
            with self.subTest(value=bad):
                with self.assertRaises(RecordError):
                    build_record(DELTA, BASE, [3.0, bad], [2.9, 2.8])

    def test_a_foreign_schema_is_refused(self):
        rec = record()
        broken = EvaluationRecord(**{**rec.__dict__, "schema": "other/9"})
        with self.assertRaises(RecordError):
            verify_record(broken)

    def test_json_round_trip_keeps_the_hash(self):
        rec = record(window_ids=("w1", "w2"))
        again = EvaluationRecord.from_dict(json.loads(json.dumps(rec.as_dict())))
        self.assertEqual(again.eval_hash, rec.eval_hash)
        verify_record(again, delta_hash=DELTA)


class AttestationAnchorTest(unittest.TestCase):
    def verdicts(self) -> dict:
        rec = record()
        return {DELTA: rec.verdict().as_record()}, {rec.eval_hash: rec}

    def test_a_verdict_whose_record_is_present_is_anchored(self):
        verdicts, records = self.verdicts()
        self.assertEqual(verify_attestation_records(verdicts, records), 1)

    def test_a_verdict_with_no_record_is_refused(self):
        verdicts, _ = self.verdicts()
        with self.assertRaises(RecordError) as caught:
            verify_attestation_records(verdicts, {})
        self.assertIn("no evaluation record", str(caught.exception))

    def test_a_record_that_does_not_match_the_verdict_is_refused(self):
        verdicts, _ = self.verdicts()
        other = build_record(DELTA, BASE, BASE_WINDOWS,
                             [2.0] * len(BASE_WINDOWS))
        with self.assertRaises(RecordError):
            verify_attestation_records(verdicts, {other.eval_hash: other})

    def test_a_verdict_without_a_hash_is_refused(self):
        verdicts, records = self.verdicts()
        del verdicts[DELTA]["eval_hash"]
        with self.assertRaises(RecordError):
            verify_attestation_records(verdicts, records)

    def test_a_record_for_another_delta_is_refused(self):
        verdicts, _ = self.verdicts()
        other = build_record("c" * 64, BASE, BASE_WINDOWS, CAND_WINDOWS)
        bad = dict(verdicts[DELTA])
        bad["eval_hash"] = other.eval_hash
        with self.assertRaises(RecordError):
            verify_attestation_records({DELTA: bad},
                                       {other.eval_hash: other})


class EndToEndAnchorTest(unittest.TestCase):
    """The anchoring has to be a code path, not a helper sitting next to one."""

    def attest(self, rec: EvaluationRecord, *, with_records: bool = True) -> str:
        verdict = rec.verdict()
        verdicts = {verdict.delta_hash: verdict.as_record()}
        state = derive_gate_state(verdicts)
        document = {"round": 1, "gate_state": state, "verdicts": verdicts,
                    "verdict_root": attestation_root(round_no=1, gate_state=state,
                                                     verdicts=verdicts)}
        records = {rec.eval_hash: rec} if with_records else None
        return verify_attestation(document, records=records)

    def test_a_measured_verdict_is_anchored_end_to_end(self):
        rec = record()
        self.assertEqual(rec.verdict().measured, True)
        self.assertEqual(self.attest(rec), "measured")

    def test_an_unmeasured_verdict_is_anchored_end_to_end(self):
        # Two windows is fewer than the gate will judge, and this is the case
        # that caught a NaN in the published record.
        rec = build_record(DELTA, BASE, BASE_WINDOWS[:2], CAND_WINDOWS[:2])
        verdict = rec.verdict()
        self.assertFalse(verdict.measured)
        self.assertEqual(self.attest(rec), "measured")

    def test_anchoring_is_optional_and_additive(self):
        rec = record()
        self.assertEqual(self.attest(rec, with_records=False), "measured")

    def test_an_unmeasured_verdict_carries_no_nan(self):
        rec = build_record(DELTA, BASE, BASE_WINDOWS[:2], CAND_WINDOWS[:2])
        verdict = rec.verdict()
        self.assertEqual(verdict.gain, 0.0)
        self.assertFalse(verdict.measured)
        text = canonical_json(verdict.as_record())
        self.assertNotIn("NaN", text)
        self.assertNotIn("Infinity", text)

    def test_a_swapped_record_is_refused_by_the_attestation(self):
        rec = record()
        other = build_record("c" * 64, BASE, BASE_WINDOWS, CAND_WINDOWS)
        verdict = rec.verdict()
        verdicts = {verdict.delta_hash: verdict.as_record()}
        state = derive_gate_state(verdicts)
        document = {"round": 1, "gate_state": state, "verdicts": verdicts,
                    "verdict_root": attestation_root(round_no=1, gate_state=state,
                                                     verdicts=verdicts)}
        with self.assertRaises(RecordError):
            verify_attestation(document, records={rec.eval_hash: other})


if __name__ == "__main__":
    unittest.main()

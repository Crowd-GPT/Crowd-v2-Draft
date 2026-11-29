"""Gate attestation: a shard record substantiates its gate state.

v1's evaluator hook had no call sites, so deltas were merged unmeasured and
nothing in the record showed it. The v2 draft replaced the hook but kept
``gate_state`` as a single word that the aggregator supplied, defaulting to
``"measured"``. These tests pin the replacement: the state is derived from
per-delta verdicts, a contradicting label is refused, and a published record can
be re-checked from its own contents.
"""
from __future__ import annotations

import hashlib
import json
import unittest

from v2.aggregator_worker import ShardWorker
from v2.determinism import quantize
from v2.gate import GateVerdict, judge_delta
from v2.gate_attestation import (
    AttestationError,
    attestation_root,
    build_attestation,
    derive_gate_state,
    verify_attestation,
)
from v2.hf_store import MemoryObjectStore, shard_result_key
from v2.protocol import ShardResult, digest_of
from v2.shard_aggregator import DeltaProposal, ShardAggregator, ShardError, ShardSpec


def h(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def verdict(name: str, *, measured: bool = True, accepted: bool = True,
            windows: int = 8) -> GateVerdict:
    """A verdict, including states ``judge_delta`` will not emit.

    ``measured=False, accepted=True`` is a coordinator that merges on partial
    evidence. The gate never produces it, but the record format has to describe
    it honestly if a caller does.
    """
    return GateVerdict(delta_hash=name, accepted=accepted,
                       reason="accepted" if accepted else "held_out_regression",
                       gain=0.001, margin=0.002, bf16_band=1e-5,
                       eval_hash=h("eval"), windows=windows, measured=measured)


def proposal(name: str, value: float, n: int = 8) -> DeltaProposal:
    return DeltaProposal(delta_hash=name, author_id="peer",
                         bits=quantize([value] * n), weight=1)


class DerivationTest(unittest.TestCase):
    def test_every_admitted_delta_measured_is_measured(self):
        records = build_attestation({h("a"): verdict(h("a")),
                                     h("b"): verdict(h("b"))})
        self.assertEqual(derive_gate_state(records), "measured")

    def test_one_unmeasured_delta_degrades_the_state(self):
        records = build_attestation({h("a"): verdict(h("a")),
                                     h("b"): verdict(h("b"), measured=False)})
        self.assertEqual(derive_gate_state(records), "degraded")

    def test_no_measured_delta_is_unmeasured(self):
        records = build_attestation({h("a"): verdict(h("a"), measured=False)})
        self.assertEqual(derive_gate_state(records), "unmeasured")

    def test_an_empty_round_is_measured(self):
        # Nothing was admitted, so the state rests on no unmeasured evidence.
        self.assertEqual(derive_gate_state({}), "measured")

    def test_a_rejected_unmeasured_delta_does_not_degrade_the_record(self):
        records = build_attestation({h("a"): verdict(h("a")),
                                     h("b"): verdict(h("b"), measured=False,
                                                     accepted=False)})
        self.assertEqual(derive_gate_state(records), "measured")

    def test_records_are_sorted_and_typed(self):
        records = build_attestation({h("b"): verdict(h("b")),
                                     h("a"): verdict(h("a"))})
        self.assertEqual(list(records), sorted(records))
        self.assertEqual(records[h("a")]["accepted"], True)
        self.assertEqual(records[h("a")]["windows"], 8)
        self.assertEqual(records[h("a")]["eval_hash"], h("eval"))


class RootTest(unittest.TestCase):
    def test_the_root_commits_to_each_verdict(self):
        records = build_attestation({h("a"): verdict(h("a")),
                                     h("b"): verdict(h("b"))})
        root = attestation_root(round_no=1, gate_state="measured",
                                verdicts=records)
        edited = dict(records)
        edited[h("a")] = dict(edited[h("a")], accepted=False)
        self.assertNotEqual(
            attestation_root(round_no=1, gate_state="measured",
                             verdicts=edited), root)

    def test_the_root_depends_on_the_round_and_state(self):
        records = build_attestation({h("a"): verdict(h("a"))})
        base = attestation_root(round_no=1, gate_state="measured",
                                verdicts=records)
        self.assertNotEqual(
            attestation_root(round_no=2, gate_state="measured",
                             verdicts=records), base)
        self.assertNotEqual(
            attestation_root(round_no=1, gate_state="degraded",
                             verdicts=records), base)

    def test_verdict_order_does_not_matter(self):
        records = build_attestation({h("a"): verdict(h("a")),
                                     h("b"): verdict(h("b"))})
        reversed_records = {k: records[k] for k in reversed(list(records))}
        self.assertEqual(
            attestation_root(round_no=1, gate_state="measured",
                             verdicts=records),
            attestation_root(round_no=1, gate_state="measured",
                             verdicts=reversed_records))

    def test_omitting_a_verdict_changes_the_root(self):
        records = build_attestation({h("a"): verdict(h("a")),
                                     h("b"): verdict(h("b"))})
        self.assertNotEqual(
            attestation_root(round_no=1, gate_state="measured",
                             verdicts=records),
            attestation_root(round_no=1, gate_state="measured", verdicts={}))


class VerifyTest(unittest.TestCase):
    def _record(self, names=("a", "b"), measured=True, state=None) -> dict:
        records = build_attestation({h(n): verdict(h(n), measured=measured)
                                     for n in names})
        state = derive_gate_state(records) if state is None else state
        return {
            "round": 4,
            "gate_state": state,
            "verdict_root": attestation_root(
                round_no=4, gate_state=state, verdicts=records),
            "verdicts": records,
        }

    def test_a_supported_record_verifies(self):
        self.assertEqual(verify_attestation(self._record()), "measured")

    def test_a_declared_state_the_verdicts_do_not_support_is_refused(self):
        record = self._record(measured=False)
        record["gate_state"] = "measured"
        with self.assertRaises(AttestationError) as raised:
            verify_attestation(record)
        self.assertIn("unmeasured", str(raised.exception))

    def test_editing_a_verdict_after_signing_is_detected(self):
        record = self._record()
        first = sorted(record["verdicts"])[0]
        record["verdicts"] = dict(record["verdicts"])
        record["verdicts"][first] = dict(record["verdicts"][first],
                                         accepted=False)
        with self.assertRaises(AttestationError) as raised:
            verify_attestation(record)
        self.assertIn("verdict_root", str(raised.exception))

    def test_dropping_a_verdict_after_signing_is_detected(self):
        record = self._record()
        first = sorted(record["verdicts"])[0]
        record["verdicts"] = {k: v for k, v in record["verdicts"].items()
                              if k != first}
        with self.assertRaises(AttestationError):
            verify_attestation(record)

    def test_an_unknown_state_is_refused(self):
        record = self._record()
        record["gate_state"] = "probably_fine"
        with self.assertRaises(AttestationError):
            verify_attestation(record)

    def test_a_verdict_naming_another_delta_is_refused(self):
        record = self._record()
        first = sorted(record["verdicts"])[0]
        record["verdicts"] = dict(record["verdicts"])
        record["verdicts"][first] = dict(record["verdicts"][first],
                                         delta_hash=h("someone-else"))
        with self.assertRaises(AttestationError) as raised:
            verify_attestation(record)
        self.assertIn("another delta", str(raised.exception))

    def test_an_unattested_record_is_refused_by_default(self):
        record = self._record()
        record.pop("verdicts")
        with self.assertRaises(AttestationError) as raised:
            verify_attestation(record)
        self.assertIn("not evidence", str(raised.exception))

    def test_a_record_from_before_attestation_can_be_accepted_explicitly(self):
        merged = [h("a")]
        record = {
            "round": 2, "merged": merged, "blocked": [], "losers": [],
            "gate_state": "measured",
            "verdict_root": digest_of({"round": 2, "merged": merged,
                                       "blocked": [], "losers": [],
                                       "gate": "measured"}),
        }
        self.assertEqual(verify_attestation(record, allow_unattested=True),
                         "measured")
        record["merged"] = merged + [h("b")]
        with self.assertRaises(AttestationError):
            verify_attestation(record, allow_unattested=True)


class AggregatorAttestationTest(unittest.TestCase):
    def _agg(self) -> ShardAggregator:
        return ShardAggregator(ShardSpec("s0", 0, 8), quantize([0.0] * 8),
                               base_revision="rev-1", total_size=8,
                               aggregator_id="agg1")

    def test_verdicts_are_published_and_the_state_derived(self):
        agg = self._agg()
        verdicts = build_attestation({h("a"): verdict(h("a"))})
        result = agg.apply_round([proposal(h("a"), 0.1)], 1, verdicts=verdicts)
        self.assertEqual(result.gate_state, "measured")
        self.assertEqual(dict(result.verdicts)[h("a")]["windows"], 8)
        self.assertEqual(verify_attestation(result.as_dict()), "measured")

    def test_merging_partial_evidence_records_it(self):
        agg = self._agg()
        verdicts = build_attestation({h("a"): verdict(h("a"), measured=False)})
        result = agg.apply_round([proposal(h("a"), 0.1)], 1, verdicts=verdicts)
        self.assertEqual(result.gate_state, "unmeasured")
        self.assertEqual(verify_attestation(result.as_dict()), "unmeasured")

    def test_a_contradicting_label_is_refused(self):
        agg = self._agg()
        verdicts = build_attestation({h("a"): verdict(h("a"))})
        with self.assertRaises(ShardError) as raised:
            agg.apply_round([proposal(h("a"), 0.1)], 1, gate_state="unmeasured",
                            verdicts=verdicts)
        self.assertIn("verdicts support", str(raised.exception))
        self.assertEqual(agg.round, 0)  # nothing was applied

    def test_an_agreeing_label_is_accepted(self):
        agg = self._agg()
        verdicts = build_attestation({h("a"): verdict(h("a"))})
        result = agg.apply_round([proposal(h("a"), 0.1)], 1,
                                 gate_state="measured", verdicts=verdicts)
        self.assertEqual(result.gate_state, "measured")

    def test_without_verdicts_the_v2_1_record_is_unchanged(self):
        agg = self._agg()
        result = agg.apply_round([proposal(h("a"), 0.1)], 1)
        self.assertEqual(result.gate_state, "measured")
        self.assertNotIn("verdicts", result.as_dict())
        self.assertEqual(result.verdict_root,
                         digest_of({"round": 1, "merged": [h("a")],
                                    "blocked": [], "losers": [],
                                    "gate": "measured"}))

    def test_an_unknown_label_is_still_refused(self):
        with self.assertRaises(ShardError):
            self._agg().apply_round([proposal(h("a"), 0.1)], 1,
                                    gate_state="probably_fine")


class WorkerAttestationTest(unittest.TestCase):
    def _worker(self):
        store = MemoryObjectStore()
        w = ShardWorker(ShardSpec("s0", 0, 8), quantize([0.0] * 8),
                        base_revision="rev-1", object_store=store,
                        aggregator_id="agg1", beta=0.9)
        return w, store

    def test_the_stored_record_verifies(self):
        w, store = self._worker()
        a = DeltaProposal(h("a"), "author-a", quantize([0.1] * 8), 100)
        gate = {h("a"): judge_delta(h("a"), [3.0] * 8, [2.9] * 8,
                                    eval_hash=h("e"))}
        out = w.run_round([a], 1, gate=gate)
        self.assertEqual(out["gate_state"], "measured")
        record = json.loads(store.get_bytes(shard_result_key(1, "s0", "agg1")))
        self.assertEqual(verify_attestation(record), "measured")
        self.assertEqual(record["verdicts"][h("a")]["windows"], 8)

    def test_a_gate_that_cannot_measure_is_visible_in_the_record(self):
        w, store = self._worker()
        a = DeltaProposal(h("a"), "author-a", quantize([0.1] * 8), 100)
        # Two windows: judge_delta refuses to judge, so the worker holds it.
        gate = {h("a"): judge_delta(h("a"), [3.0] * 2, [3.1] * 2,
                                    eval_hash=h("e"))}
        out = w.run_round([a], 1, gate=gate)
        self.assertEqual(out["merged"], [])
        record = json.loads(store.get_bytes(shard_result_key(1, "s0", "agg1")))
        self.assertEqual(verify_attestation(record), "measured")
        self.assertFalse(record["verdicts"][h("a")]["measured"])

    def test_a_worker_that_admits_partial_evidence_says_so(self):
        w, store = self._worker()
        a = DeltaProposal(h("a"), "author-a", quantize([0.1] * 8), 100)
        gate = {h("a"): verdict(h("a"), measured=False, accepted=True)}
        out = w.run_round([a], 1, gate=gate)
        self.assertEqual(out["merged"], [h("a")])
        self.assertEqual(out["gate_state"], "unmeasured")
        record = json.loads(store.get_bytes(shard_result_key(1, "s0", "agg1")))
        self.assertEqual(verify_attestation(record), "unmeasured")


class WireRoundTripTest(unittest.TestCase):
    def _result(self) -> ShardResult:
        agg = ShardAggregator(ShardSpec("s0", 0, 8), quantize([0.0] * 8),
                              base_revision="rev-1", total_size=8,
                              aggregator_id="agg1")
        return agg.apply_round(
            [proposal(h("a"), 0.1)], 1,
            verdicts=build_attestation({h("a"): verdict(h("a"))}))

    def test_a_result_survives_a_json_round_trip(self):
        result = self._result()
        wire = json.loads(json.dumps(result.as_dict()))
        again = ShardResult(**wire)
        self.assertEqual(again.verdicts, result.verdicts)
        self.assertEqual(again.content_hash(), result.content_hash())
        self.assertEqual(verify_attestation(wire), "measured")

    def test_a_legacy_payload_omits_the_field(self):
        payload = self._result().as_dict()
        payload.pop("verdicts")
        legacy = ShardResult(**payload)
        self.assertEqual(legacy.verdicts, {})
        self.assertNotIn("verdicts", legacy.as_dict())

    def test_an_out_of_range_verdict_key_is_refused(self):
        payload = self._result().as_dict()
        payload["verdicts"] = {"not-a-hash": payload["verdicts"][h("a")]}
        with self.assertRaises(Exception):
            ShardResult(**payload).validate()


if __name__ == "__main__":
    unittest.main()

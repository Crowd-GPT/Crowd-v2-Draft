import hashlib
import json
import unittest

from v2.aggregator_worker import AggregatorError, ShardWorker
from v2.determinism import dequantize, hash_bits, quantize
from v2.duel import judge_duel
from v2.duel_registry import DuelRegistry
from v2.gate import judge_delta
from v2.hf_store import MemoryObjectStore, shard_result_key
from v2.shard_aggregator import DeltaProposal, ShardSpec


def h(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def worker(store=None):
    store = store or MemoryObjectStore()
    w = ShardWorker(ShardSpec("s0", 0, 8), quantize([0.0] * 8),
                    base_revision="rev-1", object_store=store,
                    aggregator_id="agg1", beta=0.9)
    return w, store


class WorkerTest(unittest.TestCase):
    def test_rejected_delta_is_not_merged(self):
        w, store = worker()
        a = DeltaProposal(h("a"), "author-a", quantize([0.1] * 8), 100)
        b = DeltaProposal(h("b"), "author-b", quantize([0.2] * 8), 100)
        gate = {
            h("a"): judge_delta(h("a"), [3.0] * 4, [2.9] * 4, eval_hash=h("e")),
            h("b"): judge_delta(h("b"), [3.0] * 4, [3.2] * 4, eval_hash=h("e")),
        }
        out = w.run_round([a, b], 1, gate=gate)
        self.assertEqual(out["merged"], [h("a")])
        self.assertEqual(out["rejected"], [h("b")])
        self.assertIn(shard_result_key(1, "s0", "agg1"), store._data)
        record = json.loads(store.get_bytes(shard_result_key(1, "s0", "agg1")))
        self.assertEqual(record["rejected"], [h("b")])
        self.assertAlmostEqual(dequantize(w.base_bits)[0], 0.1, delta=2e-4)

    def test_pending_duel_blocks_both(self):
        w, _ = worker()
        a = DeltaProposal(h("a"), "author-a", quantize([0.1] * 8), 100)
        b = DeltaProposal(h("b"), "author-b", quantize([0.2] * 8), 100)
        duels = DuelRegistry()
        duels.open(round_no=1, base_revision="rev-1", delta_a=h("a"), delta_b=h("b"),
                   author_a="author-a", author_b="author-b",
                   eval_hash=h("e"), reason="diverging")
        gate = {
            h("a"): judge_delta(h("a"), [3.0] * 4, [2.9] * 4, eval_hash=h("e")),
            h("b"): judge_delta(h("b"), [3.0] * 4, [2.9] * 4, eval_hash=h("e")),
        }
        before = w.state_hash()
        out = w.run_round([a, b], 1, gate=gate, duels=duels)
        self.assertEqual(out["merged"], [])
        self.assertEqual(out["blocked"], sorted([h("a"), h("b")]))
        self.assertEqual(w.state_hash(), before)

    def test_resolved_duel_merges_only_winner(self):
        w, _ = worker()
        a = DeltaProposal(h("a"), "author-a", quantize([0.1] * 8), 100)
        b = DeltaProposal(h("b"), "author-b", quantize([0.2] * 8), 100)
        duels = DuelRegistry()
        case = duels.open(round_no=1, base_revision="rev-1", delta_a=h("a"),
                          delta_b=h("b"), author_a="author-a",
                          author_b="author-b", eval_hash=h("e"), reason="diverging")
        duels.assign(case.duel_id, "arbiter-c", 1.0)
        verdict = judge_duel(
            round_no=1, base_revision="rev-1", delta_a=h("a"), delta_b=h("b"),
            author_a="author-a", author_b="author-b", arbiter_id="arbiter-c",
            arbiter_trust=1.0, eval_hash=h("e"),
            base_windows=[3.0] * 4, a_windows=[2.9] * 4, b_windows=[3.2] * 4,
        )
        duels.resolve(verdict)
        gate = {
            h("a"): judge_delta(h("a"), [3.0] * 4, [2.9] * 4, eval_hash=h("e")),
            h("b"): judge_delta(h("b"), [3.0] * 4, [2.9] * 4, eval_hash=h("e")),
        }
        out = w.run_round([a, b], 1, gate=gate, duels=duels)
        self.assertEqual(out["merged"], [h("a")])
        self.assertEqual(out["losers"], [h("b")])
        self.assertAlmostEqual(dequantize(w.base_bits)[0], 0.1, delta=2e-4)

    def test_missing_gate_raises(self):
        w, _ = worker()
        a = DeltaProposal(h("a"), "author-a", quantize([0.1] * 8), 100)
        with self.assertRaises(AggregatorError):
            w.run_round([a], 1, gate={})

    def test_deterministic_state(self):
        a = DeltaProposal(h("a"), "author-a", quantize([0.1] * 8), 100)
        gate = {h("a"): judge_delta(h("a"), [3.0] * 4, [2.9] * 4, eval_hash=h("e"))}
        w1, _ = worker()
        w2, _ = worker()
        r1 = w1.run_round([a], 1, gate=gate)
        r2 = w2.run_round([a], 1, gate=gate)
        self.assertEqual(r1["state_hash"], r2["state_hash"])


if __name__ == "__main__":
    unittest.main()

import hashlib
import os
import tempfile
import unittest

from fastapi.testclient import TestClient

from v2.coordinator_state import CoordinatorState
from v2.determinism import hash_bits, quantize
from v2.duel import judge_duel
from v2.gate import judge_delta
from v2.hf_store import MemoryObjectStore, duel_key, manifest_key
from v2.protocol import Submission
from v2.service import create_app
from v2.state_store import SQLiteStore


def h(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def submission(delta_hash, author, mode="backprop", track="base", round_no=1):
    return Submission(
        submission_id="s-" + delta_hash[:8], client_id=author, round=round_no,
        mode=mode, track=track, delta_hash=delta_hash, delta_bytes=16,
        tokens=100, steps=10, loss_mean=3.0, dtype="bf16", device="cuda",
    ).as_dict()


def make_state():
    store = SQLiteStore(":memory:")
    blobs = MemoryObjectStore()
    state = CoordinatorState(store, blobs, base_revision="rev-1",
                             shard_count=2, witnesses=2)
    return state, store, blobs


class ServiceTest(unittest.TestCase):
    def setUp(self):
        self.state, self.store, self.blobs = make_state()
        self.client = TestClient(create_app(self.state))
        self.a = h("a")
        self.b = h("b")
        self.eval_hash = h("eval")
        self.base_hash = hash_bits(quantize([0.0] * 8))
        self.client.post("/v2/submissions", json=submission(self.a, "author-a"))
        self.client.post("/v2/submissions", json=submission(self.b, "author-b"))

    def open_duel(self):
        return self.client.post("/v2/duels", json={
            "round_no": 1, "delta_a": self.a, "delta_b": self.b,
            "author_a": "author-a", "author_b": "author-b",
            "eval_hash": self.eval_hash, "reason": "one_accepted_one_rejected",
        }).json()["duel"]

    def verdict(self):
        return judge_duel(
            round_no=1, base_revision="rev-1", delta_a=self.a, delta_b=self.b,
            author_a="author-a", author_b="author-b", arbiter_id="arbiter-c",
            arbiter_trust=1.0, eval_hash=self.eval_hash,
            base_windows=[3.0] * 4, a_windows=[2.9] * 4, b_windows=[3.2] * 4,
        ).as_record()

    def test_health_and_submission(self):
        self.assertEqual(self.client.get("/health").status_code, 200)
        got = self.client.get(f"/v2/submissions/{self.a}")
        self.assertEqual(got.status_code, 200)
        self.assertEqual(got.json()["submission"]["client_id"], "author-a")

    def test_duel_flow_and_publish(self):
        duel = self.open_duel()
        self.assertEqual(duel["state"], "pending")
        self.client.post("/v2/nodes", json={"node_id": "author-a", "trust_score": 1.0})
        self.client.post("/v2/nodes", json={"node_id": "author-b", "trust_score": 1.0})
        self.client.post("/v2/nodes", json={"node_id": "arbiter-c", "trust_score": 1.0})
        assigned = self.client.post(f"/v2/duels/{duel['duel_id']}/assign",
                                    json={}).json()["duel"]
        self.assertEqual(assigned["arbiter_id"], "arbiter-c")
        resolved = self.client.post(f"/v2/duels/{duel['duel_id']}/verdict",
                                    json=self.verdict()).json()["duel"]
        self.assertEqual(resolved["verdict"]["winner"], "a")
        status = self.client.get("/v2/rounds/1").json()
        self.assertEqual(status["losers"], [self.b])
        self.assertEqual(status["pending_duels"], [])

        published = self.client.post("/v2/rounds/1/publish", json={
            "base_hash": self.base_hash, "eval_hash": self.eval_hash,
        }).json()
        self.assertTrue(published["revision"])
        self.assertIn(manifest_key(1), self.blobs._data)
        self.assertIn(duel_key(1, duel["duel_id"]), self.blobs._data)
        manifest = self.client.get("/v2/rounds/1/manifest").json()
        self.assertEqual(manifest["round"], 1)
        self.assertEqual(manifest["revision"], published["revision"])

    def test_pending_duel_blocks(self):
        duel = self.open_duel()
        status = self.client.get("/v2/rounds/1").json()
        self.assertEqual(status["pending_duels"], [duel["duel_id"]])
        self.assertEqual(status["blocked"], sorted([self.a, self.b]))

    def test_shard_majority(self):
        def result(agg, out):
            return {
                "shard_id": "s0", "round": 1, "param_start": 0, "param_end": 4,
                "aggregator_id": agg, "base_revision": "rev-1",
                "input_root": h("in"), "output_hash": out, "output_bytes": 8,
                "verdict_root": h("v"), "gate_state": "measured",
            }
        first = self.client.post("/v2/shard-results", json=result("agg1", h("o1"))).json()
        self.assertEqual(first["status"], "pending")
        second = self.client.post("/v2/shard-results", json=result("agg2", h("o1"))).json()
        self.assertEqual(second["status"], "ok")
        third = self.client.post("/v2/shard-results", json=result("agg3", h("o2"))).json()
        self.assertEqual(third["status"], "flagged")
        self.assertEqual(third["majority"], h("o1"))


class PersistenceTest(unittest.TestCase):
    def test_reload_duel_and_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "state.db")
            store = SQLiteStore(path)
            state = CoordinatorState(store, MemoryObjectStore(), base_revision="rev-1")
            a, b = h("a"), h("b")
            state.submit(Submission(**submission(a, "author-a")))
            state.submit(Submission(**submission(b, "author-b")))
            case = state.report_divergence(
                round_no=1, delta_a=a, delta_b=b, author_a="author-a",
                author_b="author-b", eval_hash=h("eval"), reason="diverging")
            state.assign_arbiter(case.duel_id,
                                 {"author-a": 1.0, "author-b": 1.0, "arbiter-c": 1.0})
            verdict = judge_duel(
                round_no=1, base_revision="rev-1", delta_a=a, delta_b=b,
                author_a="author-a", author_b="author-b", arbiter_id="arbiter-c",
                arbiter_trust=1.0, eval_hash=h("eval"),
                base_windows=[3.0] * 4, a_windows=[2.9] * 4, b_windows=[3.2] * 4)
            state.resolve(verdict)
            state.publish_manifest(round_no=1, base_hash=hash_bits(quantize([0.0])),
                                   eval_hash=h("eval"))
            store.close()

            store2 = SQLiteStore(path)
            state2 = CoordinatorState(store2, MemoryObjectStore(), base_revision="rev-1")
            loaded = state2.duel(case.duel_id)
            self.assertEqual(loaded["state"], "resolved")
            self.assertEqual(loaded["verdict"]["winner"], "a")
            self.assertIsNotNone(state2.manifest(1))
            store2.close()


class GateTest(unittest.TestCase):
    def test_accept_and_reject(self):
        good = judge_delta("a", [3.0] * 4, [2.9] * 4, eval_hash=h("e"))
        bad = judge_delta("b", [3.0] * 4, [3.2] * 4, eval_hash=h("e"))
        self.assertTrue(good.accepted)
        self.assertFalse(bad.accepted)

    def test_bf16_band_accepts_rounding(self):
        v = judge_delta("a", [3.0] * 4, [3.01] * 4, eval_hash=h("e"), bf16_band=0.05)
        self.assertTrue(v.accepted)


if __name__ == "__main__":
    unittest.main()

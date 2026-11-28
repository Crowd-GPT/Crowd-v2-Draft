import hashlib
import unittest

from v2.coordinator import Coordinator
from v2.determinism import hash_bits, quantize
from v2.duel import DuelError, DuelPending, judge_duel
from v2.duel_registry import DuelState
from v2.protocol import Submission
from v2.shard_aggregator import DeltaProposal, ShardSpec


def h(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def sub(delta_hash: str, author: str, mode: str = "backprop",
        track: str = "base", round_no: int = 1) -> Submission:
    return Submission(
        submission_id="s-" + delta_hash[:8], client_id=author, round=round_no,
        mode=mode, track=track, delta_hash=delta_hash, delta_bytes=16,
        tokens=100, steps=10, loss_mean=3.0, dtype="bf16", device="cuda",
    )


def make_coordinator():
    specs = [ShardSpec("s0", 0, 4), ShardSpec("s1", 4, 8)]
    base = quantize([0.0] * 8)
    return Coordinator(specs, base, base_revision="rev-1", beta=0.9), base


class CoordinatorDuelTest(unittest.TestCase):
    def setUp(self):
        self.coord, self.base = make_coordinator()
        self.a = h("a")
        self.b = h("b")
        self.coord.submit(sub(self.a, "author-a"))
        self.coord.submit(sub(self.b, "author-b"))
        self.delta_a = DeltaProposal(self.a, "author-a", quantize([0.1] * 8), 100)
        self.delta_b = DeltaProposal(self.b, "author-b", quantize([0.2] * 8), 100)
        self.eval_hash = h("eval")
        self.duel = self.coord.report_divergence(
            round_no=1, delta_a=self.a, delta_b=self.b,
            author_a="author-a", author_b="author-b",
            eval_hash=self.eval_hash, reason="one_accepted_one_rejected",
        )

    def verdict(self, winner_losses):
        base_windows = [3.0] * 4
        a_windows, b_windows = winner_losses
        return judge_duel(
            round_no=1, base_revision="rev-1", delta_a=self.a, delta_b=self.b,
            author_a="author-a", author_b="author-b", arbiter_id="arbiter-c",
            arbiter_trust=1.0, eval_hash=self.eval_hash,
            base_windows=base_windows, a_windows=a_windows, b_windows=b_windows,
        )

    def test_pending_duel_blocks_both(self):
        report = self.coord.merge([self.delta_a, self.delta_b], 1)
        self.assertEqual(report.merged, [])
        self.assertEqual(report.blocked, sorted([self.a, self.b]))
        self.assertEqual(report.base_hash, hash_bits(self.base))
        with self.assertRaises(DuelPending):
            self.coord.winner(self.duel.duel_id)

    def test_arbiter_must_be_independent(self):
        case = self.coord.assign_arbiter(
            self.duel.duel_id, {"author-a": 1.0, "author-b": 1.0})
        self.assertIs(case.state, DuelState.UNRESOLVED)
        report = self.coord.merge([self.delta_a, self.delta_b], 1)
        self.assertEqual(report.merged, [])
        self.assertEqual(report.blocked, sorted([self.a, self.b]))

    def test_resolved_duel_merges_only_winner(self):
        self.coord.assign_arbiter(
            self.duel.duel_id,
            {"author-a": 1.0, "author-b": 1.0, "arbiter-c": 1.0},
        )
        self.coord.resolve(self.verdict(([2.9] * 4, [3.2] * 4)))
        self.assertEqual(self.coord.winner(self.duel.duel_id), "a")
        report = self.coord.merge([self.delta_a, self.delta_b], 1)
        self.assertEqual(report.merged, [self.a])
        self.assertEqual(report.losers, [self.b])
        self.assertNotEqual(report.base_hash, hash_bits(self.base))

    def test_both_harmful_resolution_drops_both(self):
        self.coord.assign_arbiter(
            self.duel.duel_id,
            {"author-a": 1.0, "author-b": 1.0, "arbiter-c": 1.0},
        )
        self.coord.resolve(self.verdict(([3.2] * 4, [3.3] * 4)))
        self.assertEqual(self.coord.winner(self.duel.duel_id), "none")
        report = self.coord.merge([self.delta_a, self.delta_b], 1)
        self.assertEqual(report.merged, [])
        self.assertEqual(report.blocked, [])
        self.assertEqual(report.base_hash, hash_bits(self.base))

    def test_merge_is_deterministic(self):
        self.coord.assign_arbiter(
            self.duel.duel_id,
            {"author-a": 1.0, "author-b": 1.0, "arbiter-c": 1.0},
        )
        self.coord.resolve(self.verdict(([2.9] * 4, [3.2] * 4)))
        first = self.coord.merge([self.delta_a, self.delta_b], 1).base_hash

        other, _ = make_coordinator()
        other.submit(sub(self.a, "author-a"))
        other.submit(sub(self.b, "author-b"))
        d = other.report_divergence(
            round_no=1, delta_a=self.a, delta_b=self.b,
            author_a="author-a", author_b="author-b",
            eval_hash=self.eval_hash, reason="one_accepted_one_rejected",
        )
        other.assign_arbiter(d.duel_id,
                             {"author-a": 1.0, "author-b": 1.0, "arbiter-c": 1.0})
        other.resolve(self.verdict(([2.9] * 4, [3.2] * 4)))
        second = other.merge([self.delta_a, self.delta_b], 1).base_hash
        self.assertEqual(first, second)

    def test_wrong_arbiter_verdict_rejected(self):
        self.coord.assign_arbiter(
            self.duel.duel_id,
            {"author-a": 1.0, "author-b": 1.0, "arbiter-c": 1.0},
        )
        bad = judge_duel(
            round_no=1, base_revision="rev-1", delta_a=self.a, delta_b=self.b,
            author_a="author-a", author_b="author-b", arbiter_id="arbiter-z",
            arbiter_trust=1.0, eval_hash=self.eval_hash,
            base_windows=[3.0] * 4, a_windows=[2.9] * 4, b_windows=[3.2] * 4,
        )
        with self.assertRaises(DuelError):
            self.coord.resolve(bad)

    def test_track_violation_rejected(self):
        with self.assertRaises(Exception):
            self.coord.submit(sub(h("relora"), "author-x", mode="relora", track="base"))


if __name__ == "__main__":
    unittest.main()

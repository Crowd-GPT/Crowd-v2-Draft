import unittest

from v2.duel import (
    DuelError,
    DuelPending,
    judge_duel,
    requires_duel,
    validate_arbiter,
)


def duel(base, a, b, **kw):
    args = dict(
        round_no=1, base_revision="rev-1", delta_a="a" * 64, delta_b="b" * 64,
        author_a="author-a", author_b="author-b", arbiter_id="arbiter-c",
        arbiter_trust=1.0, eval_hash="e" * 64,
        base_windows=base, a_windows=a, b_windows=b,
    )
    args.update(kw)
    return judge_duel(**args)


class DuelTest(unittest.TestCase):
    def test_a_harmful_keeps_b(self):
        v = duel([3.0] * 4, [3.2] * 4, [2.9] * 4)
        self.assertEqual(v.winner, "b")
        self.assertEqual(v.reason, "a_harmful")
        self.assertTrue(v.arbiter_independent)

    def test_b_harmful_keeps_a(self):
        v = duel([3.0] * 4, [2.9] * 4, [3.2] * 4)
        self.assertEqual(v.winner, "a")
        self.assertEqual(v.reason, "b_harmful")

    def test_both_harmful_keeps_none(self):
        v = duel([3.0] * 4, [3.2] * 4, [3.3] * 4)
        self.assertEqual(v.winner, "none")
        self.assertEqual(v.reason, "both_harmful")

    def test_clear_winner(self):
        v = duel([3.0] * 4, [2.5] * 4, [2.9] * 4)
        self.assertEqual(v.winner, "a")
        self.assertEqual(v.reason, "a_lower_loss")

    def test_tie_keeps_both(self):
        v = duel([3.0] * 4, [2.9] * 4, [2.9] * 4)
        self.assertEqual(v.winner, "both")
        self.assertEqual(v.reason, "statistically_tied")

    def test_tie_can_be_forced(self):
        v = duel([3.0] * 4, [2.9] * 4, [2.9] * 4, allow_tie=False)
        self.assertIn(v.winner, ("a", "b"))
        self.assertEqual(v.reason, "tie_broken_by_mean")

    def test_bf16_band_can_create_a_tie(self):
        v = duel([3.0] * 4, [2.9] * 4, [2.9] * 4, bf16_band_a=0.05, bf16_band_b=0.05)
        self.assertEqual(v.winner, "both")

    def test_identical_hash_rejected(self):
        with self.assertRaises(DuelError):
            judge_duel(
                round_no=1, base_revision="rev", delta_a="a" * 64, delta_b="a" * 64,
                author_a="author-a", author_b="author-b", arbiter_id="arbiter-c",
                arbiter_trust=1.0, eval_hash="e" * 64,
                base_windows=[3.0], a_windows=[2.9], b_windows=[2.9],
            )


class ArbiterTest(unittest.TestCase):
    def test_missing_arbiter_is_pending(self):
        with self.assertRaises(DuelPending):
            duel([3.0] * 4, [2.9] * 4, [3.1] * 4, arbiter_id="")

    def test_arbiter_cannot_be_an_author(self):
        with self.assertRaises(DuelError):
            duel([3.0] * 4, [2.9] * 4, [3.1] * 4, arbiter_id="author-a")

    def test_arbiter_needs_trust_one(self):
        with self.assertRaises(DuelError):
            validate_arbiter(arbiter_id="arbiter-c", author_a="author-a",
                             author_b="author-b", trust_score=0.5)


class RequiresDuelTest(unittest.TestCase):
    def test_one_harmful_requires_a_third_client(self):
        self.assertTrue(requires_duel([3.0] * 4, [2.9] * 4, [3.2] * 4))

    def test_both_tied_does_not_require_a_third_client(self):
        self.assertFalse(requires_duel([3.0] * 4, [2.9] * 4, [2.9] * 4))

    def test_both_harmful_does_not_require_a_third_client(self):
        self.assertFalse(requires_duel([3.0] * 4, [3.2] * 4, [3.3] * 4))

    def test_clear_difference_requires_a_third_client(self):
        self.assertTrue(requires_duel([3.0] * 4, [2.5] * 4, [2.9] * 4))


if __name__ == "__main__":
    unittest.main()

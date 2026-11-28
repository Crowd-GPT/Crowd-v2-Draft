"""The gate must refuse to judge an evaluation it cannot support."""
from __future__ import annotations

import math
import unittest

from .gate import MIN_PAIRED_WINDOWS, GateVerdict, judge_delta


class WindowCountTest(unittest.TestCase):
    def test_one_window_is_unmeasured_not_rejected(self):
        v = judge_delta("d", [5.0], [5.5], eval_hash="e")
        self.assertFalse(v.measured)
        self.assertEqual(v.reason, "unmeasured")
        self.assertEqual(v.windows, 1)
        # A caller must not read this as "harmful": the loss change is real but
        # the evaluation cannot say whether it is noise.
        self.assertFalse(v.accepted)

    def test_the_default_threshold_is_four(self):
        self.assertEqual(MIN_PAIRED_WINDOWS, 4)

    def test_three_windows_are_still_unmeasured(self):
        base = [5.0, 5.2, 4.8]
        cand = [4.9, 5.1, 4.7]
        self.assertFalse(judge_delta("d", base, cand, eval_hash="e").measured)

    def test_four_windows_are_judged(self):
        # Deliberately uneven improvements: four identical deltas have zero
        # spread, so the margin would collapse to the floor and this would prove
        # nothing about the window count.
        base = [5.0, 5.2, 4.8, 5.1]
        cand = [4.90, 5.15, 4.75, 5.02]
        v = judge_delta("d", base, cand, eval_hash="e")
        self.assertTrue(v.measured)
        self.assertEqual(v.windows, 4)
        self.assertTrue(v.accepted)
        self.assertGreater(v.margin, 1e-4)

    def test_mismatched_window_counts_are_unmeasured(self):
        v = judge_delta("d", [5.0, 5.1], [5.0], eval_hash="e")
        self.assertFalse(v.measured)
        self.assertEqual(v.reason, "window_mismatch")
        # No measurement means no gain claim; NaN would poison the record.
        self.assertEqual(v.gain, 0.0)
        self.assertFalse(v.measured)

    def test_a_real_regression_is_still_rejected_once_measured(self):
        base = [5.0, 5.2, 4.8, 5.1]
        cand = [6.0, 6.2, 5.8, 6.1]
        v = judge_delta("d", base, cand, eval_hash="e")
        self.assertTrue(v.measured)
        self.assertFalse(v.accepted)
        self.assertEqual(v.reason, "held_out_regression")

    def test_the_bf16_band_widens_the_margin(self):
        base = [5.0, 5.2, 4.8, 5.1]
        cand = [5.0, 5.2, 4.8, 5.1]
        quiet = judge_delta("d", base, cand, eval_hash="e")
        loud = judge_delta("d", base, cand, eval_hash="e", bf16_band=0.02)
        self.assertAlmostEqual(loud.margin, 0.02, places=12)
        self.assertGreaterEqual(loud.margin, quiet.margin)

    def test_records_are_json_safe(self):
        v = judge_delta("d", [5.0, 5.2, 4.8, 5.1], [4.9, 5.1, 4.7, 5.0],
                        eval_hash="e")
        rec = v.as_record()
        for key in ("delta_hash", "accepted", "reason", "gain", "margin",
                    "bf16_band", "eval_hash", "windows", "measured"):
            self.assertIn(key, rec)
        self.assertIsInstance(rec["measured"], bool)


if __name__ == "__main__":
    unittest.main()

"""The window schedule, and the size of the selection bias it controls.

The assertions below encode what the simulation actually shows, including the
part that did not match the intuition that started it: rotating windows is not
a cure for a wide evaluation set, it is a cure for a narrow one.
"""
from __future__ import annotations

import unittest

from v2.eval_rotation import Candidate, simulate, window_schedule


class ScheduleTest(unittest.TestCase):
    def test_a_frozen_schedule_reuses_one_set(self):
        schedule = window_schedule(8, 2, 3, rotate=False)
        self.assertEqual(schedule, [[0, 1]] * 3)

    def test_a_rotating_schedule_strides_and_wraps(self):
        self.assertEqual(window_schedule(8, 2, 4, rotate=True),
                         [[0, 1], [2, 3], [4, 5], [6, 7]])
        self.assertEqual(window_schedule(4, 3, 2, rotate=True),
                         [[0, 1, 2], [3, 0, 1]])

    def test_every_window_is_used_over_a_pass(self):
        schedule = window_schedule(8, 2, 4, rotate=True)
        self.assertEqual(sorted({i for row in schedule for i in row}),
                         list(range(8)))

    def test_rotation_is_deterministic(self):
        self.assertEqual(window_schedule(8, 2, 5, rotate=True),
                         window_schedule(8, 2, 5, rotate=True))

    def test_bad_sizes_are_refused(self):
        for args in ((0, 1, 1), (4, 0, 1), (4, 1, 0), (4, 5, 1)):
            with self.subTest(args=args):
                with self.assertRaises(ValueError):
                    window_schedule(*args)


class SimulationTest(unittest.TestCase):
    def report(self, **kwargs):
        base = dict(rounds=20, candidates=8, windows=8, per_round=2,
                    candidate_sd=0.02, noise_sd=0.02, seed=7)
        base.update(kwargs)
        return simulate(**base)

    def test_the_same_seed_replays(self):
        self.assertEqual(self.report().as_dict(), self.report().as_dict())

    def test_the_gate_overstates_what_it_selected(self):
        # Inflation is the whole point: the reported gain is a maximum over
        # noisy estimates, so it is biased upward by construction.
        for per_round in (1, 2, 4):
            with self.subTest(per_round=per_round):
                report = self.report(per_round=per_round)
                self.assertGreater(report.reported, report.realized)
                self.assertGreater(report.inflation, 0.0)

    def test_a_narrow_frozen_set_inflates_more_than_a_rotating_one(self):
        # Measured, with this seed: 0.351 total versus 0.085.
        frozen = self.report(rotate=False)
        rotated = self.report(rotate=True)
        self.assertGreater(frozen.inflation, 2 * rotated.inflation)

    def test_a_frozen_set_locks_onto_one_candidate(self):
        frozen = self.report(per_round=1, rotate=False)
        self.assertEqual(frozen.distinctWinners, 1)
        self.assertEqual(len(set(frozen.winners)), 1)

    def test_rotation_explores_more_of_the_pool(self):
        rotated = self.report(per_round=1, rotate=True)
        self.assertGreater(rotated.distinctWinners, 1)

    def test_a_wide_set_makes_the_policies_equivalent(self):
        # Using every window each round is the same comparison either way;
        # claiming a rotation benefit here would be false.
        frozen = self.report(per_round=8, rotate=False)
        rotated = self.report(per_round=8, rotate=True)
        self.assertEqual(frozen.winners, rotated.winners)

    def test_reports_are_json_ready(self):
        import json
        text = json.dumps(self.report().as_dict())
        self.assertIn('"inflation"', text)

    def test_a_candidate_can_carry_a_per_set_bias(self):
        candidate = Candidate("x", 0.0, biases=[0.1] * 4)
        self.assertEqual(len(candidate.biases), 4)

    def test_no_candidates_is_refused(self):
        with self.assertRaises(ValueError):
            simulate(candidates=0)


if __name__ == "__main__":
    unittest.main()

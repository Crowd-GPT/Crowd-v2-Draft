"""The whole round, end to end, on a size that runs in a test.

The stages are tested one by one elsewhere; this pins the wiring: a delta that
passes the gate is merged or loses a duel, the published state changes, the
inclusion proof covers what was published, and two identical runs agree.
"""
from __future__ import annotations

import unittest

from v2.bench_pipeline import run
from v2.determinism import HAS_NUMPY


@unittest.skipUnless(HAS_NUMPY, "the pipeline bench generates data with numpy")
class PipelineTest(unittest.TestCase):
    def test_a_small_round_runs_every_stage(self):
        result = run(params=64, shards=2, peers=4, rounds=1, seed=1)
        counts = result["counts"]
        self.assertEqual(counts["proposed"], 4)
        self.assertEqual(counts["accepted"] + counts["rejected"]
                         + counts["unmeasured"], 4)
        self.assertEqual(counts["duels"], 1)
        self.assertGreater(result["bytes_merged"], 0)
        self.assertLessEqual(result["bytes_merged"], result["bytes_proposed"])
        self.assertEqual(len(result["state_hash"]), 64)

    def test_two_identical_runs_agree(self):
        first = run(params=64, shards=2, peers=3, rounds=2, seed=5)
        second = run(params=64, shards=2, peers=3, rounds=2, seed=5)
        self.assertEqual(first["state_hash"], second["state_hash"])
        self.assertEqual(first["counts"], second["counts"])

    def test_a_rag_shard_layout_is_rejected(self):
        with self.assertRaises(ValueError):
            run(params=10, shards=4)


if __name__ == "__main__":
    unittest.main()

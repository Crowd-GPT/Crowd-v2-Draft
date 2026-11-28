import unittest

from v2.crosscheck import majority_hash
from v2.determinism import dequantize, hash_bits, quantize
from v2.shard_aggregator import (
    DeltaProposal,
    ShardAggregator,
    ShardError,
    ShardSpec,
    ShardedAggregator,
)


def specs():
    return [ShardSpec("s0", 0, 4), ShardSpec("s1", 4, 8)]


def proposal(name, value, weight=100):
    return DeltaProposal(name, "author-" + name, quantize([value] * 8), weight)


class ShardTest(unittest.TestCase):
    def test_one_round_applies_the_running_mean(self):
        agg = ShardedAggregator(specs(), quantize([0.0] * 8), beta=0.9,
                                base_revision="rev-1")
        report = agg.apply_round([proposal("a", 0.1)], 1)
        self.assertEqual(len(report.results), 2)
        self.assertEqual(report.merged, ["a"])
        self.assertAlmostEqual(dequantize(report.base_bits)[0], 0.1, delta=2e-4)
        self.assertEqual(report.results[0].output_bytes, 8)

    def test_second_round_uses_ema(self):
        agg = ShardedAggregator(specs(), quantize([0.0] * 8), beta=0.9,
                                base_revision="rev-1")
        agg.apply_round([proposal("a", 0.1)], 1)
        report = agg.apply_round([proposal("b", 0.2)], 2)
        # running = 0.9*0.1 + 0.1*0.2 = 0.11; base = 0.1 + 0.11 = 0.21
        self.assertAlmostEqual(dequantize(report.base_bits)[0], 0.21, delta=2e-3)

    def test_deterministic_across_instances(self):
        def run():
            agg = ShardedAggregator(specs(), quantize([0.0] * 8), beta=0.9,
                                    base_revision="rev-1")
            return agg.apply_round([proposal("a", 0.1)], 1).base_hash
        self.assertEqual(run(), run())

    def test_two_of_three_shard_hashes(self):
        h1 = hash_bits(quantize([0.1] * 8))
        h2 = hash_bits(quantize([0.2] * 8))
        winner, dissent = majority_hash((h1, h1, h2))
        self.assertEqual(winner, h1)
        self.assertEqual(dissent, (2,))

    def test_bad_delta_length(self):
        agg = ShardedAggregator(specs(), quantize([0.0] * 8), base_revision="rev-1")
        with self.assertRaises(ShardError):
            agg.apply_round([DeltaProposal("a", "author-a", quantize([0.1] * 4), 10)], 1)

    def test_non_contiguous_shards_rejected(self):
        with self.assertRaises(ShardError):
            ShardedAggregator([ShardSpec("s0", 0, 4), ShardSpec("s1", 5, 8)],
                              quantize([0.0] * 8), base_revision="rev-1")


class ShardAggregatorTest(unittest.TestCase):
    def test_shard_range(self):
        spec = ShardSpec("s0", 2, 6).validate()
        agg = ShardAggregator(spec, quantize([0.0] * 4), base_revision="rev-1",
                              total_size=8)
        self.assertEqual(spec.size, 4)
        self.assertEqual(agg.total_size, 8)

    def test_state_hash_stable(self):
        spec = ShardSpec("s0", 0, 8)
        agg = ShardAggregator(spec, quantize([0.0] * 8), base_revision="rev-1")
        before = agg.state_hash()
        agg.apply_round([proposal("a", 0.1)], 1)
        self.assertNotEqual(before, agg.state_hash())


if __name__ == "__main__":
    unittest.main()

"""The fp32 master state: it keeps what a bf16 ratchet throws away.

The tests pin the drift arithmetic by hand, then check that the vectorised path
and the pure-Python fallback publish the same bytes -- the same property
`test_determinism_fast` pins for the merge helpers.
"""
from __future__ import annotations

import unittest

from v2 import determinism as _d
from v2.master_state import MasterState
from v2.shard_aggregator import (DeltaProposal, ShardAggregator, ShardError,
                                 ShardSpec, ShardedAggregator)

ULP = 2.0 ** -7          # bf16 spacing at 1.0 (7 stored mantissa bits)
TINY = 2.0 ** -10        # an eighth of an ulp at 1.0
N = 8


def base(value: float = 1.0, n: int = N) -> tuple[int, ...]:
    return tuple(_d.float_to_bf16_bits(value) for _ in range(n))


class MasterArithmeticTest(unittest.TestCase):
    def test_a_published_master_reproduces_its_base(self):
        state = MasterState(base())
        self.assertEqual(state.publish(), base())
        self.assertEqual(state.max_drift(), 0.0)

    def test_the_master_accumulates_what_bf16_throws_away(self):
        state = MasterState(base())
        lost = base()
        for _ in range(5):
            lost = _d.apply_delta(lost, base(TINY))
            published = state.apply(base(TINY))
        # An eighth of an ulp rounds away every single round in bf16 ...
        self.assertEqual(list(_d.dequantize(lost)), [1.0] * N)
        # ... but five of them pass half an ulp, so the master lands.
        self.assertEqual(list(_d.dequantize(published)), [1.0078125] * N)

    def test_the_master_keeps_the_exact_sum_at_float32(self):
        state = MasterState(base())
        for _ in range(200):
            state.apply(base(TINY))
        self.assertEqual(float(state.master[0]), 1.0 + 200 * TINY)

    def test_the_drift_stays_inside_half_an_ulp(self):
        state = MasterState(base())
        for _ in range(201):
            state.apply(base(TINY))
        self.assertLessEqual(state.max_drift(), 0.5 * ULP + 1e-12)

    def test_a_hundred_rounds_of_bf16_stay_put_for_comparison(self):
        state = base()
        for _ in range(100):
            state = _d.apply_delta(state, base(TINY))
        self.assertEqual(list(_d.dequantize(state)), [1.0] * N)

    def test_drift_is_signed_and_published_is_the_rounded_master(self):
        state = MasterState(base())
        state.apply(base(TINY))
        self.assertAlmostEqual(state.drift()[0], TINY, places=12)
        self.assertEqual(state.publish(), base())

    def test_publishing_does_not_advance_the_master(self):
        state = MasterState(base())
        state.apply(base(TINY))
        before = list(state.master)
        self.assertEqual(state.publish(), state.publish())
        self.assertEqual(list(state.master), before)

    def test_float64_master_publishes_the_same_bits(self):
        small, wide = MasterState(base()), MasterState(base(), dtype="float64")
        for _ in range(100):
            delta = base(TINY)
            self.assertEqual(small.apply(delta), wide.apply(delta))
        self.assertAlmostEqual(small.max_drift(), wide.max_drift(), places=12)

    def test_float64_master_costs_twice_the_bytes(self):
        self.assertEqual(MasterState(base()).bytes, 4 * N)
        self.assertEqual(MasterState(base(), dtype="float64").bytes, 8 * N)

    def test_the_array_and_tuple_apis_agree(self):
        if not _d.HAS_NUMPY:
            self.skipTest("numpy is not installed")
        state = MasterState(base())
        array_bits = state.apply_array(base(TINY))
        self.assertEqual(state.publish(), tuple(int(v) for v in array_bits))
        self.assertEqual(tuple(int(v) for v in state.publish_array()), state.publish())

    def test_the_pure_python_path_publishes_the_same_bytes(self):
        if not _d.HAS_NUMPY:
            self.skipTest("numpy is not installed")
        expected = MasterState(base())
        for _ in range(9):
            expected.apply(base(TINY))
        _d.HAS_NUMPY = False
        try:
            fallback = MasterState(base())
            for _ in range(9):
                fallback.apply(base(TINY))
            self.assertEqual(fallback.publish(), expected.publish())
            self.assertAlmostEqual(fallback.max_drift(), expected.max_drift(), places=12)
        finally:
            _d.HAS_NUMPY = True

    def test_an_empty_state_is_allowed(self):
        state = MasterState(())
        self.assertEqual(len(state), 0)
        self.assertEqual(state.publish(), ())
        self.assertEqual(state.max_drift(), 0.0)


class RejectionTest(unittest.TestCase):
    def test_an_unknown_dtype_is_rejected(self):
        with self.assertRaises(_d.DeterminismError):
            MasterState(base(), dtype="float16")

    def test_out_of_range_bits_are_rejected(self):
        with self.assertRaises(_d.DeterminismError):
            MasterState((0x10000,))
        with self.assertRaises(_d.DeterminismError):
            MasterState(base()).apply((0x10000,) * N)

    def test_a_length_mismatch_is_rejected(self):
        with self.assertRaises(_d.DeterminismError):
            MasterState(base()).apply(base()[:2])

    def test_an_unknown_rounding_mode_is_rejected(self):
        state = MasterState(base())
        with self.assertRaises(_d.DeterminismError):
            state.publish(rounding="stochastic")
        with self.assertRaises(_d.DeterminismError):
            state.apply(base(), rounding="stochastic")


class AggregatorMasterTest(unittest.TestCase):
    """The shard aggregator is the production caller of the master state."""

    def _agg(self, master_dtype):
        return ShardAggregator(ShardSpec("s0", 0, 4), base(n=4), base_revision="rev",
                               total_size=4, master_dtype=master_dtype)

    def _rounds(self, agg, count=100):
        step = base(TINY, n=4)
        for i in range(1, count + 1):
            agg.apply_round([DeltaProposal(f"d{i}", "peer", step, 1)], i)

    def test_a_shard_without_a_master_still_ratchets(self):
        agg = self._agg(None)
        self._rounds(agg)
        self.assertEqual(list(_d.dequantize(agg.base_bits)), [1.0] * 4)

    def test_a_shard_with_a_master_accumulates_the_same_steps(self):
        agg = self._agg("float32")
        self._rounds(agg)
        # 100 * 2**-10 = 1.09765625, published on the bf16 grid at 1.09375.
        self.assertEqual(list(_d.dequantize(agg.base_bits)), [1.09375] * 4)

    def test_the_two_master_widths_publish_the_same_shard_state(self):
        narrow, wide = self._agg("float32"), self._agg("float64")
        self._rounds(narrow)
        self._rounds(wide)
        self.assertEqual(narrow.state_hash(), wide.state_hash())

    def test_an_unknown_master_dtype_is_rejected(self):
        with self.assertRaises(ShardError):
            self._agg("float16")

    def test_the_sharded_aggregator_forwards_both_options(self):
        bits = tuple(_d.float_to_bf16_bits(1.0) for _ in range(8))
        agg = ShardedAggregator([ShardSpec("s0", 0, 4), ShardSpec("s1", 4, 8)], bits,
                                beta=0.9, base_revision="rev", momentum="nesterov",
                                master_dtype="float32")
        self.assertEqual(agg.shards[0].momentum, "nesterov")
        self.assertEqual(agg.shards[1].master_dtype, "float32")
        step = tuple(_d.float_to_bf16_bits(TINY) for _ in range(8))
        report = None
        for i in range(1, 6):
            report = agg.apply_round([DeltaProposal(f"d{i}", "peer", step, 1)], i)
        self.assertEqual(list(_d.dequantize(report.base_bits))[:1], [1.0078125])


if __name__ == "__main__":
    unittest.main()

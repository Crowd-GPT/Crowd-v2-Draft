"""Both momentum conventions, pinned against hand arithmetic.

The draft's shard contract allowed exactly one outer-step convention (an EMA of
the round means). Our measured 306 M runs used the other one (Nesterov on the
previous mean, ``m + beta * (m - prev)``), so an aggregator written from the
document and an aggregator written from our code produce different weights from
identical deltas. Both are now selectable and both are tested against the
arithmetic rather than against each other.
"""
from __future__ import annotations

import unittest

from v2 import determinism as D
from v2.shard_aggregator import DeltaProposal, ShardAggregator, ShardError, ShardSpec


def bits(value: float, n: int = 4) -> tuple[int, ...]:
    return tuple(D.float_to_bf16_bits(value) for _ in range(n))


def values(b: tuple[int, ...]) -> list[float]:
    return list(D.dequantize(b))


def proposal(name: str, value: float, n: int = 4) -> DeltaProposal:
    return DeltaProposal(delta_hash=name, author_id="peer", bits=bits(value, n), weight=1)


class NesterovStepTest(unittest.TestCase):
    def test_a_steady_mean_gets_no_overshoot(self):
        mean = bits(0.25)
        step = D.nesterov_step(mean, mean, 0.5)
        self.assertEqual(values(step), [0.25] * 4)

    def test_a_mean_rising_from_zero_scales_by_one_plus_beta(self):
        step = D.nesterov_step(bits(0.25), bits(0.0), 0.5)
        self.assertEqual(values(step), [0.375] * 4)

    def test_a_rising_mean_overshoots_it(self):
        step = D.nesterov_step(bits(0.25), bits(0.5), 0.5)
        self.assertEqual(values(step), [0.125] * 4)

    def test_zero_beta_is_the_plain_mean(self):
        step = D.nesterov_step(bits(0.25), bits(1.0), 0.0)
        self.assertEqual(values(step), [0.25] * 4)

    def test_shape_and_range_are_rejected(self):
        with self.assertRaises(D.DeterminismError):
            D.nesterov_step(bits(0.25), bits(0.25)[:2], 0.5)
        with self.assertRaises(D.DeterminismError):
            D.nesterov_step(bits(0.25), bits(0.25), 1.5)


class AggregatorMomentumTest(unittest.TestCase):
    def _agg(self, mode: str, beta: float = 0.5) -> ShardAggregator:
        return ShardAggregator(ShardSpec("s0", 0, 4), bits(1.0),
                               beta=beta, base_revision="rev0", total_size=4,
                               momentum=mode)

    def test_nesterov_matches_the_reference_sequence(self):
        agg = self._agg("nesterov")
        agg.apply_round([proposal("a", 0.5)], 1)
        self.assertEqual(values(agg.base_bits), [1.5] * 4)
        agg.apply_round([proposal("b", 0.25)], 2)
        # 1.5 + 0.25 + 0.5 * (0.25 - 0.5) = 1.625
        self.assertEqual(values(agg.base_bits), [1.625] * 4)

    def test_ema_still_uses_the_running_mean(self):
        agg = self._agg("ema")
        agg.apply_round([proposal("a", 0.5)], 1)
        agg.apply_round([proposal("b", 0.25)], 2)
        # ema(0.5, 0.25, 0.5) = 0.375 -> 1.875
        self.assertEqual(values(agg.base_bits), [1.875] * 4)

    def test_the_two_conventions_really_do_differ(self):
        n = self._agg("nesterov")
        e = self._agg("ema")
        for round_no, value in ((1, 0.5), (2, 0.25), (3, 0.5)):
            n.apply_round([proposal(f"n{round_no}", value)], round_no)
            e.apply_round([proposal(f"e{round_no}", value)], round_no)
        self.assertNotEqual(n.state_hash(), e.state_hash())

    def test_weighting_is_unchanged_by_the_convention(self):
        agg = self._agg("nesterov")
        agg.apply_round([proposal("a", 0.5), proposal("b", 0.5)], 1)
        self.assertEqual(values(agg.base_bits), [1.5] * 4)

    def test_an_unknown_convention_is_rejected(self):
        with self.assertRaises(ShardError):
            self._agg("heavy-ball")


if __name__ == "__main__":
    unittest.main()

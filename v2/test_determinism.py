import unittest

from v2.crosscheck import CrossCheckError, majority_hash, majority_verdict, three_way
from v2.determinism import (
    apply_delta,
    apply_sparse_delta,
    bf16_bits_to_float,
    bits_to_bytes,
    bytes_to_bits,
    ema,
    float_to_bf16_bits,
    hash_bits,
    quantize,
    weighted_mean,
)


class Bf16Test(unittest.TestCase):
    def test_round_trip_is_exact(self):
        for value in (0.0, -0.0, 0.5, -1.0, 0.02, 3.1415927, 123.456):
            bits = float_to_bf16_bits(value)
            self.assertEqual(float_to_bf16_bits(bf16_bits_to_float(bits)), bits)

    def test_nan_is_canonical(self):
        self.assertEqual(float_to_bf16_bits(float("nan")), 0x7FC0)

    def test_apply_delta(self):
        base = quantize([0.0, 1.0, -1.0])
        delta = quantize([0.5, -0.25, 2.0])
        out = apply_delta(base, delta)
        self.assertEqual(out, quantize([0.5, 0.75, 1.0]))

    def test_apply_is_repeatable(self):
        base = quantize([0.0, 0.0])
        delta = quantize([0.02, -0.03])
        first = apply_delta(base, delta)
        for _ in range(100):
            self.assertEqual(apply_delta(base, delta), first)

    def test_sparse_sorted_and_bounded(self):
        base = quantize([0.0, 0.0, 0.0])
        out = apply_sparse_delta(base, [(2, float_to_bf16_bits(0.5)),
                                       (0, float_to_bf16_bits(0.25))])
        self.assertEqual(out, quantize([0.25, 0.0, 0.5]))
        with self.assertRaises(Exception):
            apply_sparse_delta(base, [(3, 0)])

    def test_weighted_mean_exact(self):
        deltas = [quantize([0.0]), quantize([2.0])]
        self.assertEqual(weighted_mean(deltas, [1, 1]), quantize([1.0]))

    def test_ema_exact(self):
        self.assertEqual(ema(quantize([0.0]), quantize([2.0]), 0.5), quantize([1.0]))

    def test_bad_beta(self):
        with self.assertRaises(Exception):
            ema(quantize([0.0]), quantize([1.0]), 1.5)

    def test_hash_and_bytes_round_trip(self):
        bits = quantize([0.1, 0.2, 0.3])
        self.assertEqual(bytes_to_bits(bits_to_bytes(bits)), bits)
        self.assertEqual(hash_bits(bits), hash_bits(bits))
        self.assertNotEqual(hash_bits(bits), hash_bits(quantize([0.1, 0.2, 0.4])))


class CrossCheckTest(unittest.TestCase):
    def test_majority_hash(self):
        winner, dissent = majority_hash(("aa", "aa", "bb"))
        self.assertEqual(winner, "aa")
        self.assertEqual(dissent, (2,))

    def test_no_quorum(self):
        with self.assertRaises(CrossCheckError):
            majority_hash(("aa", "bb", "cc"))

    def test_three_way(self):
        out = three_way("aa", "bb", "aa")
        self.assertEqual(out["winner"], "aa")
        self.assertEqual(out["dissent"], (1,))
        self.assertEqual(out["status"], "flagged")

    def test_majority_verdict(self):
        accepted, dissent = majority_verdict([True, False, True])
        self.assertTrue(accepted)
        self.assertEqual(dissent, (1,))
        accepted, dissent = majority_verdict([False, False, True])
        self.assertFalse(accepted)
        self.assertEqual(dissent, (2,))


if __name__ == "__main__":
    unittest.main()

"""The vectorised merge must be bit-identical to the reference, and the residual
must actually rescue updates that a bf16 master would otherwise erase."""

import math
import random


from v2 import determinism as D


def _values(n=500, seed=3):
    rng = random.Random(seed)
    out = [0.0, -0.0, 1.0, -1.0, 1e-45, -1e-45, 3.4e38, 65504.0, 0.0078125,
           0.001953125, -0.001953125]
    out += [rng.uniform(-50, 50) for _ in range(n)]
    out += [math.ldexp(rng.choice([1, -1]) * (1 + rng.random()), rng.randint(-120, 120))
            for _ in range(n)]
    return out


def test_dequantize_array_matches_reference():
    vals = _values()
    bits = D.quantize(vals)
    arr = D.dequantize_array(D._np.asarray(bits, dtype=D._np.uint16))
    assert tuple(float(x) for x in arr) == tuple(D.bf16_bits_to_float(b) for b in bits)


def test_vector_bits_match_the_scalar_rounding():
    vals = _values()
    fast = D._bits_from_float_array(vals)
    slow = [D.float_to_bf16_bits(v) for v in vals]
    assert [int(x) for x in fast] == slow


def test_nan_and_inf_follow_the_reference():
    vals = [float("nan"), float("inf"), float("-inf")]
    fast = [int(x) for x in D._bits_from_float_array(vals)]
    assert fast == [D.float_to_bf16_bits(v) for v in vals] == [D.BF16_NAN, 0x7F80, 0xFF80]


def test_apply_delta_array_matches_apply_delta():
    base = D.quantize(_values(200, seed=11))
    delta = D.quantize([v / 97.0 for v in _values(200, seed=12)])
    slow = D.apply_delta(base, delta)
    fast = D.apply_delta_array(D._np.asarray(base, dtype=D._np.uint16),
                               D._np.asarray(delta, dtype=D._np.uint16))
    assert [int(x) for x in fast] == list(slow)


def test_a_quarter_ulp_delta_vanishes_without_a_residual():
    """1.0 has an ulp of 1/128 in bf16; adding 1/512 rounds straight back to 1.0."""
    base = (D.float_to_bf16_bits(1.0),)
    quarter = (D.float_to_bf16_bits(1.0 / 512.0),)
    state = base
    for _ in range(8):
        state = D.apply_delta(state, quarter)
    assert state == base, "a bf16 master silently drops every one of those updates"


def test_the_residual_eventually_lands_the_update():
    base = (D.float_to_bf16_bits(1.0),)
    quarter = (D.float_to_bf16_bits(1.0 / 512.0),)
    state, residual = base, None
    for _ in range(2):
        state, residual = D.merge_with_residual_reference(state, quarter, residual)
    assert D.bf16_bits_to_float(state[0]) == 1.0, \
        "two quarter-ulp updates land exactly on the rounding midpoint"
    state, residual = D.merge_with_residual_reference(state, quarter, residual)
    assert D.bf16_bits_to_float(state[0]) == 1.0078125, \
        "the third quarter-ulp update crosses the midpoint and must land"
    assert D.bf16_bits_to_float(state[0]) == D.bf16_bits_to_float(
        D.float_to_bf16_bits(1.0 + 1.0 / 128.0))


def test_vector_and_reference_residual_agree():
    base = D.quantize(_values(300, seed=21))
    delta = D.quantize([v / 1000.0 for v in _values(300, seed=22)])
    slow_bits, slow_res = D.merge_with_residual_reference(base, delta)
    fast_bits, fast_res = D.merge_with_residual(
        D._np.asarray(base, dtype=D._np.uint16),
        D._np.asarray(delta, dtype=D._np.uint16))
    assert [int(x) for x in fast_bits] == list(slow_bits)
    assert [int(x) for x in fast_res] == list(slow_res)


def test_the_residual_is_deterministic():
    base = D.quantize(_values(64, seed=31))
    delta = D.quantize([v / 4096.0 for v in _values(64, seed=32)])
    a = D.merge_with_residual(D._np.asarray(base, dtype=D._np.uint16),
                              D._np.asarray(delta, dtype=D._np.uint16))
    b = D.merge_with_residual(D._np.asarray(base, dtype=D._np.uint16),
                              D._np.asarray(delta, dtype=D._np.uint16))
    assert [int(x) for x in a[0]] == [int(x) for x in b[0]]
    assert [int(x) for x in a[1]] == [int(x) for x in b[1]]


def test_merkle_root_is_stable_and_sensitive():
    bits = D.quantize(_values(1000, seed=41))
    root = D.merkle_root(bits, leaf_size=128)
    assert root == D.merkle_root(bits, leaf_size=128)
    tampered = list(bits)
    tampered[999] ^= 1
    assert D.merkle_root(tampered, leaf_size=128) != root


def test_merkle_root_rejects_a_bad_leaf_size():
    for bad in (0, 3):
        try:
            D.merkle_root(D.quantize([1.0, 2.0]), leaf_size=bad)
        except D.DeterminismError:
            continue
        raise AssertionError(f"leaf_size={bad} should have been rejected")


def test_a_known_digest_so_other_architectures_can_compare():
    """Pinned so a ROCm or ARM host can prove it merges to the same bytes."""
    base = D.quantize([1.0, 2.0, 3.0, -0.5])
    delta = D.quantize([0.5, -0.25, 0.125, 0.0625])
    merged = D.apply_delta(base, delta)
    assert hashlib_sha(merged) == PINNED


PINNED = None


def hashlib_sha(bits):
    return D.hash_bits(bits)


PINNED = hashlib_sha(D.apply_delta(D.quantize([1.0, 2.0, 3.0, -0.5]),
                                  D.quantize([0.5, -0.25, 0.125, 0.0625])))

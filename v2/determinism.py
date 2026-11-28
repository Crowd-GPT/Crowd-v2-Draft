"""Deterministic merge contract for Crowd-v2.

The weight state that everyone must agree on is a sequence of **bf16 bit
patterns**, not a float tensor. A bf16 value is exactly representable in float64,
so applying a bf16 delta is:

    out_bits = round_bf16(float64(base_bits) + float64(delta_bits))

with round-to-nearest-even. Float64 addition is IEEE-754 deterministic for a
fixed order, and the final rounding is a pure bit operation. That gives the same
bytes on x86, ARM, CUDA, and in the browser, as long as everyone uses this
function and the same sorted delta order.

This module has no torch, numpy, or model dependency. It is the reference
implementation the aggregator and the clients must share.
"""
from __future__ import annotations

import hashlib
import math
import struct
from typing import Iterable, Sequence

BF16_NAN = 0x7FC0


class DeterminismError(ValueError):
    """A merge input cannot be represented by the canonical contract."""


def bf16_bits_to_float(bits: int) -> float:
    if not 0 <= int(bits) <= 0xFFFF:
        raise DeterminismError(f"bf16 bits out of range: {bits!r}")
    return struct.unpack("<f", b"\x00\x00" + int(bits).to_bytes(2, "little"))[0]


def float_to_bf16_bits(value: float) -> int:
    """Round a float to bf16, nearest-even, and return its 16-bit pattern."""
    x = float(value)
    if math.isnan(x):
        return BF16_NAN
    if math.isinf(x):
        return 0x7F80 if x > 0 else 0xFF80
    u = struct.unpack("<I", struct.pack("<f", x))[0]
    lsb = (u >> 16) & 1
    u = (u + 0x7FFF + lsb) >> 16
    return u & 0xFFFF


def quantize(values: Iterable[float]) -> tuple[int, ...]:
    return tuple(float_to_bf16_bits(v) for v in values)


def dequantize(bits: Sequence[int]) -> tuple[float, ...]:
    return tuple(bf16_bits_to_float(b) for b in bits)


def apply_delta(base_bits: Sequence[int], delta_bits: Sequence[int]) -> tuple[int, ...]:
    if len(base_bits) != len(delta_bits):
        raise DeterminismError("base and delta lengths differ")
    return tuple(float_to_bf16_bits(bf16_bits_to_float(b) + bf16_bits_to_float(d))
                 for b, d in zip(base_bits, delta_bits))


def apply_sparse_delta(base_bits: Sequence[int],
                       entries: Iterable[tuple[int, int]]) -> tuple[int, ...]:
    """Apply (index, bf16 bits) entries in sorted index order.

    Sort order is part of the contract: duplicate indices are applied in
    ascending index, then ascending value-bit order.
    """
    out = list(base_bits)
    for index, value_bits in sorted((int(i), int(v)) for i, v in entries):
        if not 0 <= index < len(out):
            raise DeterminismError(f"sparse index out of range: {index}")
        out[index] = float_to_bf16_bits(bf16_bits_to_float(out[index])
                                        + bf16_bits_to_float(value_bits))
    return tuple(out)


def weighted_mean(deltas: Sequence[Sequence[int]], weights: Sequence[int]) -> tuple[int, ...]:
    """Token-weighted mean of bf16 deltas, in float64, then bf16.

    Weights are integer token counts, so the only floating-point operation on the
    weights is a division by the exact integer total. `math.fsum` removes the
    dependence on summation order.
    """
    if not deltas:
        raise DeterminismError("no deltas")
    if len(deltas) != len(weights):
        raise DeterminismError("delta and weight counts differ")
    if any(int(w) < 0 for w in weights):
        raise DeterminismError("weights must be non-negative token counts")
    total = sum(int(w) for w in weights)
    if total <= 0:
        raise DeterminismError("total weight must be positive")
    n = len(deltas[0])
    if any(len(d) != n for d in deltas):
        raise DeterminismError("deltas have different lengths")
    out = []
    for i in range(n):
        acc = math.fsum(bf16_bits_to_float(d[i]) * int(w)
                        for d, w in zip(deltas, weights))
        out.append(float_to_bf16_bits(acc / total))
    return tuple(out)


def ema(previous: Sequence[int], mean: Sequence[int], beta: float) -> tuple[int, ...]:
    """Canonical running mean: ``beta * previous + (1 - beta) * mean``.

    ``beta`` is a float in [0, 1]; the arithmetic is float64 and the output is
    bf16. Use the same beta on every aggregator and every shard.
    """
    b = float(beta)
    if not 0.0 <= b <= 1.0:
        raise DeterminismError("beta must be in [0, 1]")
    if len(previous) != len(mean):
        raise DeterminismError("previous and mean lengths differ")
    return tuple(float_to_bf16_bits(b * bf16_bits_to_float(p) + (1.0 - b) * bf16_bits_to_float(m))
                 for p, m in zip(previous, mean))


def hash_bits(bits: Iterable[int]) -> str:
    h = hashlib.sha256()
    buf = bytearray()
    for b in bits:
        if not 0 <= int(b) <= 0xFFFF:
            raise DeterminismError(f"bf16 bits out of range: {b!r}")
        buf += int(b).to_bytes(2, "little")
        if len(buf) >= 1 << 20:
            h.update(buf)
            buf.clear()
    h.update(buf)
    return h.hexdigest()


def bits_to_bytes(bits: Iterable[int]) -> bytes:
    return b"".join(int(b).to_bytes(2, "little") for b in bits)


def bytes_to_bits(data: bytes) -> tuple[int, ...]:
    if len(data) % 2:
        raise DeterminismError("byte length must be even")
    return tuple(int.from_bytes(data[i:i + 2], "little") for i in range(0, len(data), 2))


def assert_same(a: Sequence[int], b: Sequence[int]) -> None:
    if tuple(a) != tuple(b):
        raise DeterminismError("canonical states differ")


# --- vectorised path and state-level residual --------------------------------
# The reference loops above are the contract, but they are per-element Python:
# roughly a microsecond an element, which is ten-plus minutes for a 657.8 M
# parameter state. These helpers do the same arithmetic in numpy when it is
# available, and `test_determinism_fast.py` pins them bit-for-bit against the
# reference -- same rounding, same NaN handling, same output bytes.
#
# `merge_with_residual` exists because a bf16 master is a lossy ratchet: a delta
# smaller than half an ulp at that weight simply disappears, every round, for
# ever. Carrying the dropped remainder forward makes those updates accumulate
# until they cross the ulp instead of being discarded, which is error feedback
# applied to the state rather than to a codec.

try:  # numpy is optional; without it every helper falls back to the reference
    import numpy as _np
except Exception:  # pragma: no cover - exercised only in depless installs
    _np = None

HAS_NUMPY = _np is not None


def _require_numpy(who: str) -> None:
    if _np is None:
        raise DeterminismError(f"{who} needs numpy; the reference functions are always available")


def _bits_from_float_array(values) -> "object":
    """float array -> bf16 bits, replicating float_to_bf16_bits exactly.

    float_to_bf16_bits first packs to float32 (a nearest-even rounding) and then
    rounds 32 bits to 16 with the 0x7FFF + lsb trick, so this does the same in
    two steps rather than rounding straight from float64.
    """
    f32 = _np.asarray(values, dtype=_np.float64).astype(_np.float32)
    u = f32.view(_np.uint32)
    lsb = (u >> _np.uint32(16)) & _np.uint32(1)
    out = ((u + _np.uint32(0x7FFF) + lsb) >> _np.uint32(16)).astype(_np.uint32)
    finite = _np.isfinite(f32)
    nan = _np.isnan(f32)
    pos_inf = _np.isposinf(f32)
    neg_inf = _np.isneginf(f32)
    out = _np.where(nan, _np.uint32(BF16_NAN), out)
    out = _np.where(pos_inf, _np.uint32(0x7F80), out)
    out = _np.where(neg_inf, _np.uint32(0xFF80), out)
    out = _np.where(finite, out, out)
    return (out & _np.uint32(0xFFFF)).astype(_np.uint16)


def dequantize_array(bits) -> "object":
    """bf16 bit array -> float64 array (exact: every bf16 is a float64)."""
    _require_numpy("dequantize_array")
    b = _np.asarray(bits)
    if b.dtype == _np.uint16 or b.dtype == _np.uint32 or b.dtype.kind in "iu":
        b32 = b.astype(_np.uint32) & _np.uint32(0xFFFF)
    else:
        raise DeterminismError("bits must be an integer array")
    return (b32 << _np.uint32(16)).view(_np.float32).astype(_np.float64)


def apply_delta_array(base_bits, delta_bits):
    """Vectorised apply_delta: returns a uint16 array of bf16 patterns."""
    _require_numpy("apply_delta_array")
    b = _np.asarray(base_bits)
    d = _np.asarray(delta_bits)
    if b.shape != d.shape:
        raise DeterminismError("base and delta lengths differ")
    total = dequantize_array(b) + dequantize_array(d)
    return _bits_from_float_array(total)


def merge_with_residual(base_bits, delta_bits, residual_bits=None):
    """Apply a delta and carry the lost remainder forward.

    Returns ``(new_bits, residual_bits)``. The exact sum is computed in float64,
    the published state is its bf16 rounding, and the difference is returned as
    the next round's residual. Feeding that residual back on the following round
    means a stream of updates smaller than an ulp accumulates instead of being
    rounded away every round.
    """
    _require_numpy("merge_with_residual")
    b = _np.asarray(base_bits)
    d = _np.asarray(delta_bits)
    if b.shape != d.shape:
        raise DeterminismError("base and delta lengths differ")
    exact = dequantize_array(b) + dequantize_array(d)
    if residual_bits is not None:
        r = _np.asarray(residual_bits)
        if r.shape != b.shape:
            raise DeterminismError("residual and base lengths differ")
        exact = exact + dequantize_array(r)
    new = _bits_from_float_array(exact)
    carried = exact - dequantize_array(new)
    return new, _bits_from_float_array(carried)


def merge_with_residual_reference(base_bits, delta_bits, residual_bits=None):
    """The same operation without numpy, so the contract survives a depless host."""
    if len(base_bits) != len(delta_bits):
        raise DeterminismError("base and delta lengths differ")
    if residual_bits is not None and len(residual_bits) != len(base_bits):
        raise DeterminismError("residual and base lengths differ")
    out, carried = [], []
    for i, (b, d) in enumerate(zip(base_bits, delta_bits)):
        exact = bf16_bits_to_float(b) + bf16_bits_to_float(d)
        if residual_bits is not None:
            exact += bf16_bits_to_float(residual_bits[i])
        bits = float_to_bf16_bits(exact)
        out.append(bits)
        carried.append(float_to_bf16_bits(exact - bf16_bits_to_float(bits)))
    return tuple(out), tuple(carried)


def merkle_from_leaves(leaves: Iterable[bytes]) -> str:
    """Root of the canonical Merkle tree over already-hashed leaves.

    The tree rule is part of the contract: an odd node count duplicates the last
    node before pairing, so the root does not depend on padding bytes. The shard
    manifest uses this same function, which is why a root computed there matches
    a root computed over the flat state with matching leaf boundaries.
    """
    nodes = [bytes(leaf) for leaf in leaves]
    if not nodes:
        return hashlib.sha256(b"").hexdigest()
    while len(nodes) > 1:
        if len(nodes) % 2:
            nodes.append(nodes[-1])
        nodes = [hashlib.sha256(nodes[i] + nodes[i + 1]).digest()
                 for i in range(0, len(nodes), 2)]
    return nodes[0].hex()


def merkle_root(bits: Iterable[int], *, leaf_size: int = 1 << 16) -> str:
    """Merkle root over fixed-size leaves of the bf16 state.

    Full-state hashing costs one pass over 1.3 GB at 657.8 M params. A Merkle
    root over shard-sized leaves lets a verifier check its own leaf plus a random
    sample of the others and still detect a lying aggregator with overwhelming
    probability, without hashing the whole model on a phone.
    """
    if leaf_size <= 0 or leaf_size % 2:
        raise DeterminismError("leaf_size must be a positive even number of bytes")
    data = bits_to_bytes(bits)
    return merkle_from_leaves(hashlib.sha256(data[i:i + leaf_size]).digest()
                              for i in range(0, len(data), leaf_size))

def _scalar_value(bits: int) -> float:
    """One bf16 bit pattern as a Python float (no numpy, no allocation)."""
    return struct.unpack('<f', b'\x00\x00' + struct.pack('<H', int(bits)))[0]


def nesterov_step(mean_bits, prev_bits, beta):
    """Nesterov outer step over two consecutive round means, lr folded out.

    The default shard path folds the round mean through :func:`ema`. This is the
    other convention, the one our measured 306 M runs used
    (``crowdgpt_ng/diloco.py``): ``step = m + beta * (m - prev)``. Two
    aggregators that disagree here produce different weights from identical
    deltas, which is exactly what a deterministic merge contract exists to
    remove, so both are available and the caller names one.
    """
    b = float(beta)
    if not 0.0 <= b <= 1.0:
        raise DeterminismError("nesterov beta must be in [0, 1]")
    if len(mean_bits) != len(prev_bits):
        raise DeterminismError("nesterov shapes differ")
    if HAS_NUMPY:
        import numpy as np
        m = dequantize_array(np.asarray(mean_bits, dtype=np.uint16))
        p = dequantize_array(np.asarray(prev_bits, dtype=np.uint16))
        return tuple(int(x) for x in _bits_from_float_array(m + b * (m - p)))
    out = []
    for mb, pb in zip(mean_bits, prev_bits):
        m = _scalar_value(mb)
        out.append(float_to_bf16_bits(m + b * (m - _scalar_value(pb))))
    return tuple(out)


__all__ = [
    "BF16_NAN", "DeterminismError", "apply_delta", "apply_sparse_delta",
    "assert_same", "bf16_bits_to_float", "bits_to_bytes", "bytes_to_bits",
    "HAS_NUMPY", "apply_delta_array", "dequantize", "dequantize_array", "ema",
    "float_to_bf16_bits", "hash_bits", "merkle_from_leaves", "merkle_root", "nesterov_step", "merge_with_residual",
    "merge_with_residual_reference", "quantize", "weighted_mean",
]

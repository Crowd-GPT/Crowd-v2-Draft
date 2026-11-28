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


__all__ = [
    "BF16_NAN", "DeterminismError", "apply_delta", "apply_sparse_delta",
    "assert_same", "bf16_bits_to_float", "bits_to_bytes", "bytes_to_bits",
    "dequantize", "ema", "float_to_bf16_bits", "hash_bits", "quantize",
    "weighted_mean",
]

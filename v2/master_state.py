"""A wider master state, so a thousand small updates are not rounded away.

A bf16 master is a lossy ratchet. A delta smaller than half an ulp at that
weight rounds away, every round, for ever: the published weights stop tracking
the work the peers actually did, and no care at the edges fixes it.

:func:`v2.determinism.merge_with_residual` recovers most of that by carrying the
dropped remainder into the next round. This module is the other standard answer:
keep the accumulator in float32 (or float64), apply every delta to it exactly,
and derive the published bf16 state from it. The published state is still the
only thing peers agree on, and it is still a pure function of the master, so
nothing at the wire changes.

The tradeoff is memory: an fp32 master at 657.8 M parameters is 2.6 GB against
1.3 GB for the published bf16 state, and it pays off only on the aggregator,
which is where the accumulator lives.

Precision is part of the contract. float32 addition is IEEE-754 deterministic
for a fixed order, and every bf16 value is exactly representable in float32, so
two aggregators that apply the same sorted deltas to the same master get the
same bytes on x86, ARM and CUDA. float64 is offered for reference runs; it
doubles the memory, and `test_float64_master_publishes_the_same_bits` shows it
does not change the published state at these magnitudes, because bf16 is far
coarser than either accumulator.
"""
from __future__ import annotations

import struct
from typing import Sequence

from . import determinism as _d
from .determinism import DeterminismError, bf16_bits_to_float, float_to_bf16_bits

if _d.HAS_NUMPY:
    import numpy as _np

_STORAGE_BYTES = {"float32": 4, "float64": 8}


def _check_bits(bits, what: str) -> None:
    """Reject anything that is not a 16-bit pattern before a cast wraps it."""
    if _d.HAS_NUMPY:
        b = _np.asarray(bits)
        if b.size and (int(b.min()) < 0 or int(b.max()) > 0xFFFF):
            raise DeterminismError(f"{what}: bf16 bits out of range")
        return
    for b in bits:
        if not 0 <= int(b) <= 0xFFFF:
            raise DeterminismError(f"{what}: bf16 bits out of range: {b!r}")


def _f32(value: float) -> float:
    """A Python float rounded to the nearest float32 (the storage image)."""
    return struct.unpack("<f", struct.pack("<f", float(value)))[0]


def _bf16_as_float32(bits):
    """bf16 bit array -> float32 array, exact and without a float64 detour."""
    b = _np.asarray(bits, dtype=_np.uint32) & _np.uint32(0xFFFF)
    return (b << _np.uint32(16)).view(_np.float32)


class MasterState:
    """An accumulator kept wider than bf16, publishing bf16 on demand."""

    def __init__(self, base_bits: Sequence[int], *, dtype: str = "float32") -> None:
        if dtype not in _STORAGE_BYTES:
            raise DeterminismError(f"master dtype must be one of {sorted(_STORAGE_BYTES)}")
        self.dtype = dtype
        _check_bits(base_bits, "base")
        if _d.HAS_NUMPY:
            storage = _np.float32 if dtype == "float32" else _np.float64
            self.master = _bf16_as_float32(base_bits).astype(storage)
        else:
            self.master = [_f32(bf16_bits_to_float(b)) if dtype == "float32"
                           else bf16_bits_to_float(b) for b in base_bits]

    def __len__(self) -> int:
        return len(self.master)

    @property
    def bytes(self) -> int:
        """Bytes the master occupies, for the memory-budget comparison."""
        return len(self) * _STORAGE_BYTES[self.dtype]

    def _validate_delta(self, delta_bits, rounding: str) -> None:
        if len(delta_bits) != len(self):
            raise DeterminismError("delta and master lengths differ")
        _check_bits(delta_bits, "delta")
        if rounding != "nearest":
            raise DeterminismError("rounding must be 'nearest'")

    def _add_scalar(self, delta_bits) -> None:
        if self.dtype == "float32":
            self.master = [_f32(m + _f32(bf16_bits_to_float(b)))
                           for m, b in zip(self.master, delta_bits)]
        else:
            self.master = [m + bf16_bits_to_float(b)
                           for m, b in zip(self.master, delta_bits)]

    def apply_array(self, delta_bits: Sequence[int], *, rounding: str = "nearest"):
        """Add a bf16 delta to the master and return the published uint16 array.

        This is the call an aggregator holding 657.8 M weights makes; the tuple
        variant below exists so the merge contract can be compared as values.
        """
        _d._require_numpy("MasterState.apply_array")
        self._validate_delta(delta_bits, rounding)
        delta = _bf16_as_float32(delta_bits)
        if self.master.dtype == _np.float32:
            self.master += delta
        else:
            self.master += delta.astype(_np.float64)
        return self.publish_array()

    def apply(self, delta_bits: Sequence[int], *, rounding: str = "nearest") -> tuple[int, ...]:
        """``apply_array`` as a tuple of bf16 bit patterns."""
        self._validate_delta(delta_bits, rounding)
        if _d.HAS_NUMPY:
            return tuple(int(v) for v in self.apply_array(delta_bits))
        self._add_scalar(delta_bits)
        return tuple(float_to_bf16_bits(v) for v in self.master)

    def publish_array(self):
        """The published bf16 state as a uint16 array, without changing it."""
        _d._require_numpy("MasterState.publish_array")
        return _d._bits_from_float_array(_np.asarray(self.master, dtype=_np.float64))

    def publish(self, *, rounding: str = "nearest") -> tuple[int, ...]:
        """The published bf16 state as a tuple of bit patterns."""
        if rounding != "nearest":
            raise DeterminismError("rounding must be 'nearest'")
        if _d.HAS_NUMPY:
            return tuple(int(v) for v in self.publish_array())
        return tuple(float_to_bf16_bits(v) for v in self.master)

    def drift(self):
        """Signed distance from each published bit pattern to the master."""
        if not _d.HAS_NUMPY:
            return [m - bf16_bits_to_float(float_to_bf16_bits(m)) for m in self.master]
        return self.master.astype(_np.float64) - _d.dequantize_array(self.publish_array())

    def max_drift(self) -> float:
        """Largest ``|published - master|``, i.e. the worst rounding error."""
        drift = self.drift()
        if _d.HAS_NUMPY:
            return float(_np.max(_np.abs(drift))) if len(self) else 0.0
        return max((abs(d) for d in drift), default=0.0)


__all__ = ["MasterState"]

"""Sparse transport for deltas: send the largest coordinates, remember the rest.

At 657.8 M parameters a bf16 delta is 1.3 GB, per client, per round. That is the
number that decides whether a volunteer on a home uplink can take part at all,
and it is the reason the measured 306 M runs used a sparse codec: ngd1r bought
8.7x fewer bytes for +0.11 nats of loss.

This module provides the codec and the thing that makes a sparse codec usable
over many rounds: **error feedback**. Truncating the small coordinates loses
them permanently, and over a few hundred rounds the loss is not small
coordinates any more, it is whatever those coordinates were adding up to. Error
feedback keeps the discarded remainder and adds it to the next round's delta, so
the truncation error is carried forward instead of thrown away. That is the same
idea as the residual in :mod:`v2.determinism`, applied to transport.

The wire format is deliberately simple enough for a client to implement from the
document: a header of ``size`` (uint32) and ``count`` (uint32), then ``count``
index/value pairs with a uint32 index and a bf16 value, six bytes each. Indices
are ascending, so two encoders that select the same set produce the same bytes.

Determinism matters here for the same reason it does everywhere in v2: a
decoder that reconstructs a different vector on two hosts breaks the merge
contract. Selection is by descending magnitude with the index as tie-break, and
decoding writes into a zero-filled array in index order.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, replace
from typing import Optional, Sequence

from . import determinism as _d

try:
    import numpy as np
except ImportError:  # pragma: no cover - v2 requires numpy in practice
    np = None

__all__ = [
    "SparseDelta",
    "SparseError",
    "FeedbackEncoder",
    "decode",
    "encode",
    "select_topk",
]

SCHEMA = "crowd-v2-sparse/1"
HEADER_BYTES = 8          # size (uint32) + count (uint32)
PAIR_BYTES = 6            # index (uint32) + value (bf16)


class SparseError(ValueError):
    """A delta cannot be encoded or decoded under this contract."""


def _require_numpy():
    if np is None:
        raise SparseError("sparse transport needs numpy")
    return np


def _bits_array(bits) -> "np.ndarray":
    np = _require_numpy()
    array = np.asarray(bits, dtype=np.uint16)
    if array.ndim != 1:
        raise SparseError("a delta must be one-dimensional")
    return array


def select_topk(values, keep: int) -> tuple:
    """Indices of the ``keep`` largest magnitudes, ascending, plus their values.

    Ties are broken by index so two hosts that see the same vector select the
    same coordinates. ``values`` is any 1-D float array.
    """
    np = _require_numpy()
    values = np.asarray(values)
    if values.ndim != 1:
        raise SparseError("a delta must be one-dimensional")
    total = values.size
    if keep < 0 or keep > total:
        raise SparseError(f"keep must be between 0 and {total}")
    if keep == 0:
        return np.zeros(0, dtype=np.uint32), np.zeros(0, dtype=np.float64)
    magnitudes = np.abs(values)
    # lexsort with the negative magnitude as the primary key and the index as
    # the tie-break gives a total order, so selection is a pure function of the
    # input rather than of the sort implementation's stability.
    order = np.lexsort((np.arange(total), -magnitudes))[:keep]
    indices = np.sort(order.astype(np.uint32))
    return indices, values[indices]


@dataclass(frozen=True)
class SparseDelta:
    """One encoded delta: ascending indices and the bf16 bits at those indices."""

    size: int
    indices: tuple
    values: tuple
    schema: str = SCHEMA

    def validate(self) -> "SparseDelta":
        if self.schema != SCHEMA:
            raise SparseError(f"unknown schema {self.schema!r}")
        if self.size <= 0:
            raise SparseError("size must be positive")
        if len(self.indices) != len(self.values):
            raise SparseError("indices and values must be the same length")
        if len(self.indices) > self.size:
            raise SparseError("more values than the delta has coordinates")
        previous = -1
        for index in self.indices:
            if not 0 <= index < self.size:
                raise SparseError(f"index {index} is outside the delta")
            if index <= previous:
                raise SparseError("indices must be strictly ascending")
            previous = index
        for value in self.values:
            if not 0 <= value <= 0xFFFF:
                raise SparseError("values must be bf16 bit patterns")
        return self

    @property
    def count(self) -> int:
        return len(self.indices)

    @property
    def wire_bytes(self) -> int:
        return HEADER_BYTES + PAIR_BYTES * self.count

    @property
    def ratio(self) -> float:
        """Encoded size over the dense bf16 size of the same delta."""
        return self.wire_bytes / (2.0 * self.size)

    def as_dict(self) -> dict:
        return {"schema": self.schema, "size": self.size,
                "indices": list(self.indices), "values": list(self.values)}

    @classmethod
    def from_dict(cls, payload: dict) -> "SparseDelta":
        try:
            delta = cls(size=int(payload["size"]),
                        indices=tuple(int(i) for i in payload["indices"]),
                        values=tuple(int(v) for v in payload["values"]),
                        schema=str(payload.get("schema", SCHEMA)))
        except (KeyError, TypeError, ValueError) as exc:
            raise SparseError(f"unreadable sparse delta: {exc}") from exc
        return delta.validate()

    def to_bytes(self) -> bytes:
        np = _require_numpy()
        self.validate()
        # Little-endian and packed: a volunteer on a big-endian host must
        # produce the same bytes, and the 6-byte pair size is what the byte
        # budget is computed from.
        header = np.asarray([self.size, self.count],
                            dtype="<u4").tobytes()
        if not self.count:
            return header
        pairs = np.empty(self.count,
                         dtype=np.dtype([("index", "<u4"), ("value", "<u2")],
                                        align=False))
        pairs["index"] = np.asarray(self.indices, dtype=np.uint32)
        pairs["value"] = np.asarray(self.values, dtype=np.uint16)
        return header + pairs.tobytes()

    @classmethod
    def from_bytes(cls, payload: bytes) -> "SparseDelta":
        np = _require_numpy()
        if len(payload) < HEADER_BYTES:
            raise SparseError("sparse delta is shorter than its header")
        size, count = (int(x) for x in np.frombuffer(payload[:HEADER_BYTES],
                                                     dtype="<u4"))
        expected = HEADER_BYTES + PAIR_BYTES * count
        if len(payload) != expected:
            raise SparseError(
                f"sparse delta says {count} values, which needs {expected} bytes, "
                f"but {len(payload)} arrived")
        if count == 0:
            return cls(size=size, indices=(), values=()).validate()
        pairs = np.frombuffer(
            payload[HEADER_BYTES:],
            dtype=np.dtype([("index", "<u4"), ("value", "<u2")], align=False))
        indices = pairs["index"].astype(np.uint32)
        values = pairs["value"]
        return cls(size=size,
                   indices=tuple(int(i) for i in indices),
                   values=tuple(int(v) for v in values)).validate()


def encode(bits, keep: int) -> SparseDelta:
    """Encode a dense bf16 delta, keeping the ``keep`` largest coordinates."""
    array = _bits_array(bits)
    values = _d.dequantize_array(array)
    indices, selected = select_topk(values, int(keep))
    kept_bits = tuple(int(v) for v in
                      _d._bits_from_float_array(selected.astype(np.float64)))
    return SparseDelta(size=int(array.size),
                       indices=tuple(int(i) for i in indices),
                       values=kept_bits).validate()


def decode(delta: SparseDelta) -> "np.ndarray":
    """Reconstruct the dense float64 vector; absent coordinates are zero."""
    np = _require_numpy()
    delta.validate()
    out = np.zeros(delta.size, dtype=np.float64)
    if delta.count:
        out[np.asarray(delta.indices, dtype=np.int64)] = _d.dequantize_array(
            np.asarray(delta.values, dtype=np.uint16))
    return out


def rounds_until_empty(keep: int, size: int) -> int:
    """How many rounds a full sweep of the delta takes at this budget."""
    if keep <= 0:
        raise SparseError("keep must be positive")
    if size <= 0:
        raise SparseError("size must be positive")
    return -(-int(size) // int(keep))


class FeedbackEncoder:
    """Encode with error feedback: keep the part you dropped, send it later.

    Without this a coordinate that is always small is never sent, no matter how
    many rounds pass. With it, the discarded remainder accumulates and that
    coordinate eventually becomes large enough to make the cut, so the
    truncation error is bounded rather than compounding.
    """

    def __init__(self, size: int) -> None:
        np = _require_numpy()
        if size <= 0:
            raise SparseError("size must be positive")
        self.size = int(size)
        self.residual = np.zeros(self.size, dtype=np.float64)
        self.rounds = 0

    def encode(self, bits, keep: int) -> SparseDelta:
        np = _require_numpy()
        array = _bits_array(bits)
        if array.size != self.size:
            raise SparseError("delta size does not match the encoder")
        values = _d.dequantize_array(array) + self.residual
        indices, selected = select_topk(values, int(keep))
        kept_bits = _d._bits_from_float_array(selected)
        delta = SparseDelta(size=self.size,
                            indices=tuple(int(i) for i in indices),
                            values=tuple(int(v) for v in kept_bits)).validate()
        sent = np.zeros(self.size, dtype=np.float64)
        sent[np.asarray(delta.indices, dtype=np.int64)] = _d.dequantize_array(
            np.asarray(delta.values, dtype=np.uint16))
        self.residual = values - sent
        self.rounds += 1
        return delta

    def error_norm(self) -> float:
        np = _require_numpy()
        return float(np.linalg.norm(self.residual))

    def stats(self) -> dict:
        return {"size": self.size, "rounds": self.rounds,
                "errorNorm": round(self.error_norm(), 9)}


def main(argv=None) -> int:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--json", help="write the report here")
    args = parser.parse_args(argv)
    np = _require_numpy()
    rng = np.random.default_rng(11)
    size = 200_000
    bits = _d._bits_from_float_array(rng.normal(0.0, 1e-3, size))
    report = {"size": size, "denseBytes": 2 * size, "budgets": []}
    for keep in (size, size // 8, size // 32, size // 128):
        delta = encode(bits, keep)
        rebuilt = decode(delta)
        truth = _d.dequantize_array(np.asarray(bits, dtype=np.uint16))
        error = float(np.sqrt(np.mean((rebuilt - truth) ** 2)))
        report["budgets"].append({
            "keep": keep, "ratio": round(delta.ratio, 6),
            "bytes": delta.wire_bytes, "rms": error,
            "sweepRounds": rounds_until_empty(keep, size),
        })
        print(f"keep 1/{size // keep:<4} bytes {delta.wire_bytes:>8} "
              f"({delta.ratio * 100:6.2f}% of dense)  rms {error:.3e}  "
              f"sweep {rounds_until_empty(keep, size)} rounds")
    # A sent element costs six wire bytes (four index, two value) against two
    # for a dense bf16 element, so sparsity only pays below one third.
    print(f"crossover: sparse wins below 1/{PAIR_BYTES // 2} density "
          f"({PAIR_BYTES} bytes per sent element vs 2 dense)")
    # Error feedback over many rounds at a tight budget. No encoder can send
    # more than `keep` elements per round, so the budget sets the ceiling on
    # the mass delivered; what feedback changes is *which* elements go. Without
    # it the same top-k wins every round and the rest are never sent; with it
    # the unsent remainder accumulates until it out-ranks what was sent.
    keep = size // 64
    delta_small = _d._bits_from_float_array(np.full(size, 1e-5))
    want = 8 * float(np.mean(_d.dequantize_array(
        np.asarray(delta_small, dtype=np.uint16))))
    print(f"over 8 rounds at 1/{size // keep} "
          f"(the budget allows {8 * keep / size:.1%} of the element mass):")
    for label, feedback in (("no feedback", None),
                            ("feedback", FeedbackEncoder(size))):
        state = np.zeros(size, dtype=np.float64)
        sent = np.zeros(size, dtype=bool)
        for _ in range(8):
            if feedback is None:
                encoded = encode(delta_small, keep)
            else:
                encoded = feedback.encode(delta_small, keep)
            sent[np.ravel(encoded.indices)] = True
            state += decode(encoded)
        got = float(np.mean(state))
        extra = "" if feedback is None else (f"  residual "
                                             f"{feedback.error_norm():.3e}")
        print(f"  {label:<12} mean {got:.3e} of {want:.3e}  "
              f"coverage {float(sent.mean()):.2%}{extra}")
    if args.json:
        with open(args.json, "w") as handle:
            json.dump(report, handle, indent=1)
    print("SPARSE_DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

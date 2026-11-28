"""Per-shard commitments over the published state, with inclusion proofs.

`v2.determinism.merkle_root` shows the root of a Merkle tree over the weights
can be computed, but nothing in the draft published one, so Tier C verification
was an available helper rather than a code path. This module makes it a code
path: the aggregator publishes *one manifest per round*, and a verifier that
holds a single shard can check that shard against the round root without
downloading or hashing the rest of the model.

The key economy is that the tree is built over shards, not over weights. The
leaf of a shard is exactly its ``output_hash`` — the ``hash_bits`` digest the
``ShardResult`` already carries — so the coordinator assembles the manifest from
the results it has received with no extra pass over the weights. A verifier's
proof is then ``log2(shard_count)`` sibling digests, 32 bytes each.

The tree rule is the one in :func:`v2.determinism.merkle_from_leaves`, including
the duplicate-last rule for odd node counts, so a root here equals a root
computed over the flat state with the same leaf boundaries. That is asserted in
the tests, and it is what lets a JS client implement the check from the document.

What this does and does not prove: an inclusion proof binds one shard to a root
that the coordinator signed or that the peers agreed on. It does not, on its own,
prove that the *other* shards are honest — a verifier that checks one shard of
eight has verified one eighth of the state, and must sample further shards (or
compare roots with a peer) to widen that. Showing one shard's bytes were included
in the published root is the whole claim, and it is enough to stop an aggregator
from serving a verifier a state different from the one it committed to.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Iterable, Sequence

from .determinism import bits_to_bytes, hash_bits
from .protocol import digest_of

SCHEMA = "crowd-v2-shard-manifest/1"


class ManifestError(ValueError):
    """A shard manifest or proof does not fit the contract."""


def _hex(value: str, what: str) -> str:
    if not isinstance(value, str) or len(value) != 64:
        raise ManifestError(f"{what} must be a 32-byte hex digest")
    try:
        bytes.fromhex(value)
    except ValueError as exc:
        raise ManifestError(f"{what} is not hex: {exc}") from exc
    return value.lower()


def _levels(leaves: Sequence[bytes]) -> list[list[bytes]]:
    """Bottom-up tree levels, duplicating the last node when the count is odd."""
    levels = [list(leaves)]
    while len(levels[-1]) > 1:
        nodes = levels[-1]
        if len(nodes) % 2:
            nodes = nodes + [nodes[-1]]
        levels.append([hashlib.sha256(nodes[i] + nodes[i + 1]).digest()
                       for i in range(0, len(nodes), 2)])
    return levels


def _proof(levels: list[list[bytes]], index: int) -> tuple[str, ...]:
    proof = []
    for level in levels[:-1]:
        sibling = index ^ 1
        proof.append((level[sibling] if sibling < len(level) else level[index]).hex())
        index //= 2
    return tuple(proof)


def _parent(node: bytes, sibling: bytes, index: int) -> bytes:
    return (hashlib.sha256(node + sibling) if index % 2 == 0
            else hashlib.sha256(sibling + node)).digest()


@dataclass(frozen=True)
class ShardCommitment:
    shard_id: str
    param_start: int
    param_end: int
    output_hash: str
    proof: tuple[str, ...] = ()

    def as_dict(self) -> dict:
        return {"shard_id": self.shard_id, "param_start": self.param_start,
                "param_end": self.param_end, "output_hash": self.output_hash,
                "proof": list(self.proof)}


@dataclass(frozen=True)
class ShardManifest:
    round: int
    base_revision: str
    root: str
    commitments: tuple[ShardCommitment, ...]
    schema: str = SCHEMA

    def as_dict(self) -> dict:
        return {"schema": self.schema, "round": self.round,
                "base_revision": self.base_revision, "root": self.root,
                "shards": [c.as_dict() for c in self.commitments]}

    def content_hash(self) -> str:
        return digest_of(self.as_dict())

    def shard(self, shard_id: str) -> ShardCommitment:
        for c in self.commitments:
            if c.shard_id == shard_id:
                return c
        raise ManifestError(f"no commitment for shard {shard_id!r}")

    def validate(self) -> "ShardManifest":
        if not isinstance(self.round, int) or isinstance(self.round, bool) or self.round < 0:
            raise ManifestError("round must be a non-negative integer")
        if not isinstance(self.base_revision, str) or not self.base_revision:
            raise ManifestError("base_revision must be a non-empty string")
        if not isinstance(self.schema, str) or not self.schema:
            raise ManifestError("schema must be a non-empty string")
        _hex(self.root, "root")
        if not self.commitments:
            raise ManifestError("a manifest needs at least one shard")
        seen: set[str] = set()
        offset = 0
        for c in self.commitments:
            if not isinstance(c.shard_id, str) or not c.shard_id:
                raise ManifestError("shard_id must be a non-empty string")
            if c.shard_id in seen:
                raise ManifestError(f"duplicate shard_id {c.shard_id!r}")
            seen.add(c.shard_id)
            if c.param_start != offset or c.param_end <= c.param_start:
                raise ManifestError("shards must cover the vector contiguously from 0")
            offset = c.param_end
            _hex(c.output_hash, f"output_hash of {c.shard_id}")
            for step, sibling in enumerate(c.proof):
                _hex(sibling, f"proof[{step}] of {c.shard_id}")
        levels = _levels([bytes.fromhex(c.output_hash) for c in self.commitments])
        for index, c in enumerate(self.commitments):
            if len(c.proof) != len(levels) - 1:
                raise ManifestError(
                    f"proof for {c.shard_id} has {len(c.proof)} steps, tree needs "
                    f"{len(levels) - 1}")
            node = bytes.fromhex(c.output_hash)
            position = index
            for step in range(len(levels) - 1):
                node = _parent(node, bytes.fromhex(c.proof[step]), position)
                position //= 2
            if node.hex() != self.root:
                raise ManifestError(f"proof for {c.shard_id} does not reach the root")
        return self


def manifest_from_hashes(round_no: int, base_revision: str,
                         shards: Iterable[tuple[str, int, int, str]]) -> ShardManifest:
    """Build a manifest from ``(shard_id, param_start, param_end, output_hash)``.

    This is the path a coordinator uses: the hashes are the ones the aggregators
    already published in their ``ShardResult``, so publishing a root costs no
    additional pass over the weights.
    """
    items = list(shards)
    if not items:
        raise ManifestError("a manifest needs at least one shard")
    leaves = []
    for shard_id, start, end, output_hash in items:
        if end <= start:
            raise ManifestError(f"shard {shard_id!r} has an empty range")
        leaves.append(bytes.fromhex(_hex(output_hash, f"output_hash of {shard_id}")))
    levels = _levels(leaves)
    commitments = tuple(
        ShardCommitment(shard_id=item[0], param_start=item[1], param_end=item[2],
                        output_hash=item[3].lower(), proof=_proof(levels, i))
        for i, item in enumerate(items))
    return ShardManifest(round=round_no, base_revision=base_revision,
                         root=levels[-1][0].hex(),
                         commitments=commitments).validate()


def build_manifest(round_no: int, base_revision: str,
                   shards: Iterable[tuple[str, int, int, Sequence[int]]]) -> ShardManifest:
    """Hash ``(shard_id, param_start, param_end, bits)`` items and build a manifest."""
    entries = []
    for shard_id, start, end, bits in shards:
        if len(bits) != end - start:
            raise ManifestError(f"shard {shard_id!r} has {len(bits)} values, "
                                f"expected {end - start}")
        entries.append((shard_id, start, end, hash_bits(bits)))
    return manifest_from_hashes(round_no, base_revision, entries)


def verify_shard(manifest: ShardManifest, shard_id: str,
                 bits: Sequence[int]) -> bool:
    """Check one shard's bytes against the round root, without the other shards."""
    c = manifest.shard(shard_id)
    if len(bits) != c.param_end - c.param_start:
        return False
    if hashlib.sha256(bits_to_bytes(bits)).hexdigest() != c.output_hash:
        return False
    index = manifest.commitments.index(c)
    node = bytes.fromhex(c.output_hash)
    for sibling in c.proof:
        node = _parent(node, bytes.fromhex(sibling), index)
        index //= 2
    return node.hex() == manifest.root


__all__ = ["ManifestError", "SCHEMA", "ShardCommitment", "ShardManifest",
           "build_manifest", "manifest_from_hashes", "verify_shard"]

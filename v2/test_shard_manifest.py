"""Shard manifests, inclusion proofs, and the flat-state cross-check."""
from __future__ import annotations

import dataclasses
import json
import unittest

from v2 import determinism as D
from v2.coordinator import Coordinator
from v2.shard_aggregator import DeltaProposal, ShardSpec
from v2.shard_manifest import (ManifestError, ShardManifest, build_manifest,
                               verify_shard)

SIZE = 4


def shard_bits(index: int, n: int = SIZE) -> tuple[int, ...]:
    return tuple(D.float_to_bf16_bits(0.001 * index + 0.01 * j) for j in range(n))


def shards(count: int = 4) -> list[tuple[str, int, int, tuple[int, ...]]]:
    return [(f"s{i}", i * SIZE, (i + 1) * SIZE, shard_bits(i))
            for i in range(count)]


def manifest(count: int = 4) -> ShardManifest:
    return build_manifest(7, "rev-9", shards(count))


class BuildTest(unittest.TestCase):
    def test_the_root_matches_a_root_over_the_flat_state(self):
        flat = tuple(b for _, _, _, bits in shards() for b in bits)
        self.assertEqual(manifest().root, D.merkle_root(flat, leaf_size=SIZE * 2))

    def test_the_leaf_is_the_shard_output_hash(self):
        m = manifest()
        for c, (_, _, _, bits) in zip(m.commitments, shards()):
            self.assertEqual(c.output_hash, D.hash_bits(bits))

    def test_every_shard_verifies(self):
        m = manifest()
        for shard_id, _, _, bits in shards():
            self.assertTrue(verify_shard(m, shard_id, bits))

    def test_a_single_shard_needs_no_proof(self):
        m = manifest(1)
        self.assertEqual(m.commitments[0].proof, ())
        self.assertTrue(verify_shard(m, "s0", shard_bits(0)))

    def test_three_shards_duplicate_the_last_node(self):
        m = manifest(3)
        third = m.commitments[2]
        # An odd leaf count duplicates the last leaf, so its first sibling is
        # the leaf itself. That rule is what makes the root padding-free.
        self.assertEqual(third.proof[0], third.output_hash)
        flat = tuple(b for _, _, _, bits in shards(3) for b in bits)
        self.assertEqual(m.root, D.merkle_root(flat, leaf_size=SIZE * 2))

    def test_the_manifest_is_json_serialisable_and_stable(self):
        m = manifest()
        self.assertEqual(json.loads(json.dumps(m.as_dict())), m.as_dict())
        self.assertEqual(m.content_hash(), manifest().content_hash())
        self.assertEqual(m.content_hash(), ShardManifest(**{
            "round": m.round, "base_revision": m.base_revision, "root": m.root,
            "commitments": m.commitments}).content_hash())


class VerifyTest(unittest.TestCase):
    def test_a_changed_weight_is_rejected(self):
        m = manifest()
        bits = list(shard_bits(1))
        bits[2] ^= 1
        self.assertFalse(verify_shard(m, "s1", bits))

    def test_a_truncated_shard_is_rejected(self):
        m = manifest()
        self.assertFalse(verify_shard(m, "s1", shard_bits(1)[:-1]))

    def test_another_shards_bytes_are_rejected(self):
        self.assertFalse(verify_shard(manifest(), "s1", shard_bits(2)))

    def test_a_proof_from_another_shard_is_rejected(self):
        m = manifest()
        broken = dataclasses.replace(m, commitments=tuple(
            dataclasses.replace(c, proof=m.commitments[0].proof) if c.shard_id == "s1" else c
            for c in m.commitments))
        self.assertFalse(verify_shard(broken, "s1", shard_bits(1)))

    def test_an_unknown_shard_raises(self):
        with self.assertRaises(ManifestError):
            verify_shard(manifest(), "s9", shard_bits(1))


class RejectionTest(unittest.TestCase):
    def test_a_gap_in_coverage_is_rejected(self):
        with self.assertRaises(ManifestError):
            build_manifest(1, "rev", [("s0", 0, 4, shard_bits(0)),
                                      ("s1", 5, 9, shard_bits(1))])

    def test_a_short_slice_is_rejected(self):
        with self.assertRaises(ManifestError):
            build_manifest(1, "rev", [("s0", 0, 8, shard_bits(0))])

    def test_a_tampered_root_is_rejected(self):
        m = manifest()
        with self.assertRaises(ManifestError):
            dataclasses.replace(m, root="0" * 64).validate()

    def test_a_tampered_leaf_is_rejected(self):
        m = manifest()
        commitments = tuple(
            dataclasses.replace(c, output_hash="1" * 64) if c.shard_id == "s2" else c
            for c in m.commitments)
        with self.assertRaises(ManifestError):
            dataclasses.replace(m, commitments=commitments).validate()

    def test_a_manifest_needs_a_shard(self):
        with self.assertRaises(ManifestError):
            build_manifest(1, "rev", [])

    def test_a_bad_round_or_revision_is_rejected(self):
        with self.assertRaises(ManifestError):
            dataclasses.replace(manifest(), round=-1).validate()
        with self.assertRaises(ManifestError):
            dataclasses.replace(manifest(), base_revision="").validate()


class CoordinatorManifestTest(unittest.TestCase):
    def _coordinator(self):
        bits = tuple(D.float_to_bf16_bits(0.5) for _ in range(2 * SIZE))
        return Coordinator([ShardSpec("s0", 0, SIZE), ShardSpec("s1", SIZE, 2 * SIZE)],
                           bits, base_revision="rev-1")

    def test_the_round_manifest_commits_to_the_published_shard_results(self):
        c = self._coordinator()
        step = tuple(D.float_to_bf16_bits(0.25) for _ in range(2 * SIZE))
        c.merge([DeltaProposal("a", "peer", step, 1)], 1)
        m = c.shard_manifest()
        self.assertEqual(m.round, 1)
        self.assertEqual(m.commitments[0].output_hash,
                         c.aggregator.shards[0].last_result.output_hash)
        for shard in c.aggregator.shards:
            published = c.aggregator.base_bits[shard.spec.param_start:shard.spec.param_end]
            self.assertTrue(verify_shard(m, shard.spec.shard_id, published))

    def test_a_shard_without_a_result_for_the_round_is_hashed_directly(self):
        c = self._coordinator()
        direct = build_manifest(0, "rev-1",
                                [("s0", 0, SIZE, c.aggregator.base_bits[:SIZE]),
                                 ("s1", SIZE, 2 * SIZE, c.aggregator.base_bits[SIZE:])])
        self.assertEqual(c.shard_manifest(0).root, direct.root)


if __name__ == "__main__":
    unittest.main()

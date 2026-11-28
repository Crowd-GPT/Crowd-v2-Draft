"""What a shard inclusion proof costs, against re-hashing the whole state.

The draft has a Merkle helper but nothing publishes a root, so the only
verification available is hashing all 1.3 GB. This measures the alternative:
the aggregator hashes each shard once (it already does, for ``ShardResult``),
and a verifier that holds one shard checks ``log2(shard_count)`` digests.
"""
from __future__ import annotations

import time

import numpy as np

from v2 import determinism as D
from v2.shard_manifest import build_manifest, manifest_from_hashes, verify_shard

SHARDS = 8
SIZE = 250_000


def main() -> None:
    rng = np.random.default_rng(11)
    parts = [tuple(int(x) for x in D._bits_from_float_array(rng.normal(0.0, 1.0, SIZE)))
             for _ in range(SHARDS)]
    specs = [(f"s{i}", i * SIZE, (i + 1) * SIZE, parts[i]) for i in range(SHARDS)]
    flat = tuple(b for part in parts for b in part)

    t0 = time.perf_counter()
    root = D.merkle_root(flat, leaf_size=SIZE * 2)
    full_seconds = time.perf_counter() - t0

    t0 = time.perf_counter()
    m = build_manifest(1, "rev", specs)
    build_seconds = time.perf_counter() - t0
    assert m.root == root, "shard root must equal the root over the flat state"

    t0 = time.perf_counter()
    published = [(f"s{i}", i * SIZE, (i + 1) * SIZE, D.hash_bits(parts[i]))
                 for i in range(SHARDS)]
    hash_seconds = time.perf_counter() - t0

    t0 = time.perf_counter()
    m_from_results = manifest_from_hashes(1, "rev", published)
    reuse_seconds = time.perf_counter() - t0
    assert m_from_results.root == root

    probe = "s3"
    t0 = time.perf_counter()
    ok = verify_shard(m, probe, parts[3])
    verify_seconds = time.perf_counter() - t0
    assert ok

    tampered = list(parts[3])
    tampered[1000] ^= 1
    assert not verify_shard(m, probe, tampered)

    proof_bytes = sum(len(c.proof) for c in m.commitments) * 32
    shard_bytes = SIZE * 2
    print(f"shards={SHARDS} shard={SIZE} values, state={SHARDS * SIZE} values "
          f"({SHARDS * SIZE * 2 / 1e6:.1f} MB)")
    print(f"root over the flat state : {full_seconds * 1e3:8.1f} ms "
          f"({SHARDS * SIZE * 2 / 1e6:.1f} MB hashed)")
    print(f"build from the bits      : {build_seconds * 1e3:8.1f} ms "
          f"(same bytes, shard by shard: per-call overhead makes it slower "
          f"than one flat pass)")
    print(f"hash each shard once     : {hash_seconds * 1e3:8.1f} ms "
          f"(what the aggregator already does for ShardResult)")
    print(f"build from published hashes: {reuse_seconds * 1e3:8.1f} ms "
          f"(the coordinator path: no extra pass)")
    print(f"verify one shard         : {verify_seconds * 1e3:8.1f} ms "
          f"({shard_bytes / 1e6:.2f} MB hashed, "
          f"{shard_bytes / (SHARDS * SIZE * 2):.0%} of the state)")
    print(f"proof size               : {proof_bytes} bytes total, "
          f"{len(m.commitments[0].proof)} digests per shard")
    print(f"speedup for one shard    : {full_seconds / verify_seconds:.1f}x")
    print("a verifier that checks 1 of 8 shards has checked 1/8 of the bytes; "
          "sampling more shards trades time for coverage")
    print("MERKLE_SHARD_DONE")


if __name__ == "__main__":
    main()

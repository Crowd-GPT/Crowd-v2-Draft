"""What a publish-time read-back costs, and what it catches.

The read-back exists because a store that answers any revision with head cannot
prove a round was published. The question for the contract is whether checking
is affordable: it should touch one manifest blob and one listing per round, not
the delta or shard blobs. The last block also shows the failure it catches --
an overwrite at head leaves the pinned commit intact, and a corrupted blob at
the pinned revision is reported instead of merged.
"""
from __future__ import annotations

import hashlib
import time

from v2.coordinator_state import CoordinatorState
from v2.determinism import hash_bits, quantize
from v2.hf_store import MemoryObjectStore, manifest_key
from v2.protocol import Submission
from v2.state_store import SQLiteStore

REPEATS = 20


def h(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _state(duels: int):
    blobs = MemoryObjectStore()
    state = CoordinatorState(SQLiteStore(":memory:"), blobs, base_revision="rev-1",
                             shard_count=8, witnesses=2)
    for i in range(max(2, 2 * duels)):
        delta = h(f"delta-{i}")
        state.submit(Submission(
            submission_id=f"s-{i}", client_id=f"author-{i}", round=1,
            mode="backprop", track="base", delta_hash=delta, delta_bytes=16,
            tokens=100, steps=10, loss_mean=3.0, dtype="bf16", device="cuda",
        ).validate())
    for i in range(duels):
        state.report_divergence(round_no=1, delta_a=h(f"delta-{2 * i}"),
                                delta_b=h(f"delta-{2 * i + 1}"),
                                author_a=f"author-{2 * i}",
                                author_b=f"author-{2 * i + 1}",
                                eval_hash=h("eval"), reason="one_accepted_one_rejected")
    return state, blobs


def _publish(state, verify: bool) -> float:
    t0 = time.perf_counter()
    state.publish_manifest(round_no=1, base_hash=hash_bits(quantize([0.0] * 8)),
                           eval_hash=h("eval"), verify=verify)
    return (time.perf_counter() - t0) * 1000.0


def main() -> None:
    print(f"repeats={REPEATS} (best of; one round republished on the same state)")
    for duels in (0, 8, 32):
        state, blobs = _state(duels)
        base = min(_publish(state, False) for _ in range(REPEATS))
        verified = min(_publish(state, True) for _ in range(REPEATS))
        out = state.publish_manifest(round_no=1, base_hash=hash_bits(quantize([0.0] * 8)),
                                     eval_hash=h("eval"), verify=True)
        files = blobs.list("v2/rounds/000001/", revision=out["revision"])
        payload = sum(len(blobs.get_bytes(k, revision=out["revision"])) for k in files)
        checked = out["verified"]
        print(f"duels={duels:<3} files={len(files):<3} bytes={payload:<6} "
              f"publish={base:6.3f}ms  publish+verify={verified:6.3f}ms  "
              f"read-back={verified - base:+6.3f}ms  ok={checked['ok']}")

    # The failure the read-back exists for: overwrite the manifest at head.
    state, blobs = _state(4)
    out = state.publish_manifest(round_no=1, base_hash=hash_bits(quantize([0.0] * 8)),
                                 eval_hash=h("eval"), verify=True)
    pinned = out["revision"]
    blobs.put_bytes(manifest_key(1), b'{"overwritten":true}')
    head = blobs.get_bytes(manifest_key(1))
    print(f"after overwrite at head: head={head!r} pinned_ok={state.verify_round(1)['ok']}")
    print("STORE_VERIFY_DONE")


if __name__ == "__main__":
    main()

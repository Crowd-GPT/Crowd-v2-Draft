"""What universal pools buy, in peers placed and seconds not spent waiting.

The waiting room is synthetic on purpose: the question is not how fast a
particular laptop is, it is whether letting a CPU peer join two GPUs is better
than telling all three to keep waiting. Varying the mix makes that answer
visible, including the cases where the answer is no.
"""
from __future__ import annotations

import random

from v2.universal import (Capability, compatibility, form_pools, plan_shards)

ELEMENTS = 657_800_000     # the measured 657.8 M-parameter round
MIN_POOL = 2

# Elements per second, taken from the shapes this project actually measures:
# a consumer GPU, an integrated GPU on ROCm, and a CPU volunteer.
BACKENDS = {
    "cuda": (5_000_000, 12 * 1024 ** 3),
    "rocm": (4_000_000, 8 * 1024 ** 3),
    "cpu": (200_000, 16 * 1024 ** 3),
}


def waiting_room(mix: dict) -> list:
    peers = []
    for device, count in mix.items():
        rate, memory = BACKENDS[device]
        for index in range(count):
            peers.append(Capability(
                peer_id=f"{device}-{index + 1}", device=device,
                # The wire dtype is a format, not a hardware limit: a CPU peer
                # decodes bf16 fine, it just takes longer per element. Only the
                # speed column below belongs to the backend.
                dtypes=("bf16", "fp16", "fp32"),
                throughput=rate, memory_bytes=memory,
            ))
    return peers


def round_seconds(pool, elements: int) -> float:
    """The pool is as fast as its slowest member, and members split the work."""
    slowest = min(member for member in pool.members)
    return elements / slowest


def report(name: str, mix: dict) -> None:
    peers = waiting_room(mix)
    plan = form_pools(peers, min_pool=MIN_POOL, elements_per_round=ELEMENTS)
    placed = sum(len(pool.members) for pool in plan.pools)
    universal = [pool for pool in plan.pools if pool.kind == "universal"]
    slowest = max((pool.round_seconds for pool in plan.pools), default=0.0)
    print(f"{name:<26} placed {placed}/{len(peers)}  pools {len(plan.pools)} "
          f"(universal {len(universal)})  slowest round {slowest / 3600:5.2f} h  "
          f"waiting {len(plan.waiting)}")
    if plan.reason:
        print(f"{'':<26} reason: {plan.reason}")
    for pool in universal:
        print(f"{'':<26} universal over {sorted(pool.members)} "
              f"sharing {pool.contract.dtype} on the wire")


def shard_shape() -> None:
    peers = waiting_room({"cuda": 1, "rocm": 1, "cpu": 1})
    plan = plan_shards(peers, ELEMENTS, total_shards=16)
    print("shard plan, 16 shards over three backends:")
    for row in plan["assignments"]:
        share = row["params"] / ELEMENTS
        print(f"  {row['peerId']:<8} {row['shards']:2d} shard(s) "
              f"{row['start']:>11,}..{row['end']:<11,} {share:6.1%} of the model")


def price_of_speed() -> None:
    """Two identical GPUs next to one CPU: what does including the CPU cost?"""
    gpu_rate, _ = BACKENDS["cuda"]
    cpu_rate, _ = BACKENDS["cpu"]
    same = ELEMENTS / gpu_rate / 3600
    mixed = ELEMENTS / cpu_rate / 3600
    print(f"two GPUs: round {same:.2f} h, both as fast as each other")
    print(f"two GPUs plus a CPU: round {mixed:.2f} h "
          f"({cpu_rate / gpu_rate:.0%} of a GPU's throughput, and the pool waits for it)")


def waiting_room_fill() -> None:
    """Arrival order: do late peers get placed or left standing?"""
    rng = random.Random(11)
    placed = 0
    total = 0
    for trial in range(200):
        peers = []
        for index in range(rng.randint(1, 5)):
            device = rng.choice(("cuda", "cuda", "rocm", "cpu"))
            rate, memory = BACKENDS[device]
            peers.append(Capability(
                peer_id=f"p{trial}-{index}", device=device,
                dtypes=("bf16",) if device != "cpu" else ("fp32",),
                throughput=rate, memory_bytes=memory))
        plan = form_pools(peers, min_pool=MIN_POOL, elements_per_round=ELEMENTS)
        placed += sum(len(pool.members) for pool in plan.pools)
        total += len(peers)
    print(f"random arrivals, 200 trials: placed {placed}/{total} "
          f"({placed / total:.0%}) instead of waiting")


def main() -> None:
    print(f"elements per round {ELEMENTS:,}, min pool {MIN_POOL}")
    report("all cuda", {"cuda": 3})
    report("two cuda, one rocm", {"cuda": 2, "rocm": 1})
    report("one cuda, one cpu", {"cuda": 1, "cpu": 1})
    report("one of each backend", {"cuda": 1, "rocm": 1, "cpu": 1})
    report("two cuda, one cpu", {"cuda": 2, "cpu": 1})
    report("a lone cpu peer", {"cpu": 1})
    shard_shape()
    price_of_speed()
    waiting_room_fill()
    print("UNIVERSAL_DONE")


if __name__ == "__main__":
    main()

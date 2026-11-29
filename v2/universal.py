"""Universal pools: let two volunteers on different hardware train together.

A pool is normally the same backend throughout — all CUDA, all ROCm, all CPU —
because that is simplest to reason about. But a volunteer with an unusual card,
or a CPU-only machine on a quiet night, can end up with nobody to pool with and
contribute nothing. Wasted volunteer time is the resource this network is
shortest of, so the question is what it would take to let *any* two peers work
together when no homogeneous pool exists.

What it takes is smaller than it sounds, and the reason is the merge contract.
Each round every peer sends a bf16 delta, and the aggregator does integer
arithmetic over those bit patterns: no floating-point reduction order, no
vendor-specific kernels. So two peers on different hardware can merge into the
same state **bit-for-bit** as long as they agree on three things:

* the same base revision (the same weights),
* the same wire codec and dtype (what the bytes mean),
* the same shard boundaries (who owns which slice).

None of those is a hardware property. What hardware does change is how *fast* a
peer is and how good its inner training is per token. A universal pool is
therefore not a numerical compromise; it is a scheduling decision with an
honest price: the round runs at the speed of the slowest member, and a peer's
contribution is worth what its hardware can produce.

This module decides the three things above from a capability descriptor and
then forms pools with one rule: **prefer homogeneous, fall back to universal
only when waiting would waste more time than the slowdown costs.** The
comparison is explicit (`form_pools(..., wait_estimate_s=...)`) so an operator
can see the trade rather than trusting a default.

Nothing here trains anything. It is the policy layer that decides who can work
with whom, in what configuration, and at what expected round time.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Iterable, Mapping, Optional, Sequence

__all__ = [
    "Capability",
    "Contract",
    "Incompatible",
    "Pool",
    "PoolPlan",
    "compatibility",
    "common_contract",
    "form_pools",
    "plan_shards",
    "WIRE_DTYPES",
]

# What a delta may be shipped as, best first. bf16 is the v2 wire format and the
# one every backend in this network can produce; the rest exist so a peer whose
# stack lacks bf16 can still take part rather than sit out.
WIRE_DTYPES = ("bf16", "fp16", "int8", "fp32")


class Incompatible(ValueError):
    """No contract can be agreed for this set of peers."""


def _positive(value, what: str) -> float:
    number = float(value)
    if number <= 0:
        raise Incompatible(f"{what} must be positive")
    return number


@dataclass(frozen=True)
class Capability:
    """What one peer can do, and how fast.

    ``throughput`` is elements per second of inner training and ``memory_bytes``
    is what it can hold; both are used for planning, never for compatibility
    (a slow peer is still a legal peer). ``codecs`` is the set of wire codecs
    the peer can decode, so two peers must intersect there as well.
    """

    peer_id: str
    device: str
    dtypes: tuple
    throughput: float
    memory_bytes: int
    codecs: tuple = ("crowd-v2-bf16",)
    label: str = ""

    def __post_init__(self) -> None:
        if not self.peer_id:
            raise Incompatible("peer_id must be non-empty")
        if not self.device:
            raise Incompatible("device must be non-empty")
        object.__setattr__(self, "dtypes", tuple(self.dtypes))
        object.__setattr__(self, "codecs", tuple(self.codecs))
        if not self.dtypes:
            raise Incompatible(f"{self.peer_id} supports no wire dtype")
        unknown = [d for d in self.dtypes if d not in WIRE_DTYPES]
        if unknown:
            raise Incompatible(f"{self.peer_id} has an unknown wire dtype {unknown[0]!r}")
        if not self.codecs:
            raise Incompatible(f"{self.peer_id} supports no codec")
        _positive(self.throughput, f"{self.peer_id} throughput")
        if int(self.memory_bytes) <= 0:
            raise Incompatible(f"{self.peer_id} memory must be positive")

    def as_dict(self) -> dict:
        return {
            "peerId": self.peer_id, "device": self.device,
            "dtypes": list(self.dtypes), "codecs": list(self.codecs),
            "throughput": self.throughput, "memoryBytes": int(self.memory_bytes),
            "label": self.label,
        }

    @classmethod
    def from_dict(cls, payload: Mapping) -> "Capability":
        return cls(
            peer_id=payload["peerId"], device=payload["device"],
            dtypes=tuple(payload["dtypes"]), throughput=payload["throughput"],
            memory_bytes=payload["memoryBytes"],
            codecs=tuple(payload.get("codecs") or ("crowd-v2-bf16",)),
            label=payload.get("label", ""),
        )

    @property
    def digest(self) -> str:
        blob = json.dumps(self.as_dict(), sort_keys=True,
                          separators=(",", ":")).encode()
        return hashlib.sha256(blob).hexdigest()

    def seconds_for(self, elements: int) -> float:
        """Wall time this peer needs for ``elements`` of inner training."""
        return float(elements) / float(self.throughput)


@dataclass(frozen=True)
class Contract:
    """What a pool agreed on. Every member can satisfy every field."""

    codec: str
    dtype: str
    members: tuple = ()

    def as_dict(self) -> dict:
        return {"codec": self.codec, "dtype": self.dtype,
                "members": list(self.members)}

    def key(self) -> tuple:
        return (self.codec, self.dtype)


def _best_dtype(peers: Sequence[Capability]) -> Optional[str]:
    """The highest-preference dtype every member supports."""
    for dtype in WIRE_DTYPES:
        if all(dtype in peer.dtypes for peer in peers):
            return dtype
    return None


def common_contract(peers: Sequence[Capability]) -> Contract:
    """The strictest thing all peers can honour, or raise.

    Codec intersection comes first: two codecs that disagree about what a byte
    means cannot be reconciled by picking a dtype.
    """
    if not peers:
        raise Incompatible("a pool needs at least one peer")
    shared: Optional[set] = None
    for peer in peers:
        values = set(peer.codecs)
        shared = values if shared is None else shared & values
    if not shared:
        raise Incompatible("no codec is supported by every peer")
    # Deterministic and documented order: the first codec that survives, reading
    # each peer's list in order, so the answer does not depend on set iteration.
    codec = next(c for c in peers[0].codecs if c in shared)
    dtype = _best_dtype(peers)
    if dtype is None:
        raise Incompatible("no wire dtype is supported by every peer")
    return Contract(codec=codec, dtype=dtype,
                    members=tuple(sorted(p.peer_id for p in peers)))


def compatibility(peers: Sequence[Capability]) -> dict:
    """Explain whether a set of peers can pool, and what it would cost.

    Returns a report rather than raising, because pool formation needs to know
    *why* a set failed in order to place its members somewhere else.
    """
    if not peers:
        raise Incompatible("a pool needs at least one peer")
    try:
        contract = common_contract(peers)
    except Incompatible as exc:
        return {"compatible": False, "reason": str(exc), "contract": None,
                "peers": [p.peer_id for p in peers]}
    speeds = [float(p.throughput) for p in peers]
    slowest = min(speeds)
    fastest = max(speeds)
    devices = {p.device for p in peers}
    return {
        "compatible": True,
        "reason": "",
        "contract": contract.as_dict(),
        "peers": list(contract.members),
        "homogeneous": len(devices) == 1,
        "devices": sorted(devices),
        # The round cannot finish before the slowest member, so this is the
        # price of heterogeneity in one number.
        "slowdown": round(fastest / slowest, 6),
        "slowest": min(peers, key=lambda p: (p.throughput, p.peer_id)).peer_id,
        "fastest": max(peers, key=lambda p: (p.throughput, p.peer_id)).peer_id,
    }


def _largest_remainder(weights: Sequence[float], total: int) -> list:
    """Split ``total`` integer shards proportionally to ``weights``.

    Deterministic: ties break on the earlier index, so the same peers always get
    the same plan on every host.
    """
    if total < len(weights):
        raise Incompatible("fewer shards than peers")
    if any(w <= 0 for w in weights):
        raise Incompatible("weights must be positive")
    scale = sum(weights)
    exact = [total * w / scale for w in weights]
    counts = [max(1, int(value)) for value in exact]
    # max(1, ...) can overshoot; take from the largest remainder first.
    while sum(counts) > total:
        index = max(range(len(counts)),
                    key=lambda i: (counts[i] - exact[i], -i))
        counts[index] -= 1
    while sum(counts) < total:
        index = max(range(len(counts)),
                    key=lambda i: (exact[i] - counts[i], -i))
        counts[index] += 1
    if any(count < 1 for count in counts):
        raise Incompatible("a peer was allocated no shard")
    return counts


def plan_shards(peers: Sequence[Capability], total_params: int, *,
                total_shards: Optional[int] = None,
                min_shard_params: int = 1) -> dict:
    """Give each peer a contiguous slice, sized by throughput and memory.

    Faster peers get more shards, but a peer is also capped by what it can hold:
    a huge allocation on a laptop would fit the plan and not the machine. The
    plan is deterministic for the same input, which matters because two hosts
    must compute identical boundaries without talking to each other.
    """
    if not peers:
        raise Incompatible("a plan needs at least one peer")
    total_params = int(total_params)
    if total_params <= 0:
        raise Incompatible("total_params must be positive")
    ordered = sorted(peers, key=lambda p: p.peer_id)
    shards = total_shards or max(len(ordered), 8)
    if shards < len(ordered):
        raise Incompatible("fewer shards than peers")
    # What each peer can hold, in parameters. The wire dtype is two bytes or
    # less for every dtype in WIRE_DTYPES, so this is a conservative estimate.
    cap_elements = [max(1, int(p.memory_bytes) // 4) for p in ordered]
    weights = [float(p.throughput) for p in ordered]
    counts = _largest_remainder(weights, shards)
    # A peer that cannot hold even one equal shard is refused rather than given
    # work it will fail to load.
    equal = total_params / shards
    for peer, cap in zip(ordered, cap_elements):
        if cap < equal * 0.5:
            raise Incompatible(
                f"{peer.peer_id} cannot hold half an equal shard")
    # Redistribute shards so no peer's slice exceeds its memory.
    guard = 0
    while guard < 4 * shards:
        guard += 1
        over = [i for i, (c, cap) in enumerate(zip(counts, cap_elements))
                if c * equal > cap]
        under = [i for i, (c, cap) in enumerate(zip(counts, cap_elements))
                 if (c + 1) * equal <= cap]
        if not over or not under:
            break
        counts[over[0]] -= 1
        counts[max(under, key=lambda i: (weights[i], -i))] += 1
    # If the loop ran out of room, say so instead of handing a peer more than
    # its memory can hold.
    for peer, count, cap in zip(ordered, counts, cap_elements):
        if count * equal > cap:
            raise Incompatible(
                f"{peer.peer_id} cannot hold {count} shard(s) in memory")
    boundaries = []
    start = 0
    for peer, count in zip(ordered, counts):
        size = int(total_params * count / shards) if count else 0
        end = start + size
        boundaries.append((peer.peer_id, start, end))
        start = end
    boundaries[-1] = (boundaries[-1][0], boundaries[-1][1], total_params)
    if any(end <= begin for _, begin, end in boundaries):
        raise Incompatible("shard plan produced an empty slice")
    return {
        "totalParams": total_params,
        "totalShards": shards,
        "equalShard": round(equal, 3),
        "assignments": [
            {"peerId": pid, "shards": count, "start": begin, "end": end,
             "params": end - begin}
            for (pid, begin, end), count in zip(boundaries, counts)
        ],
    }


@dataclass(frozen=True)
class Pool:
    """A group that will work together, with the cost of doing so."""

    kind: str
    contract: Contract
    members: tuple
    round_seconds: float

    def as_dict(self) -> dict:
        return {"kind": self.kind, "contract": self.contract.as_dict(),
                "members": list(self.members),
                "roundSeconds": round(self.round_seconds, 6)}


@dataclass(frozen=True)
class PoolPlan:
    pools: tuple = ()
    waiting: tuple = field(default=())
    reason: str = ""

    def as_dict(self) -> dict:
        return {"pools": [p.as_dict() for p in self.pools],
                "waiting": list(self.waiting), "reason": self.reason}


def _group_key(peer: Capability) -> tuple:
    return (peer.device, peer.dtypes[0], tuple(peer.codecs))


def form_pools(peers: Iterable[Capability], *, min_pool: int = 2,
               elements_per_round: int = 657_800_000,
               wait_estimate_s: Optional[float] = None) -> PoolPlan:
    """Prefer homogeneous pools; go universal only when waiting costs more.

    ``wait_estimate_s`` is how long a peer would have to wait for a homogeneous
    pool to appear. When it is unknown (``None``) the universal pool is formed
    anyway, because an idle volunteer is a certain loss and the slowdown is only
    a probable one. When it is known, the universal pool is formed only if its
    round time is shorter than the wait it replaces.
    """
    peers = sorted(peers, key=lambda p: p.peer_id)
    if not peers:
        raise Incompatible("no peers to place")
    if int(min_pool) < 1:
        raise Incompatible("min_pool must be at least 1")
    groups: dict = {}
    for peer in peers:
        groups.setdefault(_group_key(peer), []).append(peer)

    pools: list = []
    leftovers: list = []
    for key in sorted(groups):
        members = groups[key]
        if len(members) >= min_pool:
            contract = common_contract(members)
            slowest = min(p.throughput for p in members)
            pools.append(Pool(
                kind="homogeneous", contract=contract,
                members=tuple(p.peer_id for p in members),
                round_seconds=elements_per_round / slowest))
        else:
            leftovers.extend(members)

    waiting: list = []
    if leftovers:
        if len(leftovers) >= min_pool:
            try:
                contract = common_contract(leftovers)
            except Incompatible as exc:
                waiting = [p.peer_id for p in leftovers]
                return PoolPlan(tuple(pools), tuple(waiting), str(exc))
            slowest = min(p.throughput for p in leftovers)
            universal = Pool(
                kind="universal", contract=contract,
                members=tuple(p.peer_id for p in leftovers),
                round_seconds=elements_per_round / slowest)
            if wait_estimate_s is not None:
                # Only worth it if the mixed round finishes before the
                # homogeneous pool would have formed.
                if universal.round_seconds > float(wait_estimate_s):
                    waiting = [p.peer_id for p in leftovers]
                    return PoolPlan(
                        tuple(pools), tuple(waiting),
                        "waiting is shorter than the universal round")
            pools.append(universal)
        else:
            waiting = [p.peer_id for p in leftovers]

    reason = ""
    if waiting:
        reason = "too few peers for any pool"
    return PoolPlan(tuple(pools), tuple(waiting), reason)

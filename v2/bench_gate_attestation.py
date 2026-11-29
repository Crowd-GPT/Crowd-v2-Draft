"""What per-delta gate attestation costs a round.

Three numbers decide whether attesting every delta is affordable:

- the time to build the root and check it again;
- the extra bytes in the signed shard record;
- the merge time it is compared against, so the ratio is visible rather than
  claimed.

The byte figure matters most: a shard state of 50,000 bf16 weights is 100 KB,
while a verdict is a few hundred bytes, so the attestation overtakes the state
it certifies somewhere around a thousand deltas in a round.
"""
from __future__ import annotations

import hashlib
import json
import time

import numpy as np

from v2 import determinism as D
from v2.gate import GateVerdict
from v2.gate_attestation import (
    attestation_root,
    build_attestation,
    verify_attestation,
)
from v2.protocol import canonical_json
from v2.shard_aggregator import DeltaProposal, ShardAggregator, ShardSpec

SHARD = 50_000
COUNTS = (100, 1_000)


def h(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _verdicts(count: int) -> dict[str, GateVerdict]:
    out = {}
    for i in range(count):
        name = h(f"delta-{i}")
        out[name] = GateVerdict(
            delta_hash=name, accepted=i % 5 != 0, reason="accepted",
            gain=0.001, margin=0.002, bf16_band=1e-5,
            eval_hash=h(f"eval-{i // 50}"), windows=8, measured=True,
        )
    return out


def _proposals(count: int) -> list[DeltaProposal]:
    rng = np.random.default_rng(11)
    bits = D._bits_from_float_array(rng.normal(0.0, 0.001, (count, SHARD)))
    return [DeltaProposal(delta_hash=h(f"delta-{i}"), author_id=f"p{i % 7}",
                          bits=tuple(int(x) for x in bits[i]), weight=1 + i % 3)
            for i in range(count)]


def _shard() -> ShardAggregator:
    rng = np.random.default_rng(7)
    base = tuple(int(x) for x in D._bits_from_float_array(
        rng.normal(0.0, 0.01, SHARD)))
    return ShardAggregator(ShardSpec("s0", 0, SHARD), base, base_revision="rev-1",
                           total_size=SHARD, aggregator_id="agg1")


def _best(fn, repeats: int = 3) -> float:
    """Milliseconds, best of ``repeats``. First call warms imports."""
    fn()
    best = float("inf")
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    return best * 1000


def main() -> None:
    print(f"shard={SHARD} values ({SHARD * 2 // 1000} KB of bf16 state)")
    print(f"{'deltas':>7} {'build ms':>9} {'verify ms':>10} {'record KB':>10} "
          f"{'bytes/delta':>12} {'merge ms':>9} {'attest ms':>10} {'share':>7}")
    for count in COUNTS:
        verdicts = _verdicts(count)
        proposals = _proposals(count)
        records = build_attestation(verdicts)
        wire = {"round": 1, "gate_state": "measured",
                "verdict_root": attestation_root(
                    round_no=1, gate_state="measured", verdicts=records),
                "verdicts": records}
        payload = canonical_json(wire).encode()

        build_ms = _best(lambda: attestation_root(
            round_no=1, gate_state="measured", verdicts=build_attestation(verdicts)))
        verify_ms = _best(lambda: verify_attestation(wire))

        plain, attested = _shard(), _shard()
        plain_ms = _best(lambda: plain.apply_round(proposals, 1), repeats=1)
        attested_ms = _best(
            lambda: attested.apply_round(proposals, 1, verdicts=records), repeats=1)
        # Attestation must not perturb the arithmetic it certifies.
        assert attested.state_hash() == plain.state_hash(), \
            "attestation changed the state"

        overhead = build_ms + verify_ms
        print(f"{count:>7} {build_ms:>9.2f} {verify_ms:>10.2f} "
              f"{len(payload) / 1024:>10.1f} {len(payload) / count:>12.0f} "
              f"{plain_ms:>9.1f} {overhead:>10.2f} "
              f"{100 * overhead / plain_ms:>6.2f}%")
        attestation_merge_ms = attested_ms - plain_ms
        print(f"{'':>7} merge with attestation {attested_ms:.1f} ms "
              f"(+{attestation_merge_ms:.1f} ms inside apply_round)")

    one = build_attestation(_verdicts(1))
    print(f"a verdict is {len(json.dumps(next(iter(one.values()))))} bytes of JSON")
    print("GATE_ATTESTATION_DONE")


if __name__ == "__main__":
    main()

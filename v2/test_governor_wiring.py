"""The governor is wired into the loops that actually run, and changes nothing.

Two loops exist in v2 and both pace per unit of work: the shard worker gates
one delta at a time and then merges, and the sharded aggregator folds one shard
at a time. The point of these tests is not that sleeping happens — it is that
sleeping happens *and the published state is byte-identical*, so a volunteer's
machine can be shared without two nodes disagreeing about the weights.
"""
from __future__ import annotations

import hashlib
import time
import unittest

from v2.aggregator_worker import ShardWorker
from v2.determinism import hash_bits
from v2.gate import GateVerdict
from v2.governor import Governor, Probe, Sample
from v2.hf_store import MemoryObjectStore
from v2.shard_aggregator import DeltaProposal, ShardedAggregator, ShardSpec


class RecordingClock:
    """A clock where every observation costs a millisecond of "work".

    A real merge of eight values finishes in tens of microseconds, which is
    correctly below the sleep granularity, so a wall-clock test would prove
    nothing about pacing. Ticking 1 ms per read makes one unit of work
    measurable and the expected sleep count exact.
    """

    def __init__(self, tick: float = 0.001) -> None:
        self.now = 0.0
        self.tick = tick
        self.sleeps: list = []

    def __call__(self) -> float:
        self.now += self.tick
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds

    @property
    def slept(self) -> float:
        return sum(self.sleeps)


class AlwaysBusy(Probe):
    """A host where somebody else is always computing, so duty is at the floor."""

    name = "busy"
    busy_trust_idle_s = 0.0

    def sample(self, *, now: float, attributed: bool = False) -> Sample:
        return Sample(at=now, probe=self.name, gpu_busy_pct=99.0,
                      cpu_load_per_core=0.1, attributed=True)


def dh(name: str) -> str:
    """A delta hash has to be the real thing; the protocol checks 64 hex chars."""
    return hashlib.sha256(name.encode()).hexdigest()


def base_bits(count: int, value: float = 1.0) -> tuple:
    from v2 import determinism as D
    return tuple(D.float_to_bf16_bits(value) for _ in range(count))


def proposal(name: str, value: float, count: int) -> DeltaProposal:
    from v2 import determinism as D
    return DeltaProposal(delta_hash=dh(name), author_id="peer",
                         bits=tuple(D.float_to_bf16_bits(value) for _ in range(count)),
                         weight=1)


def verdict(name: str, accepted: bool) -> GateVerdict:
    return GateVerdict(delta_hash=dh(name), accepted=accepted,
                       reason="ok" if accepted else "no gain",
                       gain=0.01 if accepted else -0.01, margin=0.001,
                       bf16_band=0.0, eval_hash="e" * 64, windows=8)


class ShardedPacingTest(unittest.TestCase):
    def aggregator(self) -> ShardedAggregator:
        specs = [ShardSpec(f"s{i}", i * 8, (i + 1) * 8) for i in range(3)]
        return ShardedAggregator(specs, base_bits(24), beta=0.9,
                                 base_revision="rev0")

    def deltas(self) -> list:
        return [proposal("a", 0.5, 24), proposal("b", 0.25, 24)]

    def test_the_state_is_identical_with_and_without_pacing(self):
        plain = self.aggregator()
        plain_report = plain.apply_round(self.deltas(), 1)
        clock = RecordingClock()
        governed = self.aggregator()
        gov = Governor(AlwaysBusy(), clock=clock, sleep=clock.sleep,
                       sample_interval_s=1e-9, listen_interval_s=0,
                       deep_listen_interval_s=0, max_sleep_s=0.01)
        paced_report = governed.apply_round(self.deltas(), 1, governor=gov)
        self.assertEqual(plain.state_hash(), governed.state_hash())
        self.assertEqual(plain_report.base_hash, paced_report.base_hash)
        self.assertEqual(plain_report.merged, paced_report.merged)

    def test_every_shard_is_one_paced_unit_and_all_of_them_run(self):
        clock = RecordingClock()
        agg = self.aggregator()
        gov = Governor(AlwaysBusy(), clock=clock, sleep=clock.sleep,
                       sample_interval_s=1e-9, listen_interval_s=0,
                       deep_listen_interval_s=0, max_sleep_s=0.01)
        report = agg.apply_round(self.deltas(), 1, governor=gov)
        self.assertEqual(len(report.results), len(agg.shards))
        self.assertEqual(gov.tier, 2)
        self.assertEqual(gov.duty, gov.duty_min)
        # One work unit per shard, each paced, each sleep bounded.
        self.assertEqual(gov.units, len(agg.shards))
        self.assertEqual(len(clock.sleeps), len(agg.shards))
        self.assertTrue(all(s <= 0.01 for s in clock.sleeps))

    def test_an_off_governor_is_invisible(self):
        plain = self.aggregator()
        plain.apply_round(self.deltas(), 1)
        clock = RecordingClock()
        agg = self.aggregator()
        gov = Governor(AlwaysBusy(), mode="off", clock=clock,
                       sleep=clock.sleep)
        agg.apply_round(self.deltas(), 1, governor=gov)
        self.assertEqual(plain.state_hash(), agg.state_hash())
        self.assertEqual(clock.sleeps, [])
        self.assertEqual(gov.samples, 0)


class WorkerPacingTest(unittest.TestCase):
    def worker(self) -> ShardWorker:
        return ShardWorker(ShardSpec("s0", 0, 8), base_bits(8), beta=0.9,
                           base_revision="rev0",
                           object_store=MemoryObjectStore(),
                           aggregator_id="agg-1", total_size=8)

    def test_the_round_is_identical_and_the_record_unmoved(self):
        gate = {dh("a"): verdict("a", True), dh("b"): verdict("b", False)}
        plain = self.worker()
        plain_out = plain.run_round([proposal("a", 0.5, 8),
                                     proposal("b", 0.25, 8)], 1, gate=gate)
        clock = RecordingClock()
        governed = self.worker()
        gov = Governor(AlwaysBusy(), clock=clock, sleep=clock.sleep,
                       sample_interval_s=1e-9, listen_interval_s=0,
                       deep_listen_interval_s=0, max_sleep_s=0.01)
        paced = governed.run_round([proposal("a", 0.5, 8),
                                    proposal("b", 0.25, 8)], 1, gate=gate,
                                   governor=gov)
        self.assertEqual(plain_out["state_hash"], paced["state_hash"])
        self.assertEqual(plain_out["merged"], paced["merged"])
        self.assertEqual(plain_out["rejected"], paced["rejected"])
        self.assertEqual(plain_out["result"]["verdicts"],
                         paced["result"]["verdicts"])

    def test_the_gate_loop_is_paced_per_delta_plus_the_merge(self):
        gate = {dh("a"): verdict("a", True), dh("b"): verdict("b", True)}
        clock = RecordingClock()
        worker = self.worker()
        gov = Governor(AlwaysBusy(), clock=clock, sleep=clock.sleep,
                       sample_interval_s=1e-9, listen_interval_s=0,
                       deep_listen_interval_s=0, max_sleep_s=0.01)
        worker.run_round([proposal("a", 0.5, 8), proposal("b", 0.25, 8)], 1,
                         gate=gate, governor=gov)
        # Two gated deltas and one merge, each its own unit.
        self.assertEqual(gov.units, 3)
        self.assertEqual(len(clock.sleeps), 3)

    def test_a_node_that_never_paced_and_one_that_did_agree_on_the_hash(self):
        gate = {dh("a"): verdict("a", True)}
        fast = self.worker()
        fast.run_round([proposal("a", 0.5, 8)], 1, gate=gate)
        clock = RecordingClock()
        slow = self.worker()
        gov = Governor(AlwaysBusy(), clock=clock, sleep=clock.sleep,
                       sample_interval_s=1e-9, listen_interval_s=0,
                       deep_listen_interval_s=0, max_sleep_s=0.01, duty_min=0.05)
        slow.run_round([proposal("a", 0.5, 8)], 1, gate=gate, governor=gov)
        self.assertEqual(fast.state_hash(), slow.state_hash())
        self.assertGreater(gov.slept_s, 0.0)


if __name__ == "__main__":
    unittest.main()

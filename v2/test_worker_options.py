"""The round-level entry points can select the conventions the contract grew.

#5 made the outer-step convention explicit and #6 added the fp32 master, but
both lived on the aggregator while `ShardWorker` and `Coordinator` — the objects
a deployment actually constructs — forwarded neither. A convention nobody can
reach is documentation, not a contract, so these tests pin the wiring and, as
importantly, pin that the defaults did not move.
"""
from __future__ import annotations

import hashlib
import unittest

from v2 import determinism as D
from v2.aggregator_worker import ShardWorker
from v2.coordinator import Coordinator
from v2.gate import GateVerdict
from v2.hf_store import MemoryObjectStore
from v2.shard_aggregator import DeltaProposal, ShardAggregator, ShardError, ShardSpec

SMALL = 2 ** -8          # a quarter of the bf16 spacing at 1.0


def digest(name: str) -> str:
    return hashlib.sha256(name.encode()).hexdigest()


def bits(value: float, count: int = 4) -> tuple:
    return tuple(D.float_to_bf16_bits(value) for _ in range(count))


def values(row) -> list:
    return list(D.dequantize(tuple(row)))


def proposal(name: str, value: float, count: int = 4) -> DeltaProposal:
    return DeltaProposal(delta_hash=digest(name), author_id="peer",
                         bits=bits(value, count), weight=1)


def accepted(*names: str) -> dict:
    return {digest(name): GateVerdict(delta_hash=digest(name), accepted=True,
                                      reason="ok", gain=0.01, margin=0.001,
                                      bf16_band=0.0, eval_hash="e" * 64,
                                      windows=8)
            for name in names}


def worker(**kwargs) -> ShardWorker:
    return ShardWorker(ShardSpec("s0", 0, 4), bits(1.0), beta=0.5,
                       base_revision="rev0",
                       object_store=MemoryObjectStore(), aggregator_id="agg",
                       total_size=4, **kwargs)


class WorkerOptionTest(unittest.TestCase):
    def test_both_momentum_conventions_are_reachable(self):
        ema, nest = worker(momentum="ema"), worker(momentum="nesterov")
        for round_no, value in ((1, 0.5), (2, 0.25), (3, 0.5)):
            name = f"r{round_no}"
            for w in (ema, nest):
                w.run_round([proposal(name, value)], round_no,
                            gate=accepted(name))
        self.assertNotEqual(ema.state_hash(), nest.state_hash())

    def test_the_default_is_still_ema(self):
        self.assertEqual(worker().aggregator.momentum, "ema")

    def test_the_master_keeps_what_the_default_drops(self):
        # Quarter-ulp steps: the published bf16 state cannot move, the fp32
        # master can. This is #6 reached through the worker that runs rounds.
        slow = worker()
        for round_no in range(8):
            name = f"t{round_no}"
            slow.run_round([proposal(name, SMALL)], round_no,
                           gate=accepted(name))
        self.assertEqual(values(slow.base_bits), [1.0] * 4)

        keeper = worker(master_dtype="float32")
        for round_no in range(8):
            name = f"m{round_no}"
            keeper.run_round([proposal(name, SMALL)], round_no,
                             gate=accepted(name))
        self.assertAlmostEqual(values(keeper.base_bits)[0], 1.0 + 8 * SMALL,
                               places=6)

    def test_an_unknown_convention_is_refused_at_construction(self):
        with self.assertRaises(ShardError):
            worker(momentum="heavy-ball")
        with self.assertRaises(ShardError):
            worker(master_dtype="float16")

    def test_a_default_worker_matches_a_directly_built_aggregator(self):
        direct = ShardAggregator(ShardSpec("s0", 0, 4), bits(1.0), beta=0.5,
                                 base_revision="rev0", total_size=4)
        direct.apply_round([proposal("a", 0.5)], 1)
        out = worker().run_round([proposal("a", 0.5)], 1, gate=accepted("a"))
        self.assertEqual(out["state_hash"], direct.state_hash())


class CoordinatorOptionTest(unittest.TestCase):
    def test_the_coordinator_forwards_both_options(self):
        specs = [ShardSpec("s0", 0, 4)]
        coord = Coordinator(specs, bits(1.0), base_revision="rev0",
                            beta=0.5, momentum="nesterov",
                            master_dtype="float32")
        shard = coord.aggregator.shards[0]
        self.assertEqual(shard.momentum, "nesterov")
        self.assertIsNotNone(shard._master)

    def test_the_coordinator_default_is_unchanged(self):
        coord = Coordinator([ShardSpec("s0", 0, 4)], bits(1.0),
                            base_revision="rev0")
        shard = coord.aggregator.shards[0]
        self.assertEqual(shard.momentum, "ema")
        self.assertIsNone(shard._master)


if __name__ == "__main__":
    unittest.main()

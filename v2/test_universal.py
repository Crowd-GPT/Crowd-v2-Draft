"""Universal pools: who may train with whom, and what it costs.

The interesting failure of a heterogeneous pool is not arithmetic — the merge
is integer bf16 and agrees bit-for-bit across hardware — it is silently handing
a peer a shard it cannot hold, or forming a pool that is slower than the wait
it was meant to remove. Those are the cases these tests pin.
"""
from __future__ import annotations

import json
import unittest

from v2.universal import (
    Capability, Incompatible, common_contract, compatibility, form_pools,
    plan_shards,
)

BF16 = ("crowd-v2-bf16",)
SMALL = 1_000_000


def peer(pid: str, device: str = "cuda", *, dtypes=("bf16",), throughput=1e6,
         memory_bytes=1 << 40, codecs=BF16, label="") -> Capability:
    return Capability(peer_id=pid, device=device, dtypes=dtypes,
                      throughput=throughput, memory_bytes=memory_bytes,
                      codecs=codecs, label=label)


class CapabilityTest(unittest.TestCase):
    def test_the_good_shape_validates(self):
        self.assertEqual(peer("a").peer_id, "a")

    def test_bad_fields_are_refused(self):
        cases = [
            {"peer_id": ""},
            {"device": ""},
            {"dtypes": ("int4",)},
            {"dtypes": ()},
            {"codecs": ()},
            {"throughput": 0},
            {"throughput": -1},
            {"memory_bytes": 0},
        ]
        for case in cases:
            with self.subTest(case=case):
                kwargs = {"peer_id": "p", "device": "cuda", "dtypes": ("bf16",),
                          "throughput": 1e6, "memory_bytes": 1 << 30}
                kwargs.update(case)
                with self.assertRaises(ValueError):
                    Capability(**kwargs)

    def test_seconds_follow_throughput(self):
        self.assertAlmostEqual(peer("a", throughput=2e6).seconds_for(4_000_000), 2.0)

    def test_the_digest_is_stable_and_sensitive(self):
        a = peer("a")
        self.assertEqual(a.digest, peer("a").digest)
        self.assertNotEqual(a.digest, peer("a", throughput=2e6).digest)

    def test_json_round_trip(self):
        a = peer("a", label="RTX 4060 Ti")
        again = Capability.from_dict(json.loads(json.dumps(a.as_dict())))
        self.assertEqual(again.digest, a.digest)
        self.assertEqual(again.label, "RTX 4060 Ti")


class ContractTest(unittest.TestCase):
    def test_bf16_wins_when_everyone_has_it(self):
        contract = common_contract([peer("a"), peer("b", device="rocm")])
        self.assertEqual(contract.dtype, "bf16")
        self.assertEqual(contract.members, ("a", "b"))

    def test_the_best_common_dtype_is_chosen(self):
        contract = common_contract([
            peer("a", dtypes=("bf16", "fp16", "fp32")),
            peer("b", dtypes=("fp16", "fp32")),
        ])
        self.assertEqual(contract.dtype, "fp16")

    def test_a_shared_codec_is_required(self):
        with self.assertRaises(Incompatible):
            common_contract([peer("a"), peer("b", codecs=("other-codec",))])

    def test_an_empty_pool_is_refused(self):
        with self.assertRaises(ValueError):
            common_contract([])


class CompatibilityTest(unittest.TestCase):
    def test_a_mixed_pool_reports_its_price_rather_than_refusing(self):
        report = compatibility([peer("gpu", throughput=5e6),
                                peer("cpu", device="cpu", throughput=2e5)])
        self.assertTrue(report["compatible"])
        self.assertFalse(report["homogeneous"])
        self.assertEqual(report["devices"], ["cpu", "cuda"])
        self.assertAlmostEqual(report["slowdown"], 25.0)
        self.assertEqual(report["slowest"], "cpu")
        self.assertEqual(report["fastest"], "gpu")

    def test_a_homogeneous_pool_has_no_slowdown(self):
        report = compatibility([peer("a"), peer("b")])
        self.assertTrue(report["homogeneous"])
        self.assertAlmostEqual(report["slowdown"], 1.0)

    def test_incompatible_peers_come_back_as_a_report(self):
        report = compatibility([peer("a"), peer("b", codecs=("other-codec",))])
        self.assertFalse(report["compatible"])
        self.assertIn("codec", report["reason"])


class ShardPlanTest(unittest.TestCase):
    def test_the_plan_covers_the_whole_vector_exactly_once(self):
        plan = plan_shards([peer("a", throughput=2e6), peer("b", device="rocm")],
                           SMALL, total_shards=8)
        spans = [(row["start"], row["end"]) for row in plan["assignments"]]
        self.assertEqual(spans[0][0], 0)
        self.assertEqual(spans[-1][1], SMALL)
        for (_, end), (start, _) in zip(spans, spans[1:]):
            self.assertEqual(end, start)
        self.assertEqual(sum(row["params"] for row in plan["assignments"]), SMALL)

    def test_the_faster_peer_gets_more_shards(self):
        plan = plan_shards([peer("slow", throughput=1e5),
                            peer("fast", throughput=1e7)],
                           SMALL, total_shards=10)
        by_id = {row["peerId"]: row["shards"] for row in plan["assignments"]}
        self.assertGreater(by_id["fast"], by_id["slow"])

    def test_the_plan_is_independent_of_input_order(self):
        peers = [peer("a", throughput=2e6), peer("b", device="rocm"),
                 peer("c", device="cpu", throughput=1e5)]
        one = plan_shards(peers, SMALL, total_shards=9)
        two = plan_shards(list(reversed(peers)), SMALL, total_shards=9)
        self.assertEqual(one, two)

    def test_memory_is_a_real_limit(self):
        # The big peer is capped by its memory and the overflow has to move.
        plan = plan_shards([peer("tiny", throughput=1e6, memory_bytes=1 << 20),
                            peer("huge", throughput=9e6, memory_bytes=1 << 40)],
                           SMALL, total_shards=10)
        by_id = {row["peerId"]: row for row in plan["assignments"]}
        self.assertLessEqual(by_id["tiny"]["params"], (1 << 20) // 4)
        self.assertGreater(by_id["huge"]["params"], by_id["tiny"]["params"])

    def test_a_peer_that_cannot_hold_its_share_is_refused(self):
        with self.assertRaises(Incompatible):
            plan_shards([peer("a"), peer("b", memory_bytes=1)],
                        SMALL, total_shards=4)

    def test_too_few_shards_is_refused(self):
        with self.assertRaises(ValueError):
            plan_shards([peer("a"), peer("b")], SMALL, total_shards=1)


class PoolFormationTest(unittest.TestCase):
    def test_a_homogeneous_group_is_preferred(self):
        plan = form_pools([peer("a"), peer("b"),
                           peer("c", device="rocm")])
        self.assertEqual(len(plan.pools), 1)
        self.assertEqual(plan.pools[0].kind, "homogeneous")
        self.assertEqual(plan.pools[0].members, ("a", "b"))
        self.assertEqual(plan.waiting, ("c",))

    def test_leftovers_of_different_backends_form_a_universal_pool(self):
        plan = form_pools([peer("gpu", throughput=5e6),
                           peer("roc", device="rocm", throughput=4e6),
                           peer("cpu", device="cpu", throughput=2e5)])
        self.assertEqual(len(plan.pools), 1)
        self.assertEqual(plan.pools[0].kind, "universal")
        self.assertEqual(plan.pools[0].members, ("cpu", "gpu", "roc"))
        self.assertEqual(plan.waiting, ())

    def test_one_peer_alone_waits(self):
        plan = form_pools([peer("only")])
        self.assertEqual(plan.pools, ())
        self.assertEqual(plan.waiting, ("only",))
        self.assertIn("too few", plan.reason)

    def test_a_universal_pool_is_refused_when_waiting_is_cheaper(self):
        # A 25x slowdown for three peers is worse than waiting for a peer that
        # matches: the caller states how long a wait costs and the policy obeys.
        slow = [peer("gpu", throughput=5e6), peer("cpu", device="cpu",
                                                  throughput=2e5)]
        # The round costs 1M/2e5 = 5 s, so a 1 s wait is the cheaper choice.
        plan = form_pools(slow, elements_per_round=SMALL, wait_estimate_s=1.0)
        self.assertEqual(plan.pools, ())
        self.assertEqual(set(plan.waiting), {"cpu", "gpu"})

    def test_a_universal_pool_is_formed_when_it_is_faster_than_the_wait(self):
        slow = [peer("gpu", throughput=5e6), peer("cpu", device="cpu",
                                                  throughput=2e5)]
        plan = form_pools(slow, elements_per_round=SMALL, wait_estimate_s=1e9)
        self.assertEqual(len(plan.pools), 1)
        self.assertEqual(plan.pools[0].kind, "universal")

    def test_the_report_is_json_ready(self):
        plan = form_pools([peer("a"), peer("b", device="rocm")])
        text = json.dumps(plan.as_dict())
        self.assertIn("universal", text)


if __name__ == "__main__":
    unittest.main()

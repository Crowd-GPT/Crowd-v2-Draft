import hashlib
import unittest

from v2.protocol import ProtocolError, RoundManifest, ShardClaim, ShardResult, Submission
from v2.tracks import Mode, Track, TrackError, track_for_mode, validate_mode_track


def h(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


class TrackTest(unittest.TestCase):
    def test_mode_track_mapping(self):
        self.assertIs(track_for_mode(Mode.BACKPROP), Track.BASE)
        self.assertIs(track_for_mode("local"), Track.BASE)
        self.assertIs(track_for_mode("relora"), Track.ADAPTER)

    def test_relora_rejected_on_base(self):
        with self.assertRaises(TrackError):
            validate_mode_track("relora", "base")

    def test_local_rejected_on_adapter(self):
        with self.assertRaises(TrackError):
            validate_mode_track("local", "adapter")


class ManifestTest(unittest.TestCase):
    def manifest(self, **kw):
        base = dict(
            round=7,
            base_revision="rev-7",
            base_hash=h("base"),
            codec="sparseloco-2bit",
            delta_hashes=tuple(sorted([h("a"), h("b")])),
            weights={h("a"): 0.5, h("b"): 0.5},
            shard_count=8,
            witnesses=3,
            deadline=1000.0,
            eval_hash=h("eval"),
            created_at=900.0,
        )
        base.update(kw)
        return RoundManifest(**base)

    def test_round_trip_and_hash(self):
        m = self.manifest().validate()
        again = RoundManifest(**m.as_dict()).validate()
        self.assertEqual(m.content_hash(), again.content_hash())
        self.assertEqual(m.as_dict(), again.as_dict())

    def test_rejects_unsorted_hashes(self):
        unsorted = tuple(sorted([h("a"), h("b")], reverse=True))
        m = self.manifest(delta_hashes=unsorted)
        with self.assertRaises(ProtocolError):
            m.validate()

    def test_rejects_duplicate_hashes(self):
        m = self.manifest(delta_hashes=(h("a"), h("a")))
        with self.assertRaises(ProtocolError):
            m.validate()


class SubmissionTest(unittest.TestCase):
    def submission(self, **kw):
        base = dict(
            submission_id="s1",
            client_id="c1",
            round=7,
            mode="local",
            track="base",
            delta_hash=h("delta"),
            delta_bytes=1024,
            tokens=4096,
            steps=20,
            loss_mean=3.2,
            dtype="bf16",
            device="cuda",
            module_scope="blocks.0",
            head_on_gpu=False,
        )
        base.update(kw)
        return Submission(**base)

    def test_local_module_submission(self):
        self.submission().validate()

    def test_backprop_cannot_be_module_scoped(self):
        with self.assertRaises(ProtocolError):
            self.submission(mode="backprop", module_scope="blocks.0").validate()

    def test_relora_cannot_be_module_scoped(self):
        with self.assertRaises(ProtocolError):
            self.submission(mode="relora", track="adapter", module_scope="blocks.0").validate()

    def test_relora_requires_adapter_track(self):
        with self.assertRaises(ProtocolError):
            self.submission(mode="relora", track="base", module_scope=None).validate()


class ShardTest(unittest.TestCase):
    def test_claim_and_result(self):
        claim = ShardClaim(
            shard_id="s0", round=7, param_start=0, param_end=100,
            aggregator_id="agg1", base_revision="rev-7",
            input_root=h("inputs"), deadline=1000.0,
        ).validate()
        result = ShardResult(
            shard_id="s0", round=7, param_start=0, param_end=100,
            aggregator_id="agg1", base_revision="rev-7",
            input_root=h("inputs"), output_hash=h("out"), output_bytes=400,
            verdict_root=h("verdict"), gate_state="measured",
        ).validate()
        self.assertTrue(claim.content_hash())
        self.assertEqual(result.as_dict()["gate_state"], "measured")

    def test_rejects_empty_range(self):
        with self.assertRaises(ProtocolError):
            ShardClaim(
                shard_id="s0", round=1, param_start=10, param_end=10,
                aggregator_id="a", base_revision="r", input_root=h("x"), deadline=1.0,
            ).validate()

    def test_rejects_unknown_gate(self):
        with self.assertRaises(ProtocolError):
            ShardResult(
                shard_id="s0", round=1, param_start=0, param_end=10,
                aggregator_id="a", base_revision="r", input_root=h("x"),
                output_hash=h("o"), output_bytes=1, verdict_root=h("v"),
                gate_state="trust-me",
            ).validate()


if __name__ == "__main__":
    unittest.main()

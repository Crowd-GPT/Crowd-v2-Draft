import os
import tempfile
import unittest
from types import SimpleNamespace

from v2.hf_store import (
    DEFAULT_REPO_ID,
    HFObjectStore,
    MemoryObjectStore,
    adapter_key,
    checkpoint_key,
    delta_key,
    duel_key,
    manifest_key,
    round_prefix,
)


class FakeApi:
    def __init__(self):
        self.calls = []

    def upload_file(self, **kw):
        self.calls.append(("upload", kw))
        return SimpleNamespace(oid="sha-upload")

    def create_commit(self, **kw):
        self.calls.append(("commit", kw))
        return SimpleNamespace(oid="sha-batch")

    def list_repo_files(self, repo_id, repo_type=None, revision=None):
        return ["v2/rounds/000001/manifest.json", "model_bf16.safetensors",
                "v2/rounds/000001/deltas/abc.spk"]

    def delete_file(self, **kw):
        self.calls.append(("delete", kw))
        return SimpleNamespace(oid="sha-delete")

    def file_exists(self, **kw):
        return kw.get("filename") == "v2/rounds/000001/manifest.json"


def fake_download(**kw):
    fd, path = tempfile.mkstemp()
    with os.fdopen(fd, "wb") as f:
        f.write(b"payload")
    return path


class PathTest(unittest.TestCase):
    def test_paths(self):
        self.assertEqual(round_prefix(1), "v2/rounds/000001")
        self.assertEqual(delta_key(1, "abc"), "v2/rounds/000001/deltas/abc.spk")
        self.assertEqual(manifest_key(7), "v2/rounds/000007/manifest.json")
        self.assertEqual(duel_key(7, "d1"), "v2/rounds/000007/duels/d1.json")
        self.assertEqual(checkpoint_key(500, "model_bf16.safetensors"),
                         "v2/checkpoints/step-00000500/model_bf16.safetensors")
        self.assertEqual(adapter_key("seg-0"), "v2/adapters/seg-0/adapter.safetensors")


class MemoryStoreTest(unittest.TestCase):
    def test_roundtrip(self):
        s = MemoryObjectStore()
        r = s.put_bytes("a/b", b"123")
        self.assertEqual(r["key"], "a/b")
        self.assertEqual(s.get_bytes("a/b"), b"123")
        self.assertTrue(s.exists("a/b"))
        self.assertEqual(s.list("a/"), ["a/b"])
        s.delete("a/b")
        self.assertFalse(s.exists("a/b"))

    def test_batch(self):
        s = MemoryObjectStore()
        r = s.commit_batch({"a": b"1", "b": b"2"})
        self.assertEqual(r["keys"], ["a", "b"])
        self.assertEqual(s.get_bytes("b"), b"2")


class HFStoreTest(unittest.TestCase):
    def setUp(self):
        self.api = FakeApi()
        self.store = HFObjectStore(api=self.api, download=fake_download)

    def test_defaults(self):
        self.assertEqual(self.store.repo_id, DEFAULT_REPO_ID)
        self.assertEqual(self.store.repo_type, "model")

    def test_url(self):
        self.assertEqual(
            self.store.url("v2/x", revision="sha1"),
            "https://huggingface.co/Vxtzq/Crowd-v1.5/resolve/sha1/v2/x",
        )
        ds = HFObjectStore(repo_type="dataset", api=self.api, download=fake_download)
        self.assertEqual(
            ds.url("v2/x", revision="sha1"),
            "https://huggingface.co/datasets/Vxtzq/Crowd-v1.5/resolve/sha1/v2/x",
        )

    def test_put_bytes(self):
        r = self.store.put_bytes("v2/a", b"abc")
        self.assertEqual(r["revision"], "sha-upload")
        kind, kw = self.api.calls[-1]
        self.assertEqual(kind, "upload")
        self.assertEqual(kw["path_in_repo"], "v2/a")
        self.assertEqual(kw["path_or_fileobj"].getvalue(), b"abc")

    def test_commit_batch(self):
        r = self.store.commit_batch({"a": b"1", "b": b"2"})
        self.assertEqual(r["revision"], "sha-batch")
        kind, kw = self.api.calls[-1]
        self.assertEqual(kind, "commit")
        self.assertEqual(len(kw["operations"]), 2)
        self.assertEqual(sorted(op.path_in_repo for op in kw["operations"]), ["a", "b"])

    def test_get_bytes_and_exists(self):
        self.assertEqual(self.store.get_bytes("v2/a"), b"payload")
        self.assertTrue(self.store.exists("v2/rounds/000001/manifest.json"))
        self.assertFalse(self.store.exists("missing"))

    def test_list_and_delete(self):
        self.assertEqual(self.store.list("v2/rounds/000001"),
                         ["v2/rounds/000001/deltas/abc.spk",
                          "v2/rounds/000001/manifest.json"])
        r = self.store.delete("v2/a")
        self.assertEqual(r["revision"], "sha-delete")
        self.assertEqual(self.api.calls[-1][1]["path_in_repo"], "v2/a")


if __name__ == "__main__":
    unittest.main()

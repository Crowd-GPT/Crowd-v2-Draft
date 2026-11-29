"""Hugging Face object storage for Crowd-v2.

The v2 plan uses the existing model repo, ``Vxtzq/Crowd-v1.5``, as the blob
store. No R2, no S3. Deltas, round manifests, duel records, and periodic
checkpoints live under a ``v2/`` prefix so they do not collide with the v1
``model_bf16.safetensors`` and engram files.

Revision pinning is part of the contract: every manifest names the HF commit
SHA it was built from, and clients fetch files from that revision. Uploads
create a new commit; the coordinator records the returned OID.

A real deployment runs this on the coordinator or a trusted aggregator with an
HF write token. Untrusted clients do not need write access; they submit small
sparse deltas to the service, which batches them into one HF commit per round.
"""
from __future__ import annotations

import io
import os
from typing import Mapping, Optional, Protocol, Sequence, runtime_checkable

DEFAULT_REPO_ID = "Vxtzq/Crowd-v1.5"
DEFAULT_REPO_TYPE = "model"
HF_BASE = "https://huggingface.co"


class StoreError(RuntimeError):
    """A storage operation failed."""


@runtime_checkable
class ObjectStore(Protocol):
    def put_bytes(self, key: str, data: bytes, *, message: Optional[str] = None) -> dict: ...
    def get_bytes(self, key: str, *, revision: Optional[str] = None) -> bytes: ...
    def exists(self, key: str, *, revision: Optional[str] = None) -> bool: ...
    def url(self, key: str, *, revision: Optional[str] = None) -> str: ...
    def list(self, prefix: str = "", *, revision: Optional[str] = None) -> list[str]: ...
    def delete(self, key: str, *, message: Optional[str] = None) -> dict: ...
    def commit_batch(self, files: Mapping[str, bytes], *, message: Optional[str] = None) -> dict: ...


# ---- path scheme ---------------------------------------------------------
def round_prefix(round_no: int) -> str:
    return f"v2/rounds/{int(round_no):06d}"


def delta_key(round_no: int, delta_hash: str, ext: str = "spk") -> str:
    return f"{round_prefix(round_no)}/deltas/{delta_hash}.{ext}"


def manifest_key(round_no: int) -> str:
    return f"{round_prefix(round_no)}/manifest.json"


def duel_key(round_no: int, duel_id: str) -> str:
    return f"{round_prefix(round_no)}/duels/{duel_id}.json"


def shard_result_key(round_no: int, shard_id: str, aggregator_id: str) -> str:
    return f"{round_prefix(round_no)}/shards/{shard_id}/{aggregator_id}.json"


def checkpoint_key(step: int, filename: str) -> str:
    return f"v2/checkpoints/step-{int(step):08d}/{filename}"


def adapter_key(segment: str, filename: str = "adapter.safetensors") -> str:
    return f"v2/adapters/{segment}/{filename}"


# ---- in-memory reference -------------------------------------------------
class MemoryObjectStore:
    """Reference store with git-like revision history.

    Revisions are the load-bearing part of the v2 storage story: a round
    manifest names the commit it was built from, and every client fetches the
    round's files *at that commit*. A reference store that answers any revision
    with "whatever is at head right now" cannot express that rule, so a test
    written against it passes whether or not the rule is implemented. Each
    write here appends an immutable snapshot; reads resolve the named revision,
    and an unknown revision raises instead of quietly serving head.
    """

    def __init__(self) -> None:
        self._data: dict[str, bytes] = {}
        self._history: dict[str, dict[str, bytes]] = {}
        self._rev = 0

    def _next(self) -> str:
        self._rev += 1
        revision = f"mem-{self._rev}"
        self._history[revision] = dict(self._data)
        return revision

    def _snapshot(self, revision: Optional[str]) -> dict[str, bytes]:
        if revision is None:
            return self._data
        key = str(revision)
        if key in self._history:
            return self._history[key]
        known = ", ".join(sorted(self._history)) or "none"
        raise StoreError(f"unknown revision {key} (known: {known})")

    def put_bytes(self, key: str, data: bytes, *, message: Optional[str] = None) -> dict:
        self._data[key] = bytes(data)
        return {"key": key, "revision": self._next()}

    def get_bytes(self, key: str, *, revision: Optional[str] = None) -> bytes:
        snapshot = self._snapshot(revision)
        if key not in snapshot:
            raise StoreError(f"missing key {key} at {revision or 'head'}")
        return snapshot[key]

    def exists(self, key: str, *, revision: Optional[str] = None) -> bool:
        return key in self._snapshot(revision)

    def url(self, key: str, *, revision: Optional[str] = None) -> str:
        self._snapshot(revision)
        return f"memory://{revision or 'head'}/{key}"

    def list(self, prefix: str = "", *, revision: Optional[str] = None) -> list[str]:
        return sorted(k for k in self._snapshot(revision) if k.startswith(prefix))

    def delete(self, key: str, *, message: Optional[str] = None) -> dict:
        self._data.pop(key, None)
        return {"key": key, "revision": self._next()}

    def commit_batch(self, files: Mapping[str, bytes], *, message: Optional[str] = None) -> dict:
        for key, data in files.items():
            self._data[key] = bytes(data)
        return {"keys": sorted(files), "revision": self._next()}


# ---- Hugging Face --------------------------------------------------------
class HFObjectStore:
    """Hugging Face repo store with revision-pinned reads and batched writes."""

    def __init__(self, repo_id: str = DEFAULT_REPO_ID, *,
                 repo_type: str = DEFAULT_REPO_TYPE,
                 token: Optional[str] = None,
                 revision: Optional[str] = None,
                 api=None, download=None) -> None:
        self.repo_id = str(repo_id)
        self.repo_type = str(repo_type)
        self.token = token if token is not None else os.getenv("HF_TOKEN", "")
        self.revision = revision
        self._api = api
        self._download = download

    def _get_api(self):
        if self._api is None:
            from huggingface_hub import HfApi
            self._api = HfApi(token=self.token or None)
        return self._api

    def _get_download(self):
        if self._download is None:
            from huggingface_hub import hf_hub_download
            self._download = hf_hub_download
        return self._download

    def _rev(self, revision: Optional[str]) -> str:
        return str(revision or self.revision or "main")

    def url(self, key: str, *, revision: Optional[str] = None) -> str:
        base = HF_BASE + ("/datasets" if self.repo_type == "dataset" else "")
        return f"{base}/{self.repo_id}/resolve/{self._rev(revision)}/{key}"

    def put_bytes(self, key: str, data: bytes, *, message: Optional[str] = None) -> dict:
        commit = self._get_api().upload_file(
            path_or_fileobj=io.BytesIO(bytes(data)), path_in_repo=key,
            repo_id=self.repo_id, repo_type=self.repo_type, token=self.token or None,
            commit_message=message or f"v2: upload {key}",
        )
        return {"key": key, "revision": getattr(commit, "oid", None)}

    def commit_batch(self, files: Mapping[str, bytes], *, message: Optional[str] = None) -> dict:
        from huggingface_hub import CommitOperationAdd
        operations = [CommitOperationAdd(path_in_repo=key,
                                         path_or_fileobj=io.BytesIO(bytes(data)))
                      for key, data in files.items()]
        commit = self._get_api().create_commit(
            repo_id=self.repo_id, repo_type=self.repo_type, operations=operations,
            token=self.token or None, commit_message=message or "v2: round batch",
        )
        return {"keys": sorted(files), "revision": getattr(commit, "oid", None)}

    def get_bytes(self, key: str, *, revision: Optional[str] = None) -> bytes:
        path = self._get_download()(
            repo_id=self.repo_id, filename=key, repo_type=self.repo_type,
            revision=self._rev(revision), token=self.token or None,
        )
        with open(path, "rb") as f:
            return f.read()

    def exists(self, key: str, *, revision: Optional[str] = None) -> bool:
        api = self._get_api()
        if hasattr(api, "file_exists"):
            try:
                return bool(api.file_exists(repo_id=self.repo_id, filename=key,
                                            repo_type=self.repo_type,
                                            revision=self._rev(revision)))
            except Exception:
                return False
        try:
            self.get_bytes(key, revision=revision)
            return True
        except Exception:
            return False

    def list(self, prefix: str = "", *, revision: Optional[str] = None) -> list[str]:
        files = self._get_api().list_repo_files(
            self.repo_id, repo_type=self.repo_type, revision=self._rev(revision))
        return sorted(path for path in files if path.startswith(prefix))

    def delete(self, key: str, *, message: Optional[str] = None) -> dict:
        commit = self._get_api().delete_file(
            path_in_repo=key, repo_id=self.repo_id, repo_type=self.repo_type,
            token=self.token or None, commit_message=message or f"v2: delete {key}",
        )
        return {"key": key, "revision": getattr(commit, "oid", None)}


__all__ = [
    "DEFAULT_REPO_ID", "DEFAULT_REPO_TYPE", "HFObjectStore", "MemoryObjectStore",
    "ObjectStore", "StoreError", "adapter_key", "checkpoint_key", "delta_key",
    "duel_key", "manifest_key", "round_prefix", "shard_result_key",
]

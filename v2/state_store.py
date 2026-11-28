"""SQLite persistence for the Crowd-v2 coordinator.

Only manifests, submissions, duels, shard results, and node trust live here.
No model weights and no delta bytes. The store is deliberately stdlib-only so
the coordinator can run on a small VPS without torch.
"""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from contextlib import contextmanager
from typing import Iterable, Optional

from .protocol import (
    RoundManifest,
    ShardResult,
    Submission,
    canonical_json,
)


class StoreError(RuntimeError):
    """A persistence operation failed."""


_SCHEMA = """
CREATE TABLE IF NOT EXISTS submissions(
  delta_hash TEXT PRIMARY KEY,
  payload TEXT NOT NULL,
  round INTEGER NOT NULL,
  mode TEXT NOT NULL,
  track TEXT NOT NULL,
  client_id TEXT NOT NULL,
  created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS submissions_round ON submissions(round);
CREATE TABLE IF NOT EXISTS duels(
  duel_id TEXT PRIMARY KEY,
  payload TEXT NOT NULL,
  round INTEGER NOT NULL,
  state TEXT NOT NULL,
  arbiter_id TEXT,
  created_at REAL NOT NULL,
  resolved_at REAL
);
CREATE INDEX IF NOT EXISTS duels_round ON duels(round);
CREATE TABLE IF NOT EXISTS shard_results(
  round INTEGER NOT NULL,
  shard_id TEXT NOT NULL,
  aggregator_id TEXT NOT NULL,
  payload TEXT NOT NULL,
  output_hash TEXT NOT NULL,
  created_at REAL NOT NULL,
  PRIMARY KEY(round, shard_id, aggregator_id)
);
CREATE TABLE IF NOT EXISTS manifests(
  round INTEGER PRIMARY KEY,
  payload TEXT NOT NULL,
  revision TEXT,
  created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS nodes(
  node_id TEXT PRIMARY KEY,
  trust_score REAL NOT NULL,
  roles TEXT NOT NULL,
  updated_at REAL NOT NULL
);
"""


class SQLiteStore:
    def __init__(self, path: str = ":memory:") -> None:
        self.path = str(path)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.executescript(_SCHEMA)
            self._conn.commit()

    @contextmanager
    def _tx(self):
        with self._lock:
            try:
                yield self._conn
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise

    # ---- submissions ----------------------------------------------------
    def put_submission(self, submission: Submission) -> None:
        submission.validate()
        with self._tx() as c:
            c.execute(
                "INSERT OR REPLACE INTO submissions"
                "(delta_hash,payload,round,mode,track,client_id,created_at) "
                "VALUES(?,?,?,?,?,?,?)",
                (submission.delta_hash, canonical_json(submission.as_dict()),
                 submission.round, submission.mode, submission.track,
                 submission.client_id, time.time()),
            )

    def get_submission(self, delta_hash: str) -> Optional[Submission]:
        row = self._conn.execute(
            "SELECT payload FROM submissions WHERE delta_hash=?", (delta_hash,)
        ).fetchone()
        return Submission(**json.loads(row["payload"])) if row else None

    def list_submissions(self, round_no: int) -> list[Submission]:
        rows = self._conn.execute(
            "SELECT payload FROM submissions WHERE round=? ORDER BY delta_hash",
            (int(round_no),),
        ).fetchall()
        return [Submission(**json.loads(r["payload"])) for r in rows]

    # ---- duels ----------------------------------------------------------
    def put_duel(self, case) -> None:
        record = case.as_record()
        with self._tx() as c:
            c.execute(
                "INSERT OR REPLACE INTO duels"
                "(duel_id,payload,round,state,arbiter_id,created_at,resolved_at) "
                "VALUES(?,?,?,?,?,?,?)",
                (case.duel_id, canonical_json(record), case.round,
                 case.state.value, case.arbiter_id, case.created_at,
                 case.resolved_at),
            )

    def get_duel(self, duel_id: str) -> Optional[dict]:
        row = self._conn.execute(
            "SELECT payload FROM duels WHERE duel_id=?", (duel_id,)
        ).fetchone()
        return json.loads(row["payload"]) if row else None

    def list_duels(self, round_no: Optional[int] = None) -> list[dict]:
        if round_no is None:
            rows = self._conn.execute("SELECT payload FROM duels ORDER BY duel_id").fetchall()
        else:
            rows = self._conn.execute(
                "SELECT payload FROM duels WHERE round=? ORDER BY duel_id",
                (int(round_no),),
            ).fetchall()
        return [json.loads(r["payload"]) for r in rows]

    # ---- shard results --------------------------------------------------
    def put_shard_result(self, result: ShardResult) -> None:
        result.validate()
        with self._tx() as c:
            c.execute(
                "INSERT OR REPLACE INTO shard_results"
                "(round,shard_id,aggregator_id,payload,output_hash,created_at) "
                "VALUES(?,?,?,?,?,?)",
                (result.round, result.shard_id, result.aggregator_id,
                 canonical_json(result.as_dict()), result.output_hash, time.time()),
            )

    def list_shard_results(self, round_no: int, shard_id: str) -> list[ShardResult]:
        rows = self._conn.execute(
            "SELECT payload FROM shard_results WHERE round=? AND shard_id=? "
            "ORDER BY aggregator_id",
            (int(round_no), str(shard_id)),
        ).fetchall()
        return [ShardResult(**json.loads(r["payload"])) for r in rows]

    # ---- manifests ------------------------------------------------------
    def put_manifest(self, manifest: RoundManifest, revision: str) -> None:
        manifest.validate()
        with self._tx() as c:
            c.execute(
                "INSERT OR REPLACE INTO manifests(round,payload,revision,created_at) "
                "VALUES(?,?,?,?)",
                (manifest.round, canonical_json(manifest.as_dict()),
                 str(revision), time.time()),
            )

    def get_manifest(self, round_no: int) -> Optional[dict]:
        row = self._conn.execute(
            "SELECT payload,revision FROM manifests WHERE round=?", (int(round_no),)
        ).fetchone()
        if not row:
            return None
        out = json.loads(row["payload"])
        out["revision"] = row["revision"]
        return out

    # ---- nodes ----------------------------------------------------------
    def put_node(self, node_id: str, trust_score: float, roles: Iterable[str]) -> None:
        with self._tx() as c:
            c.execute(
                "INSERT OR REPLACE INTO nodes(node_id,trust_score,roles,updated_at) "
                "VALUES(?,?,?,?)",
                (str(node_id), float(trust_score), canonical_json(sorted(roles)), time.time()),
            )

    def node_trust(self) -> dict[str, float]:
        rows = self._conn.execute("SELECT node_id,trust_score FROM nodes").fetchall()
        return {r["node_id"]: float(r["trust_score"]) for r in rows}

    def list_nodes(self) -> list[dict]:
        rows = self._conn.execute(
            "SELECT node_id,trust_score,roles,updated_at FROM nodes ORDER BY node_id"
        ).fetchall()
        return [{"node_id": r["node_id"], "trust_score": r["trust_score"],
                 "roles": json.loads(r["roles"]), "updated_at": r["updated_at"]}
                for r in rows]

    def close(self) -> None:
        with self._lock:
            self._conn.close()


__all__ = ["SQLiteStore", "StoreError"]

"""FastAPI wrapper for the Crowd-v2 coordinator.

The service is intentionally thin: parse JSON into the v2 records, call
``CoordinatorState``, return the record. It never imports torch and never holds
delta bytes.
"""
from __future__ import annotations

import os
from typing import Optional

from fastapi import Body, FastAPI, HTTPException
from fastapi.responses import JSONResponse

from .coordinator_state import CoordinatorState
from .duel import DuelError, DuelPending, DuelVerdict
from .hf_store import DEFAULT_REPO_ID, HFObjectStore, MemoryObjectStore
from .protocol import ProtocolError, ShardResult, Submission
from .state_store import SQLiteStore, StoreError


def create_app(state: CoordinatorState) -> FastAPI:
    app = FastAPI(title="Crowd-v2 coordinator", version="2.0")
    app.state.coordinator = state

    @app.exception_handler(ProtocolError)
    async def _protocol_error(_request, exc: ProtocolError):
        return JSONResponse(status_code=400, content={"error": str(exc)})

    @app.exception_handler(DuelPending)
    async def _duel_pending(_request, exc: DuelPending):
        return JSONResponse(status_code=409, content={"error": str(exc), "state": "pending"})

    @app.exception_handler(DuelError)
    async def _duel_error(_request, exc: DuelError):
        return JSONResponse(status_code=400, content={"error": str(exc)})

    @app.exception_handler(StoreError)
    async def _store_error(_request, exc: StoreError):
        return JSONResponse(status_code=503, content={"error": str(exc)})

    @app.get("/health")
    def health():
        return {"ok": True, "base_revision": state.base_revision}

    # ---- submissions ----------------------------------------------------
    @app.post("/v2/submissions")
    def submit(body: dict = Body(...)):
        try:
            submission = Submission(**body)
        except TypeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        state.submit(submission)
        return {"submission": submission.as_dict()}

    @app.get("/v2/submissions/{delta_hash}")
    def get_submission(delta_hash: str):
        submission = state.get_submission(delta_hash)
        if submission is None:
            raise HTTPException(status_code=404, detail="unknown submission")
        return {"submission": submission.as_dict()}

    # ---- duels ----------------------------------------------------------
    @app.post("/v2/duels")
    def open_duel(body: dict = Body(...)):
        try:
            case = state.report_divergence(
                round_no=int(body["round_no"]), delta_a=str(body["delta_a"]),
                delta_b=str(body["delta_b"]), author_a=str(body["author_a"]),
                author_b=str(body["author_b"]), eval_hash=str(body["eval_hash"]),
                reason=str(body.get("reason", "diverging")),
                bf16_band_a=float(body.get("bf16_band_a", 0.0)),
                bf16_band_b=float(body.get("bf16_band_b", 0.0)),
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {"duel": case.as_record()}

    @app.get("/v2/duels/{duel_id}")
    def get_duel(duel_id: str):
        try:
            return {"duel": state.duel(duel_id)}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/v2/duels/{duel_id}/assign")
    def assign_duel(duel_id: str, body: Optional[dict] = Body(default=None)):
        candidates = (body or {}).get("candidates")
        try:
            case = state.assign_arbiter(duel_id, candidates)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {"duel": case.as_record()}

    @app.post("/v2/duels/{duel_id}/verdict")
    def resolve_duel(duel_id: str, body: dict = Body(...)):
        try:
            verdict = DuelVerdict(**body)
        except TypeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        case = state.resolve(verdict)
        return {"duel": case.as_record()}

    # ---- shard results --------------------------------------------------
    @app.post("/v2/shard-results")
    def shard_result(body: dict = Body(...)):
        try:
            result = ShardResult(**body)
        except TypeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return state.add_shard_result(result)

    # ---- rounds ---------------------------------------------------------
    @app.get("/v2/rounds/{round_no}")
    def round_status(round_no: int):
        return state.status(round_no)

    @app.post("/v2/rounds/{round_no}/publish")
    def publish(round_no: int, body: dict = Body(...)):
        try:
            return state.publish_manifest(
                round_no=round_no, base_hash=str(body["base_hash"]),
                eval_hash=str(body["eval_hash"]),
                deadline=body.get("deadline"),
                tracks=tuple(body["tracks"]) if body.get("tracks") else None,
            )
        except KeyError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/v2/rounds/{round_no}/manifest")
    def get_manifest(round_no: int):
        manifest = state.manifest(round_no)
        if manifest is None:
            raise HTTPException(status_code=404, detail="no manifest for that round")
        return manifest

    # ---- nodes ----------------------------------------------------------
    @app.post("/v2/nodes")
    def register_node(body: dict = Body(...)):
        state.store.put_node(str(body["node_id"]), float(body.get("trust_score", 1.0)),
                             body.get("roles", ["trainer"]))
        return {"node_id": str(body["node_id"]),
                "trust_score": float(body.get("trust_score", 1.0))}

    @app.get("/v2/nodes")
    def list_nodes():
        return {"nodes": state.store.list_nodes()}

    return app


def create_app_from_env() -> FastAPI:
    store = SQLiteStore(os.getenv("CROWDGPT_V2_DB", ":memory:"))
    if os.getenv("CROWDGPT_V2_STORE", "memory").strip().lower() == "hf":
        object_store = HFObjectStore(
            repo_id=os.getenv("CROWDGPT_V2_HF_REPO", DEFAULT_REPO_ID),
            token=os.getenv("HF_TOKEN"),
        )
    else:
        object_store = MemoryObjectStore()
    state = CoordinatorState(
        store, object_store,
        base_revision=os.getenv("CROWDGPT_V2_BASE_REVISION", "main"),
        shard_count=int(os.getenv("CROWDGPT_V2_SHARDS", "8")),
        witnesses=int(os.getenv("CROWDGPT_V2_WITNESSES", "2")),
        codec=os.getenv("CROWDGPT_V2_CODEC", "sparseloco-2bit"),
    )
    return create_app(state)


app = create_app_from_env()


def main() -> None:
    import uvicorn
    # Loopback is the default for a unit that starts by itself; a coordinator
    # that needs to be reachable sets HOST explicitly.
    uvicorn.run("v2.service:app", host=os.getenv("HOST", "0.0.0.0"),
                port=int(os.getenv("PORT", "5007")), reload=False)


if __name__ == "__main__":
    main()


__all__ = ["app", "create_app", "create_app_from_env", "main"]

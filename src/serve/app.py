# src/serve/app.py
"""FastAPI serving layer over answer()/run_agent_stream(). Run:
    uv run --no-sync python -m src.serve.app
(needs Qdrant up + mmwrag indexed, SERVE_API_KEY set in .env for /answer*)."""
from __future__ import annotations

import queue
import tempfile
import threading
from dataclasses import asdict

from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse, StreamingResponse
from prometheus_fastapi_instrumentator import Instrumentator

from src.ingest import JobStore, run_worker

from .auth import require_api_key
from .config import ServeConfig
from .events import format_sse
from .schemas import AnswerRequest

app = FastAPI(title="MMWRAG serving API")
Instrumentator().instrument(app).expose(app, endpoint="/metrics", include_in_schema=False)


def _default_ready_check():
    def check() -> tuple[bool, str]:
        try:
            from src.index import IndexConfig, QdrantStore

            store = QdrantStore(IndexConfig.from_env_file())
            store.count()
        except Exception as exc:  # noqa: BLE001 -- any dependency failure means "not ready"
            return False, str(exc)

        from src.embed_service.config import EmbedServiceConfig

        esc = EmbedServiceConfig.from_env_file()
        if esc.enabled:
            # When EMBED_SERVICE_ENABLED is set, answer() has a second hard
            # dependency (src.embed_service) -- /readyz must say so, or an
            # operator watching this endpoint sees "ready" while every real
            # /answer call fails with a connection error.
            try:
                import httpx

                resp = httpx.get(f"http://{esc.host}:{esc.port}/healthz", timeout=5.0)
                resp.raise_for_status()
            except Exception as exc:  # noqa: BLE001
                return False, f"embed-service unreachable: {exc}"

        return True, ""

    return check


def _default_answer_fn():
    from src.query import answer

    return answer


def _default_agent_stream_fn():
    from src.agent import run_agent_stream

    return run_agent_stream


def _default_run_ingest_job():
    from src.ingest import run_ingest_job

    return run_ingest_job


# Plain attributes on app.state, not FastAPI Depends: these are swapped out by
# tests (fakes) and, in production, point at the real pipelines. Kept simple
# because route bodies call them directly, not as request-scoped dependencies.
app.state.ready_check = _default_ready_check()
app.state.answer_fn = _default_answer_fn()
app.state.agent_stream_fn = _default_agent_stream_fn()
app.state.run_ingest_job = _default_run_ingest_job()
app.state.job_store = JobStore()
app.state.job_queue = queue.Queue()


def _start_ingest_worker() -> None:
    """One daemon thread, started once at import time, draining app.state.job_queue
    strictly sequentially for the life of the process (see design spec: ingestion
    jobs never run concurrently with each other). Reads app.state.run_ingest_job
    fresh on every item so tests can override it per-test without restarting
    the thread."""

    def _run_job(job_id, pdf_path, book_id, store):
        app.state.run_ingest_job(job_id, pdf_path, book_id, store)

    threading.Thread(
        target=run_worker, args=(app.state.job_queue, app.state.job_store),
        kwargs={"run_job": _run_job}, daemon=True,
    ).start()


_start_ingest_worker()


@app.get("/healthz")
def healthz() -> dict:
    """Liveness: 200 iff the process is up. Never touches Qdrant/models."""
    return {"status": "ok"}


@app.get("/readyz")
def readyz() -> JSONResponse:
    """Readiness: 200 iff dependencies (Qdrant) are reachable, else 503."""
    ok, reason = app.state.ready_check()
    if ok:
        return JSONResponse({"status": "ready"})
    return JSONResponse({"status": "not_ready", "reason": reason}, status_code=503)


def _answer_events(question: str, book_id: str | None, top_k: int | None):
    """Runs answer_fn in a background thread so its synchronous on_event
    callbacks can be turned into SSE chunks as soon as they fire, instead of
    all landing at once after answer() returns. Starlette iterates a plain
    (sync) generator in a threadpool automatically (StreamingResponse ->
    iterate_in_threadpool), so this function itself stays a normal generator."""
    q: queue.Queue = queue.Queue()

    def on_event(name: str, data: dict) -> None:
        q.put((name, data))

    def worker() -> None:
        try:
            app.state.answer_fn(question, book_id=book_id, top_k=top_k, on_event=on_event)
        except Exception as exc:  # noqa: BLE001 -- surfaced to the client as an SSE event
            q.put(("error", {"message": str(exc)}))
        finally:
            q.put(None)

    threading.Thread(target=worker, daemon=True).start()
    while True:
        item = q.get()
        if item is None:
            return
        name, data = item
        yield format_sse(name, data)


@app.post("/answer", dependencies=[Depends(require_api_key)])
def answer_endpoint(req: AnswerRequest) -> StreamingResponse:
    """SSE stream of the baseline answer() pipeline: "retrieval" -> "context"
    -> "answer" (or "error" on failure). See on_event in src.query.answer."""
    return StreamingResponse(_answer_events(req.question, req.book_id, req.top_k),
                              media_type="text/event-stream")


async def _agent_events(question: str, book_id: str | None):
    try:
        async for name, data in app.state.agent_stream_fn(question, book_id=book_id):
            yield format_sse(name, data)
    except Exception as exc:  # noqa: BLE001 -- surfaced to the client as an SSE event
        yield format_sse("error", {"message": str(exc)})


@app.post("/answer/agentic", dependencies=[Depends(require_api_key)])
def answer_agentic_endpoint(req: AnswerRequest) -> StreamingResponse:
    """SSE stream of the LangGraph agent: "tool_call"/"tool_result" per round,
    then "answer" (or "error" on failure). See run_agent_stream in src.agent."""
    return StreamingResponse(_agent_events(req.question, req.book_id),
                              media_type="text/event-stream")


@app.post("/ingest", dependencies=[Depends(require_api_key)], status_code=202)
async def ingest_endpoint(file: UploadFile = File(...), book_id: str = Form(...)) -> dict:
    """Accepts a PDF upload, enqueues it for the background ingest worker, and
    returns immediately with a job_id to poll via GET /ingest/{job_id}."""
    if not book_id.strip():
        raise HTTPException(status_code=422, detail="book_id is required")
    content = await file.read()
    if not content.startswith(b"%PDF"):
        raise HTTPException(status_code=422, detail="uploaded file is not a PDF")

    tmp = tempfile.NamedTemporaryFile(suffix=".pdf", delete=False)
    try:
        tmp.write(content)
    finally:
        tmp.close()

    job = app.state.job_store.create(book_id)
    app.state.job_queue.put((job.job_id, tmp.name))
    return {"job_id": job.job_id}


@app.get("/ingest/{job_id}", dependencies=[Depends(require_api_key)])
def ingest_status_endpoint(job_id: str) -> dict:
    job = app.state.job_store.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="unknown job_id")
    return asdict(job)


def main() -> None:
    import uvicorn

    cfg = ServeConfig.from_env_file()
    uvicorn.run(app, host=cfg.host, port=cfg.port)


if __name__ == "__main__":
    main()

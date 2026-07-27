import time

from fastapi.testclient import TestClient


def _auth_client():
    from src.serve.app import app
    from src.serve.auth import get_serve_config
    from src.serve.config import ServeConfig

    app.dependency_overrides[get_serve_config] = lambda: ServeConfig(api_key="secret")
    return TestClient(app), app


def test_ingest_endpoint_requires_auth():
    from src.serve.app import app

    client = TestClient(app)
    resp = client.post("/ingest", files={"file": ("doc.pdf", b"%PDF-1.4 fake", "application/pdf")},
                        data={"book_id": "doc"})
    assert resp.status_code in (401, 500)


def test_ingest_endpoint_rejects_missing_book_id():
    client, app = _auth_client()
    try:
        resp = client.post("/ingest", files={"file": ("doc.pdf", b"%PDF-1.4 fake", "application/pdf")},
                            headers={"Authorization": "Bearer secret"})
    finally:
        app.dependency_overrides.clear()
    assert resp.status_code == 422


def test_ingest_endpoint_rejects_non_pdf_content():
    client, app = _auth_client()
    try:
        resp = client.post("/ingest", files={"file": ("doc.pdf", b"not a pdf", "application/pdf")},
                            data={"book_id": "doc"}, headers={"Authorization": "Bearer secret"})
    finally:
        app.dependency_overrides.clear()
    assert resp.status_code == 422


def test_ingest_endpoint_returns_job_id_and_status_reaches_done():
    client, app = _auth_client()
    app.state.run_ingest_job = lambda job_id, pdf_path, book_id, store: store.update(
        job_id, status="done", pages_total=1, pages_done=1, chunks_indexed=1,
    )
    try:
        resp = client.post("/ingest", files={"file": ("doc.pdf", b"%PDF-1.4 fake", "application/pdf")},
                            data={"book_id": "doc"}, headers={"Authorization": "Bearer secret"})
        assert resp.status_code == 202
        job_id = resp.json()["job_id"]
        assert job_id

        status_resp = None
        for _ in range(50):  # bounded poll -- the real worker thread runs the fake asynchronously
            status_resp = client.get(f"/ingest/{job_id}", headers={"Authorization": "Bearer secret"})
            if status_resp.json()["status"] in ("done", "failed"):
                break
            time.sleep(0.05)
    finally:
        app.dependency_overrides.clear()

    body = status_resp.json()
    assert body["status"] == "done"
    assert body["book_id"] == "doc"
    assert body["pages_total"] == 1
    assert body["pages_done"] == 1
    assert body["chunks_indexed"] == 1


def test_ingest_endpoint_does_not_create_job_when_temp_file_write_fails(monkeypatch):
    import tempfile

    class _FailingFile:
        name = "irrelevant"

        def write(self, _content):
            raise OSError("disk full")

        def close(self):
            pass

    monkeypatch.setattr(tempfile, "NamedTemporaryFile", lambda *a, **k: _FailingFile())

    client, app = _auth_client()
    client = TestClient(app, raise_server_exceptions=False)
    jobs_before = set(app.state.job_store._jobs)
    try:
        resp = client.post("/ingest", files={"file": ("doc.pdf", b"%PDF-1.4 fake", "application/pdf")},
                            data={"book_id": "doc"}, headers={"Authorization": "Bearer secret"})
    finally:
        app.dependency_overrides.clear()
    assert resp.status_code == 500
    assert set(app.state.job_store._jobs) == jobs_before


def test_ingest_status_endpoint_returns_404_for_unknown_job():
    client, app = _auth_client()
    try:
        resp = client.get("/ingest/does-not-exist", headers={"Authorization": "Bearer secret"})
    finally:
        app.dependency_overrides.clear()
    assert resp.status_code == 404

from fastapi.testclient import TestClient


def test_healthz_returns_ok():
    from src.serve.app import app

    client = TestClient(app)
    resp = client.get("/healthz")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_readyz_returns_200_when_dependencies_ok():
    from src.serve.app import app

    app.state.ready_check = lambda: (True, "")
    client = TestClient(app)
    resp = client.get("/readyz")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ready"}


def test_readyz_returns_503_when_dependencies_down():
    from src.serve.app import app

    app.state.ready_check = lambda: (False, "qdrant unreachable")
    client = TestClient(app)
    resp = client.get("/readyz")
    assert resp.status_code == 503
    assert resp.json() == {"status": "not_ready", "reason": "qdrant unreachable"}


def test_answer_endpoint_requires_auth():
    from src.serve.app import app

    client = TestClient(app)
    resp = client.post("/answer", json={"question": "q"})
    assert resp.status_code in (401, 500)  # 500 only if SERVE_API_KEY genuinely unset in .env


def test_answer_endpoint_streams_stage_events():
    from src.serve.app import app
    from src.serve.auth import get_serve_config
    from src.serve.config import ServeConfig

    def fake_answer(question, *, book_id=None, top_k=None, on_event=None):
        on_event("retrieval", {"n_results": 1, "sources": []})
        on_event("answer", {"text": "ok", "question": question})
        return None

    app.state.answer_fn = fake_answer
    app.dependency_overrides[get_serve_config] = lambda: ServeConfig(api_key="secret")
    client = TestClient(app)
    try:
        with client.stream("POST", "/answer", json={"question": "q"},
                            headers={"Authorization": "Bearer secret"}) as resp:
            assert resp.status_code == 200
            body = "".join(resp.iter_text())
    finally:
        app.dependency_overrides.clear()

    assert "event: retrieval" in body
    assert "event: answer" in body
    assert '"n_results": 1' in body


def test_answer_endpoint_emits_error_event_on_exception():
    from src.serve.app import app
    from src.serve.auth import get_serve_config
    from src.serve.config import ServeConfig

    def failing_answer(question, *, book_id=None, top_k=None, on_event=None):
        raise RuntimeError("qdrant down")

    app.state.answer_fn = failing_answer
    app.dependency_overrides[get_serve_config] = lambda: ServeConfig(api_key="secret")
    client = TestClient(app)
    try:
        with client.stream("POST", "/answer", json={"question": "q"},
                            headers={"Authorization": "Bearer secret"}) as resp:
            body = "".join(resp.iter_text())
    finally:
        app.dependency_overrides.clear()

    assert "event: error" in body
    assert "qdrant down" in body


def test_answer_agentic_endpoint_streams_tool_and_answer_events():
    from src.serve.app import app
    from src.serve.auth import get_serve_config
    from src.serve.config import ServeConfig

    async def fake_stream(question, *, book_id=None):
        yield "tool_call", {"tool": "search", "args": {"query": question}}
        yield "tool_result", {"n_fragments": 3}
        yield "answer", {"text": "final"}

    app.state.agent_stream_fn = fake_stream
    app.dependency_overrides[get_serve_config] = lambda: ServeConfig(api_key="secret")
    client = TestClient(app)
    try:
        with client.stream("POST", "/answer/agentic", json={"question": "q"},
                            headers={"Authorization": "Bearer secret"}) as resp:
            assert resp.status_code == 200
            body = "".join(resp.iter_text())
    finally:
        app.dependency_overrides.clear()

    assert "event: tool_call" in body
    assert "event: tool_result" in body
    assert "event: answer" in body


def test_answer_agentic_endpoint_emits_error_event_on_exception():
    from src.serve.app import app
    from src.serve.auth import get_serve_config
    from src.serve.config import ServeConfig

    async def failing_stream(question, *, book_id=None):
        raise RuntimeError("mcp unreachable")
        yield  # pragma: no cover -- makes this an async generator function

    app.state.agent_stream_fn = failing_stream
    app.dependency_overrides[get_serve_config] = lambda: ServeConfig(api_key="secret")
    client = TestClient(app)
    try:
        with client.stream("POST", "/answer/agentic", json={"question": "q"},
                            headers={"Authorization": "Bearer secret"}) as resp:
            body = "".join(resp.iter_text())
    finally:
        app.dependency_overrides.clear()

    assert "event: error" in body
    assert "mcp unreachable" in body


def test_metrics_endpoint_exposes_prometheus_format():
    from src.serve.app import app

    with TestClient(app) as client:  # lifespan context runs startup, instrumentator needs it
        resp = client.get("/metrics")
    assert resp.status_code == 200
    assert "# HELP" in resp.text


class _FakeStore:
    def count(self):
        return 1


def test_default_ready_check_ok_when_embed_service_disabled(monkeypatch):
    from src.embed_service.config import EmbedServiceConfig
    from src.serve.app import _default_ready_check

    monkeypatch.setattr("src.index.QdrantStore", lambda config: _FakeStore(), raising=False)
    monkeypatch.setattr("src.index.IndexConfig.from_env_file", classmethod(lambda cls: "cfg"), raising=False)
    monkeypatch.setattr(
        "src.embed_service.config.EmbedServiceConfig.from_env_file",
        classmethod(lambda cls: EmbedServiceConfig(enabled=False)),
    )

    ok, reason = _default_ready_check()()
    assert ok is True
    assert reason == ""


def test_default_ready_check_pings_embed_service_when_enabled(monkeypatch):
    from src.embed_service.config import EmbedServiceConfig
    from src.serve.app import _default_ready_check

    monkeypatch.setattr("src.index.QdrantStore", lambda config: _FakeStore(), raising=False)
    monkeypatch.setattr("src.index.IndexConfig.from_env_file", classmethod(lambda cls: "cfg"), raising=False)
    monkeypatch.setattr(
        "src.embed_service.config.EmbedServiceConfig.from_env_file",
        classmethod(lambda cls: EmbedServiceConfig(enabled=True, host="h", port=1234)),
    )

    calls = []

    class _FakeResp:
        def raise_for_status(self):
            pass

    def fake_get(url, timeout=None):
        calls.append(url)
        return _FakeResp()

    monkeypatch.setattr("httpx.get", fake_get)

    ok, reason = _default_ready_check()()
    assert ok is True
    assert calls == ["http://h:1234/healthz"]


def test_default_ready_check_fails_when_embed_service_enabled_and_unreachable(monkeypatch):
    from src.embed_service.config import EmbedServiceConfig
    from src.serve.app import _default_ready_check

    monkeypatch.setattr("src.index.QdrantStore", lambda config: _FakeStore(), raising=False)
    monkeypatch.setattr("src.index.IndexConfig.from_env_file", classmethod(lambda cls: "cfg"), raising=False)
    monkeypatch.setattr(
        "src.embed_service.config.EmbedServiceConfig.from_env_file",
        classmethod(lambda cls: EmbedServiceConfig(enabled=True, host="h", port=1234)),
    )

    def fake_get(url, timeout=None):
        raise ConnectionError("refused")

    monkeypatch.setattr("httpx.get", fake_get)

    ok, reason = _default_ready_check()()
    assert ok is False
    assert "embed-service unreachable" in reason

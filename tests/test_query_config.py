# tests/test_query_config.py
from src.query.config import QueryConfig, RerankConfig


def test_defaults():
    c = QueryConfig()
    assert c.base_url == "https://openrouter.ai/api/v1"
    assert c.model == "openrouter/owl-alpha"
    assert c.top_k == 8
    assert c.api_key == ""


def test_from_env_file_overrides(tmp_path):
    p = tmp_path / ".env"
    p.write_text(
        "OPENROUTER_API_KEY=sk-xyz\n"
        "OPENROUTER_MODEL=deepseek/deepseek-chat\n"
        "QUERY_TOP_K=5\n",
        encoding="utf-8",
    )
    c = QueryConfig.from_env_file(p)
    assert c.api_key == "sk-xyz"
    assert c.model == "deepseek/deepseek-chat"
    assert c.top_k == 5
    assert c.base_url == "https://openrouter.ai/api/v1"  # default preserved


def test_from_env_file_missing_uses_defaults(tmp_path):
    c = QueryConfig.from_env_file(tmp_path / "nope.env")
    assert c.api_key == ""
    assert c.top_k == 8


def test_rerank_config_defaults(tmp_path):
    p = tmp_path / ".env"
    p.write_text("", encoding="utf-8")
    c = RerankConfig.from_env_file(p)
    assert c.model == "BAAI/bge-reranker-v2-m3"
    assert c.fetch_k == 50
    assert c.device == ""
    assert c.enabled is False
    assert c.max_length == 512


def test_rerank_config_reads_env(tmp_path):
    p = tmp_path / ".env"
    p.write_text(
        "RERANK_ENABLED=true\nRERANK_FETCH_K=50\nRERANK_DEVICE=cpu\nRERANK_MAX_LENGTH=1024\n",
        encoding="utf-8",
    )
    c = RerankConfig.from_env_file(p)
    assert c.enabled is True
    assert c.fetch_k == 50
    assert c.device == "cpu"
    assert c.max_length == 1024

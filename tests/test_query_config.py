# tests/test_query_config.py
from src.query.config import ContextConfig, LLMReliabilityConfig, QueryConfig, RerankConfig


def test_defaults():
    c = QueryConfig()
    assert c.base_url == "https://openrouter.ai/api/v1"
    assert c.model == "poolside/laguna-m.1:free"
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
    assert c.provider == "openrouter"


def test_from_env_file_gigachat_provider(tmp_path):
    p = tmp_path / ".env"
    p.write_text(
        "LLM_PROVIDER=gigachat\n"
        "GIGACHAT_AUTH_KEY=abc123\n"
        "GIGACHAT_MODEL=GigaChat-Pro\n"
        "GIGACHAT_BASE_URL=https://example.test/v1\n"
        "GIGACHAT_VERIFY_SSL=false\n"
        "GIGACHAT_STRUCTURED_OUTPUT=none\n"
        "GIGACHAT_SCOPE=GIGACHAT_API_CORP\n"
        "QUERY_TOP_K=3\n",
        encoding="utf-8",
    )
    c = QueryConfig.from_env_file(p)
    assert c.provider == "gigachat"
    assert c.gigachat_auth_key == "abc123"
    assert c.model == "GigaChat-Pro"
    assert c.base_url == "https://example.test/v1"
    assert c.verify_ssl is False
    assert c.structured_output == "none"
    assert c.gigachat_scope == "GIGACHAT_API_CORP"
    assert c.top_k == 3
    assert c.api_key == ""  # unused for gigachat -- token comes from GigaChatTokenProvider


def test_from_env_file_gigachat_defaults(tmp_path):
    p = tmp_path / ".env"
    p.write_text("LLM_PROVIDER=gigachat\n", encoding="utf-8")
    c = QueryConfig.from_env_file(p)
    assert c.base_url == "https://gigachat.devices.sberbank.ru/api/v1"
    assert c.model == "GigaChat"
    assert c.verify_ssl is True
    assert c.structured_output == "json_object"
    assert c.gigachat_scope == "GIGACHAT_API_PERS"


def test_from_env_file_provider_param_overrides_env(tmp_path):
    p = tmp_path / ".env"
    p.write_text("LLM_PROVIDER=openrouter\nGIGACHAT_AUTH_KEY=k\n", encoding="utf-8")
    c = QueryConfig.from_env_file(p, provider="gigachat")
    assert c.provider == "gigachat"
    assert c.gigachat_auth_key == "k"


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



def test_context_config_defaults(tmp_path):
    p = tmp_path / ".env"
    p.write_text("", encoding="utf-8")
    c = ContextConfig.from_env_file(p)
    assert c.enabled is False
    assert c.token_budget == 2000


def test_context_config_reads_env(tmp_path):
    p = tmp_path / ".env"
    p.write_text("CONTEXT_ENABLED=true\nCONTEXT_TOKEN_BUDGET=2000\n", encoding="utf-8")
    c = ContextConfig.from_env_file(p)
    assert c.enabled is True
    assert c.token_budget == 2000


def test_llm_reliability_config_defaults(tmp_path):
    missing = tmp_path / "does_not_exist.env"
    cfg = LLMReliabilityConfig.from_env_file(missing)
    assert cfg.timeout_s == 120.0
    assert cfg.retry_attempts == 5
    assert cfg.retry_base_delay_s == 5.0


def test_llm_reliability_config_reads_overrides(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "LLM_TIMEOUT_S=30\nLLM_RETRY_ATTEMPTS=3\nLLM_RETRY_BASE_DELAY_S=2.5\n",
        encoding="utf-8",
    )
    cfg = LLMReliabilityConfig.from_env_file(env_file)
    assert cfg.timeout_s == 30.0
    assert cfg.retry_attempts == 3
    assert cfg.retry_base_delay_s == 2.5

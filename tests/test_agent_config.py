# tests/test_agent_config.py
from src.agent.config import AgentConfig


def test_agent_config_defaults_when_env_missing(tmp_path):
    cfg = AgentConfig.from_env_file(tmp_path / "absent.env")
    assert cfg.api_key == ""
    assert cfg.base_url == "https://openrouter.ai/api/v1"
    assert cfg.model == "poolside/laguna-m.1:free"
    assert cfg.mcp_url == "http://127.0.0.1:8000/mcp"
    assert cfg.max_steps == 5


def test_agent_config_reads_env_overrides(tmp_path):
    env = tmp_path / ".env"
    env.write_text(
        "OPENROUTER_API_KEY=k\n"
        "OPENROUTER_MODEL=some/generation-model\n"
        "AGENT_MODEL=some/tool-calling-model\n"
        "AGENT_MAX_STEPS=3\n"
        "MCP_HOST=0.0.0.0\n"
        "MCP_PORT=9000\n",
        encoding="utf-8",
    )
    cfg = AgentConfig.from_env_file(env)
    assert cfg.api_key == "k"
    assert cfg.model == "some/tool-calling-model"  # AGENT_MODEL overrides OPENROUTER_MODEL
    assert cfg.max_steps == 3
    assert cfg.mcp_url == "http://0.0.0.0:9000/mcp"


def test_agent_config_falls_back_to_openrouter_model_without_agent_model(tmp_path):
    env = tmp_path / ".env"
    env.write_text("OPENROUTER_MODEL=some/generation-model\n", encoding="utf-8")
    cfg = AgentConfig.from_env_file(env)
    assert cfg.model == "some/generation-model"

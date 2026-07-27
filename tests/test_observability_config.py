# tests/test_observability_config.py
from src.observability.config import TracingConfig


def test_tracing_config_defaults(tmp_path):
    missing = tmp_path / "does_not_exist.env"
    cfg = TracingConfig.from_env_file(missing)
    assert cfg.enabled is False
    assert cfg.public_key == ""
    assert cfg.secret_key == ""
    assert cfg.host == "http://localhost:3000"


def test_tracing_config_reads_overrides(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "TRACING_ENABLED=true\n"
        "LANGFUSE_PUBLIC_KEY=pk-abc\n"
        "LANGFUSE_SECRET_KEY=sk-abc\n"
        "LANGFUSE_HOST=http://localhost:3001\n",
        encoding="utf-8",
    )
    cfg = TracingConfig.from_env_file(env_file)
    assert cfg.enabled is True
    assert cfg.public_key == "pk-abc"
    assert cfg.secret_key == "sk-abc"
    assert cfg.host == "http://localhost:3001"

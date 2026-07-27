def test_serveconfig_defaults_when_env_missing(tmp_path):
    from src.serve.config import ServeConfig

    cfg = ServeConfig.from_env_file(tmp_path / "absent.env")
    assert cfg.host == "127.0.0.1"
    assert cfg.port == 8080
    assert cfg.api_key == ""


def test_serveconfig_reads_env_file(tmp_path):
    from src.serve.config import ServeConfig

    env_file = tmp_path / ".env"
    env_file.write_text("SERVE_HOST=0.0.0.0\nSERVE_PORT=9000\nSERVE_API_KEY=secret\n", encoding="utf-8")
    cfg = ServeConfig.from_env_file(env_file)
    assert cfg.host == "0.0.0.0"
    assert cfg.port == 9000
    assert cfg.api_key == "secret"

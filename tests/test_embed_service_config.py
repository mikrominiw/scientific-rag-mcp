def test_embedserviceconfig_defaults_when_env_missing(tmp_path):
    from src.embed_service.config import EmbedServiceConfig

    cfg = EmbedServiceConfig.from_env_file(tmp_path / "absent.env")
    assert cfg.host == "127.0.0.1"
    assert cfg.port == 8090
    assert cfg.enabled is False


def test_embedserviceconfig_reads_env_file(tmp_path):
    from src.embed_service.config import EmbedServiceConfig

    env_file = tmp_path / ".env"
    env_file.write_text(
        "EMBED_SERVICE_HOST=0.0.0.0\nEMBED_SERVICE_PORT=9999\nEMBED_SERVICE_ENABLED=true\n",
        encoding="utf-8",
    )
    cfg = EmbedServiceConfig.from_env_file(env_file)
    assert cfg.host == "0.0.0.0"
    assert cfg.port == 9999
    assert cfg.enabled is True

import pytest

from src.parse.config import CloudConfig


def test_cloud_config_reads_env(tmp_path):
    env = tmp_path / ".env"
    env.write_text(
        "PADDLEOCR_TOKEN=abc123\nPADDLEOCR_JOB_URL=https://example/jobs\n", encoding="utf-8"
    )
    cfg = CloudConfig.from_env_file(env)
    assert cfg.token == "abc123"
    assert cfg.job_url == "https://example/jobs"


def test_cloud_config_missing_token_raises(tmp_path):
    env = tmp_path / ".env"
    env.write_text("PADDLEOCR_JOB_URL=https://example/jobs\n", encoding="utf-8")
    with pytest.raises(ValueError, match="PADDLEOCR_TOKEN"):
        CloudConfig.from_env_file(env)

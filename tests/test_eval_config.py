# tests/test_eval_config.py
from src.eval.config import JudgeConfig


def test_defaults():
    c = JudgeConfig()
    assert c.base_url == "https://openrouter.ai/api/v1"
    assert c.model == "nvidia/nemotron-3-ultra-550b-a55b:free"
    assert c.api_key == ""


def test_from_env_file_overrides(tmp_path):
    p = tmp_path / ".env"
    p.write_text(
        "OPENROUTER_API_KEY=sk-xyz\n"
        "GEN_EVAL_JUDGE_MODEL=some/other-model\n",
        encoding="utf-8",
    )
    c = JudgeConfig.from_env_file(p)
    assert c.api_key == "sk-xyz"
    assert c.model == "some/other-model"
    assert c.base_url == "https://openrouter.ai/api/v1"  # default preserved


def test_from_env_file_missing_uses_defaults(tmp_path):
    c = JudgeConfig.from_env_file(tmp_path / "nope.env")
    assert c.api_key == ""
    assert c.model == "nvidia/nemotron-3-ultra-550b-a55b:free"

# tests/test_index_config.py
from src.index.config import IndexConfig, _default_env_path


def test_default_env_path_anchored_to_repo_root():
    # .env must be resolved relative to the repo, not the current working directory,
    # so config loads the same from a terminal or an IDE run-config (any CWD).
    p = _default_env_path()
    assert p.name == ".env"
    assert (p.parent / "pyproject.toml").exists()  # parent is the repo root


def test_defaults():
    c = IndexConfig()
    assert c.host == "localhost"
    assert c.port == 6333
    assert c.collection == "mmwrag"
    assert c.batch_size == 12


def test_from_env_file_overrides(tmp_path):
    p = tmp_path / ".env"
    p.write_text("QDRANT_HOST=db\nQDRANT_PORT=7000\nQDRANT_COLLECTION=books\n", encoding="utf-8")
    c = IndexConfig.from_env_file(p)
    assert c.host == "db"
    assert c.port == 7000
    assert c.collection == "books"


def test_from_env_file_missing_uses_defaults(tmp_path):
    c = IndexConfig.from_env_file(tmp_path / "nope.env")
    assert c.host == "localhost"
    assert c.collection == "mmwrag"

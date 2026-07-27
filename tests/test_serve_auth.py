import pytest
from fastapi import HTTPException


def test_require_api_key_accepts_matching_bearer_token():
    from src.serve.auth import require_api_key
    from src.serve.config import ServeConfig

    require_api_key(authorization="Bearer secret", config=ServeConfig(api_key="secret"))


def test_require_api_key_rejects_missing_header():
    from src.serve.auth import require_api_key
    from src.serve.config import ServeConfig

    with pytest.raises(HTTPException) as exc_info:
        require_api_key(authorization="", config=ServeConfig(api_key="secret"))
    assert exc_info.value.status_code == 401


def test_require_api_key_rejects_wrong_token():
    from src.serve.auth import require_api_key
    from src.serve.config import ServeConfig

    with pytest.raises(HTTPException) as exc_info:
        require_api_key(authorization="Bearer wrong", config=ServeConfig(api_key="secret"))
    assert exc_info.value.status_code == 401


def test_require_api_key_500s_when_server_has_no_key_configured():
    from src.serve.auth import require_api_key
    from src.serve.config import ServeConfig

    with pytest.raises(HTTPException) as exc_info:
        require_api_key(authorization="Bearer anything", config=ServeConfig(api_key=""))
    assert exc_info.value.status_code == 500

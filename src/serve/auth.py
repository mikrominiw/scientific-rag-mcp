# src/serve/auth.py
from __future__ import annotations

from fastapi import Depends, Header, HTTPException, status

from .config import ServeConfig

_BEARER_PREFIX = "Bearer "


def get_serve_config() -> ServeConfig:
    return ServeConfig.from_env_file()


def require_api_key(authorization: str = Header(default=""),
                     config: ServeConfig = Depends(get_serve_config)) -> None:
    """FastAPI dependency guarding /answer*: rejects requests without a valid
    ``Authorization: Bearer <SERVE_API_KEY>`` header. A server with no
    SERVE_API_KEY configured refuses every call (500) instead of silently
    accepting all of them -- a misconfigured deployment should fail loud, not
    open."""
    if not config.api_key:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                             detail="SERVE_API_KEY is not configured")
    token = authorization[len(_BEARER_PREFIX):] if authorization.startswith(_BEARER_PREFIX) else ""
    if token != config.api_key:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED,
                             detail="invalid or missing API key")

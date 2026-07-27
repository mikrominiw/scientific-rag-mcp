# src/query/gigachat_auth.py
from __future__ import annotations

import time
import uuid

_OAUTH_URL = "https://ngw.devices.sberbank.ru:9443/api/v2/oauth"
_REFRESH_MARGIN_S = 60.0  # refresh this many seconds before the token actually expires
_FALLBACK_LIFETIME_S = 25 * 60  # GigaChat tokens live ~30 min; used if the response omits expires_at


class GigaChatTokenProvider:
    """Exchanges GigaChat's permanent Authorization Key (base64 client_id:client_secret,
    from the personal cabinet) for a short-lived OAuth2 access_token via the
    client-credentials flow, caching it and refreshing shortly before expiry.
    ``get_token()`` is the callable passed as ``OpenAICompatibleClient``'s
    ``api_key_provider``."""

    def __init__(self, *, auth_key: str, scope: str = "GIGACHAT_API_PERS",
                 verify_ssl: bool = True) -> None:
        if not auth_key:
            raise RuntimeError(
                "No GigaChat Authorization Key. Set GIGACHAT_AUTH_KEY in .env "
                "(see .env.example)."
            )
        self._auth_key = auth_key
        self._scope = scope
        self._verify_ssl = verify_ssl
        self._token: str | None = None
        self._expires_at: float = 0.0

    def get_token(self) -> str:
        if self._token is None or time.time() >= self._expires_at:
            self._refresh()
        return self._token

    def _refresh(self) -> None:
        import httpx  # heavy import, deferred; only needed when actually talking to GigaChat

        resp = httpx.post(
            _OAUTH_URL,
            headers={
                "Content-Type": "application/x-www-form-urlencoded",
                "Accept": "application/json",
                "RqUID": str(uuid.uuid4()),
                "Authorization": f"Basic {self._auth_key}",
            },
            data={"scope": self._scope},
            verify=self._verify_ssl,
            timeout=30.0,
        )
        resp.raise_for_status()
        body = resp.json()
        self._token = body["access_token"]
        expires_at_ms = body.get("expires_at")
        self._expires_at = (
            expires_at_ms / 1000.0 - _REFRESH_MARGIN_S if expires_at_ms
            else time.time() + _FALLBACK_LIFETIME_S
        )

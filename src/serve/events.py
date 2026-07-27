# src/serve/events.py
from __future__ import annotations

import json


def format_sse(event: str, data: dict) -> str:
    """Encode one Server-Sent Event: an `event:`/`data:` pair terminated by a
    blank line, the wire format the browser EventSource API (and any SSE
    client) expects. `ensure_ascii=False` keeps Cyrillic readable in a raw
    curl/smoke-script dump instead of `\\uXXXX` escapes."""
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"

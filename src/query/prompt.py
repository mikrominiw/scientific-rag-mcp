# src/query/prompt.py
from __future__ import annotations

import json
import re

from .schema import Source

# Matches a backslash that isn't \", \\, or \uXXXX. Models emitting LaTeX inline
# (\mathbb, \to, \varepsilon, ...) in json_object mode (no strict output grammar)
# routinely forget to escape the backslash itself. We can't tell a genuine \t/\n/\r
# control escape from a truncated LaTeX command (\to, \nabla, \rm, ...), and in this
# domain real control chars in prose answers are effectively never intended while
# LaTeX is common -- so treat every other backslash as literal and double it.
_BAD_ESCAPE = re.compile(r'\\(?!["\\]|u[0-9a-fA-F]{4})')

SYSTEM = (
    "Ты — ассистент по научной литературе. Отвечай СТРОГО на основе приведённых "
    "фрагментов источников и ничего не выдумывай. Если ответа в них нет, прямо "
    "напиши, что в источниках информации недостаточно. Отвечай на языке вопроса. "
    "Указывай, какими фрагментами ты воспользовался, по их номерам. "
    'Ответ верни СТРОГО в виде JSON-объекта: {"answer": "<текст ответа>", '
    '"used_source_ids": [<номера использованных фрагментов>]}, без пояснений вне JSON.'
)

ANSWER_JSON_SCHEMA = {
    "name": "rag_answer",
    "strict": True,
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "answer": {"type": "string"},
            "used_source_ids": {"type": "array", "items": {"type": "integer"}},
        },
        "required": ["answer", "used_source_ids"],
    },
}


def _pages(s: Source) -> str:
    return f"с. {s.page_start}" if s.page_start == s.page_end else f"с. {s.page_start}–{s.page_end}"


def build(question: str, sources: list[Source]) -> tuple[str, str]:
    """Build (system, user) messages: numbered context blocks + the question."""
    blocks = []
    for s in sources:
        head = " / ".join(s.heading_path) if s.heading_path else ""
        label = f"[{s.n}] ({s.book_id}, {_pages(s)}" + (f", {head}" if head else "") + ")"
        blocks.append(f"{label}\n{s.text}")
    context = "\n\n".join(blocks)
    user = f"Вопрос: {question}\n\nФрагменты источников:\n{context}"
    return SYSTEM, user


def parse(raw: str, sources: list[Source]) -> tuple[str, list[Source]]:
    """Parse the LLM JSON ``{answer, used_source_ids}``; map ids back to Sources.
    Anything that is not a usable object (broken JSON, ``null``, a list, ...) falls
    back to the raw text with no citations — parse never raises. A non-integer id is
    skipped individually rather than discarding the whole answer."""
    by_n = {s.n: s for s in sources}
    try:
        data = json.loads(raw)
    except ValueError:
        try:
            data = json.loads(_BAD_ESCAPE.sub(r"\\\\", raw))
        except ValueError:
            return raw.strip(), []
    if not isinstance(data, dict):
        return raw.strip(), []
    text = str(data.get("answer", "")).strip()
    used: list[Source] = []
    for i in data.get("used_source_ids") or []:
        try:
            key = int(i)
        except (ValueError, TypeError):
            continue
        if key in by_n:
            used.append(by_n[key])
    return text, used

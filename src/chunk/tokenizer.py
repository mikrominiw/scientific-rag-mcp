from __future__ import annotations

from typing import Callable

TokenCounter = Callable[[str], int]

_MODEL = "BAAI/bge-m3"


class BGEM3TokenCounter:
    """Counts tokens with the BGE-M3 tokenizer (XLM-RoBERTa).

    Lazy: the tokenizer is loaded on first call, so importing/constructing is
    free and offline unit tests can inject a fake counter instead.
    """

    def __init__(self) -> None:
        self._tok = None

    def _ensure(self):
        if self._tok is None:
            from transformers import AutoTokenizer  # heavy import, deferred

            self._tok = AutoTokenizer.from_pretrained(_MODEL)
        return self._tok

    def __call__(self, text: str) -> int:
        return len(self._ensure().encode(text, add_special_tokens=False))


def default_token_counter() -> BGEM3TokenCounter:
    return BGEM3TokenCounter()

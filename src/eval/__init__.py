# src/eval/__init__.py
from __future__ import annotations

from .config import JudgeConfig
from .generation import (
    AnswerGoldItem,
    AnswerMetrics,
    AnswerReport,
    AnswerResult,
    CitationVerdict,
    ClaimVerdict,
    FactVerdict,
    GenerationJudge,
    JudgeVerdict,
    LLMJudge,
    evaluate_answers,
    format_answer_report,
    load_answer_gold,
    score,
)
from .gold import load_crosslingual_gold, load_gold, load_onelang_gold
from .runner import cell_report, evaluate, format_report
from .schema import EvalReport, GoldItem, QuestionResult

__all__ = [
    "load_gold", "load_crosslingual_gold", "load_onelang_gold",
    "evaluate", "format_report", "cell_report",
    "GoldItem", "QuestionResult", "EvalReport",
    "AnswerGoldItem", "load_answer_gold",
    "JudgeVerdict", "ClaimVerdict", "CitationVerdict", "FactVerdict",
    "GenerationJudge", "LLMJudge", "JudgeConfig",
    "AnswerMetrics", "score", "AnswerResult", "AnswerReport",
    "evaluate_answers", "format_answer_report",
]

# src/eval/generation.py
from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

import yaml

from src.query.llm import LLMClient
from src.query.prompt import _pages  # reuse page-range formatting
from src.query.schema import Answer, Source

_REQUIRED_ANSWER_GOLD = ("id", "question", "book_id", "key_facts")


@dataclass(frozen=True)
class AnswerGoldItem:
    """One labelled question for generation-quality eval: the facts a correct
    answer must cover, distilled by hand (not a copy of source text)."""

    id: str
    question: str
    book_id: str
    key_facts: list[str]
    note: str | None = None


def load_answer_gold(path) -> list[AnswerGoldItem]:
    """Load and validate a YAML gold set for generation eval."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError(f"gold file {path}: expected a list, got {type(raw).__name__}")

    items: list[AnswerGoldItem] = []
    for i, entry in enumerate(raw):
        where = entry["id"] if isinstance(entry, dict) and "id" in entry else f"#{i}"
        if not isinstance(entry, dict):
            raise ValueError(f"gold item {where}: expected a mapping")
        for fld in _REQUIRED_ANSWER_GOLD:
            if fld not in entry:
                raise ValueError(f"gold item {where}: missing required field '{fld}'")
        facts = entry["key_facts"]
        if (not isinstance(facts, list) or not facts
                or not all(isinstance(f, str) for f in facts)):
            raise ValueError(f"gold item {where}: 'key_facts' must be a non-empty list of strings")
        items.append(AnswerGoldItem(
            id=str(entry["id"]),
            question=entry["question"],
            book_id=entry["book_id"],
            key_facts=facts,
            note=entry.get("note"),
        ))
    return items


@dataclass(frozen=True)
class ClaimVerdict:
    text: str
    supported: bool


@dataclass(frozen=True)
class CitationVerdict:
    source_id: int
    supports: bool


@dataclass(frozen=True)
class FactVerdict:
    fact: str
    covered: bool


@dataclass(frozen=True)
class JudgeVerdict:
    """Raw result of one judge call: per-claim / per-citation / per-fact verdicts."""

    claims: list[ClaimVerdict]
    citations: list[CitationVerdict]
    facts: list[FactVerdict]


def parse_judge_response(raw: str) -> JudgeVerdict:
    """Parse the judge's JSON verdict. Never raises: broken JSON / a non-object /
    missing keys all fall back to an empty JudgeVerdict (mirrors the resilience
    of src.query.prompt.parse). A malformed individual entry is skipped rather
    than discarding the whole list."""
    try:
        data = json.loads(raw)
    except ValueError:
        return JudgeVerdict(claims=[], citations=[], facts=[])
    if not isinstance(data, dict):
        return JudgeVerdict(claims=[], citations=[], facts=[])

    claims: list[ClaimVerdict] = []
    for c in data.get("claims") or []:
        if isinstance(c, dict) and "text" in c and "supported" in c:
            claims.append(ClaimVerdict(text=str(c["text"]), supported=bool(c["supported"])))

    citations: list[CitationVerdict] = []
    for c in data.get("citations") or []:
        if isinstance(c, dict) and "source_id" in c and "supports" in c:
            try:
                sid = int(c["source_id"])
            except (ValueError, TypeError):
                continue
            citations.append(CitationVerdict(source_id=sid, supports=bool(c["supports"])))

    facts: list[FactVerdict] = []
    for f in data.get("facts") or []:
        if isinstance(f, dict) and "fact" in f and "covered" in f:
            facts.append(FactVerdict(fact=str(f["fact"]), covered=bool(f["covered"])))

    return JudgeVerdict(claims=claims, citations=citations, facts=facts)


JUDGE_SYSTEM = (
    "Ты — строгий эксперт-рецензент ответов RAG-системы по научной литературе. "
    "Разбей проверяемый ответ на атомарные фактические утверждения и для каждого "
    "определи, подтверждается ли оно текстом приведённых источников. Для каждого "
    "перечисленного номера процитированного источника определи, действительно ли "
    "он поддерживает то, что ответ ему приписывает. Для каждого перечисленного "
    "ключевого факта определи, покрыт ли он ответом. Будь строгим: утверждение "
    "считается подтверждённым, только если оно прямо следует из текста "
    "источников, а не из общих знаний."
)

JUDGE_JSON_SCHEMA = {
    "name": "gen_eval_judge",
    "strict": True,
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "claims": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "text": {"type": "string"},
                        "supported": {"type": "boolean"},
                    },
                    "required": ["text", "supported"],
                },
            },
            "citations": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "source_id": {"type": "integer"},
                        "supports": {"type": "boolean"},
                    },
                    "required": ["source_id", "supports"],
                },
            },
            "facts": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "fact": {"type": "string"},
                        "covered": {"type": "boolean"},
                    },
                    "required": ["fact", "covered"],
                },
            },
        },
        "required": ["claims", "citations", "facts"],
    },
}


def build_judge_prompt(question: str, sources: list[Source], answer_text: str,
                        used_source_ids: list[int], key_facts: list[str]) -> tuple[str, str]:
    """Build (system, user) messages for the judge: numbered source blocks (the
    same context the answering LLM saw), the answer under review, which source
    ids it cited, and the gold key facts it should cover."""
    blocks = []
    for s in sources:
        head = " / ".join(s.heading_path) if s.heading_path else ""
        label = f"[{s.n}] ({s.book_id}, {_pages(s)}" + (f", {head}" if head else "") + ")"
        blocks.append(f"{label}\n{s.text}")
    context = "\n\n".join(blocks)
    facts_block = "\n".join(f"- {f}" for f in key_facts) or "(нет)"
    used_block = ", ".join(str(i) for i in used_source_ids) or "(нет)"
    user = (
        f"Вопрос: {question}\n\n"
        f"Фрагменты источников:\n{context}\n\n"
        f"Проверяемый ответ:\n{answer_text}\n\n"
        f"Источники, процитированные ответом (по номерам): {used_block}\n\n"
        f"Ключевые факты, которые должен покрывать правильный ответ:\n{facts_block}"
    )
    return JUDGE_SYSTEM, user


class GenerationJudge(ABC):
    """Swappable judge: scores one answered question against gold key facts."""

    @abstractmethod
    def judge(self, question: str, answer: Answer, key_facts: list[str]) -> JudgeVerdict: ...


class LLMJudge(GenerationJudge):
    """Judge backed by any LLMClient (structured JSON output, one call per
    question). Uses ``answer.context`` as the full context the answering LLM
    saw (for faithfulness) and ``answer.sources`` (the cited subset) to derive
    the ids checked for citation correctness -- ``answer.retrieved`` is NOT
    used here since its ``n`` numbering is pre-context-builder and can
    disagree with what ``answer.sources[].n`` (and thus ``used_source_ids``)
    actually reference."""

    def __init__(self, llm: LLMClient) -> None:
        self._llm = llm

    def judge(self, question: str, answer: Answer, key_facts: list[str]) -> JudgeVerdict:
        used_source_ids = [s.n for s in answer.sources]
        system, user = build_judge_prompt(
            question=question,
            sources=answer.context,
            answer_text=answer.text,
            used_source_ids=used_source_ids,
            key_facts=key_facts,
        )
        raw = self._llm.complete(system=system, user=user, json_schema=JUDGE_JSON_SCHEMA)
        return parse_judge_response(raw)


@dataclass(frozen=True)
class AnswerMetrics:
    """One question's (or the aggregate's) scores. ``None`` means the metric
    had nothing to score (e.g. no claims on a refusal answer) — not a 0."""

    faithfulness: float | None
    relevance: float | None
    citation_correctness: float | None


def score(verdict: JudgeVerdict) -> AnswerMetrics:
    """Pure ratio of True verdicts per list; None when the list is empty."""
    faithfulness = (
        sum(c.supported for c in verdict.claims) / len(verdict.claims)
        if verdict.claims else None
    )
    citation_correctness = (
        sum(c.supports for c in verdict.citations) / len(verdict.citations)
        if verdict.citations else None
    )
    relevance = (
        sum(f.covered for f in verdict.facts) / len(verdict.facts)
        if verdict.facts else None
    )
    return AnswerMetrics(faithfulness=faithfulness, relevance=relevance,
                          citation_correctness=citation_correctness)


@dataclass(frozen=True)
class AnswerResult:
    item: AnswerGoldItem
    answer: Answer
    verdict: JudgeVerdict
    metrics: AnswerMetrics


@dataclass(frozen=True)
class AnswerReport:
    per_question: list[AnswerResult]
    aggregate: AnswerMetrics


def _macro_average(results: list[AnswerResult], attr: str) -> float | None:
    values = [v for r in results if (v := getattr(r.metrics, attr)) is not None]
    return sum(values) / len(values) if values else None


def evaluate_answers(answer_fn, gold: list[AnswerGoldItem], judge: GenerationJudge) -> AnswerReport:
    """Run each gold question through ``answer_fn`` (end-to-end: retrieval + LLM)
    then through ``judge``, and aggregate. ``answer_fn`` is any ``str -> Answer``
    callable (normally ``src.query.answer``, injectable for tests)."""
    results: list[AnswerResult] = []
    for item in gold:
        answer = answer_fn(item.question)
        verdict = judge.judge(item.question, answer, item.key_facts)
        metrics = score(verdict)
        results.append(AnswerResult(item=item, answer=answer, verdict=verdict, metrics=metrics))

    aggregate = AnswerMetrics(
        faithfulness=_macro_average(results, "faithfulness"),
        relevance=_macro_average(results, "relevance"),
        citation_correctness=_macro_average(results, "citation_correctness"),
    )
    return AnswerReport(per_question=results, aggregate=aggregate)


def format_answer_report(report: AnswerReport, *, worst: int = 5) -> str:
    """Human-readable aggregate + a None-count per metric + worst-by-faithfulness
    questions (mirrors src.eval.runner.format_report's style)."""
    n = len(report.per_question)

    def fmt(v: float | None) -> str:
        return f"{v:.3f}" if v is not None else "n/a"

    def none_count(attr: str) -> int:
        return sum(1 for r in report.per_question if getattr(r.metrics, attr) is None)

    lines = [f"questions: {n}", ""]
    for attr, label in (
        ("faithfulness", "faithfulness"),
        ("relevance", "relevance"),
        ("citation_correctness", "citation_correctness"),
    ):
        agg = fmt(getattr(report.aggregate, attr))
        lines.append(f"{label:22s} {agg}   ({none_count(attr)}/{n} n/a)")

    scored = [r for r in report.per_question if r.metrics.faithfulness is not None]
    scored.sort(key=lambda r: r.metrics.faithfulness)
    worst_items = scored[:worst]
    if worst_items:
        lines += ["", f"worst {len(worst_items)} by faithfulness:"]
        for r in worst_items:
            lines.append(f"  [{r.metrics.faithfulness:.2f}] {r.item.id}: {r.item.question}")
    return "\n".join(lines)

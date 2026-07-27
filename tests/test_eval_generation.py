# tests/test_eval_generation.py
import pytest

from src.eval.config import JudgeConfig
from src.eval.generation import (
    JUDGE_JSON_SCHEMA,
    AnswerGoldItem,
    CitationVerdict,
    ClaimVerdict,
    FactVerdict,
    JudgeVerdict,
    build_judge_prompt,
    load_answer_gold,
    parse_judge_response,
)
from src.query.schema import Source


def _src(n, page_start=10, page_end=10, heading=None):
    return Source(n=n, book_id="zorich_v1", chunk_index=n, page_start=page_start,
                  page_end=page_end, heading_path=heading or [], text=f"body {n}", score=1.0)


def _write(tmp_path, text):
    p = tmp_path / "answers.yaml"
    p.write_text(text, encoding="utf-8")
    return p


def test_load_answer_gold_parses_items(tmp_path):
    p = _write(tmp_path, """
- id: q01
  question: "Что такое модуль непрерывности функции?"
  book_id: zorich_v1
  key_facts:
    - "модуль непрерывности определяется через супремум |f(x)-f(y)| при |x-y|<δ"
    - "функция равномерно непрерывна тогда и только тогда, когда модуль непрерывности стремится к 0 при δ→0"
  note: "A модуль непрерывности"
- id: q02
  question: "What is a metric space?"
  book_id: lebl
  key_facts:
    - "a set with a distance function satisfying non-negativity, symmetry, and the triangle inequality"
""")
    items = load_answer_gold(p)
    assert [i.id for i in items] == ["q01", "q02"]
    assert isinstance(items[0], AnswerGoldItem)
    assert len(items[0].key_facts) == 2
    assert items[0].note == "A модуль непрерывности"
    assert items[1].note is None


def test_load_answer_gold_missing_field_raises_with_id(tmp_path):
    p = _write(tmp_path, """
- id: q01
  question: "no key_facts here"
  book_id: zorich_v1
""")
    with pytest.raises(ValueError, match="q01.*key_facts"):
        load_answer_gold(p)


def test_load_answer_gold_empty_key_facts_raises(tmp_path):
    p = _write(tmp_path, """
- id: q01
  question: "x"
  book_id: zorich_v1
  key_facts: []
""")
    with pytest.raises(ValueError, match="q01.*key_facts"):
        load_answer_gold(p)


def test_parse_judge_response_valid_json():
    raw = (
        '{"claims": [{"text": "a", "supported": true}, {"text": "b", "supported": false}], '
        '"citations": [{"source_id": 1, "supports": true}], '
        '"facts": [{"fact": "f1", "covered": true}, {"fact": "f2", "covered": false}]}'
    )
    v = parse_judge_response(raw)
    assert v.claims == [ClaimVerdict("a", True), ClaimVerdict("b", False)]
    assert v.citations == [CitationVerdict(1, True)]
    assert v.facts == [FactVerdict("f1", True), FactVerdict("f2", False)]


def test_parse_judge_response_broken_json_returns_empty():
    v = parse_judge_response("not json at all")
    assert v == JudgeVerdict(claims=[], citations=[], facts=[])


def test_parse_judge_response_not_object_returns_empty():
    for raw in ("null", "[]", "42"):
        assert parse_judge_response(raw) == JudgeVerdict(claims=[], citations=[], facts=[])


def test_parse_judge_response_missing_keys_returns_empty_lists():
    v = parse_judge_response("{}")
    assert v == JudgeVerdict(claims=[], citations=[], facts=[])


def test_parse_judge_response_skips_malformed_entries():
    raw = (
        '{"claims": [{"text": "a", "supported": true}, {"oops": true}], '
        '"citations": [{"source_id": "not-an-int", "supports": true}, {"source_id": 2, "supports": false}], '
        '"facts": []}'
    )
    v = parse_judge_response(raw)
    assert v.claims == [ClaimVerdict("a", True)]
    assert v.citations == [CitationVerdict(2, False)]
    assert v.facts == []


def test_build_judge_prompt_includes_all_inputs():
    system, user = build_judge_prompt(
        question="Что такое предел?",
        sources=[_src(1, 10, 12, ["Гл.1", "Пределы"]), _src(2)],
        answer_text="Предел — это ...",
        used_source_ids=[1],
        key_facts=["факт A", "факт B"],
    )
    assert isinstance(system, str) and system.strip()
    assert "Что такое предел?" in user
    assert "body 1" in user and "body 2" in user
    assert "[1]" in user and "[2]" in user
    assert "Предел — это ..." in user
    assert "факт A" in user and "факт B" in user
    assert "1" in user  # used_source_ids rendered


def test_build_judge_prompt_handles_empty_facts_and_no_citations():
    system, user = build_judge_prompt(
        question="Q?", sources=[_src(1)], answer_text="A.",
        used_source_ids=[], key_facts=[],
    )
    assert "Q?" in user and "A." in user


def test_judge_json_schema_shape():
    props = JUDGE_JSON_SCHEMA["schema"]["properties"]
    assert set(props) == {"claims", "citations", "facts"}


from src.eval.generation import GenerationJudge, LLMJudge
from src.query.schema import Answer


class _FakeLLM:
    def __init__(self, raw: str):
        self._raw = raw
        self.calls = []

    def complete(self, *, system, user, json_schema=None):
        self.calls.append((system, user, json_schema))
        return self._raw


def test_llm_judge_is_a_generation_judge():
    assert issubclass(LLMJudge, GenerationJudge)


def test_llm_judge_calls_llm_and_parses_result():
    raw = (
        '{"claims": [{"text": "a", "supported": true}], '
        '"citations": [{"source_id": 1, "supports": true}], '
        '"facts": [{"fact": "f1", "covered": true}]}'
    )
    llm = _FakeLLM(raw)
    judge = LLMJudge(llm)
    answer = Answer(
        question="Q?",
        text="A.",
        sources=[_src(1)],
        retrieved=[_src(1), _src(2), _src(3)],
        context=[_src(1), _src(2)],
    )
    verdict = judge.judge("Q?", answer, key_facts=["f1"])
    assert verdict.claims[0].text == "a" and verdict.claims[0].supported is True
    assert verdict.citations[0].source_id == 1
    assert verdict.facts[0].fact == "f1"

    # the prompt was built from Answer.context (what the LLM actually saw,
    # post context-builder) and Answer.sources (cited-only) -> used_source_ids
    # == [1]. Answer.retrieved may use different numbering (pre-context-builder)
    # so it must NOT be the source of the judge's source blocks.
    system, user, schema = llm.calls[0]
    assert "body 1" in user and "body 2" in user  # context, not just cited
    assert "body 3" not in user  # retrieved-only, excluded from context -> not shown
    assert "f1" in user
    assert schema is not None


from src.eval.generation import AnswerMetrics, score


def test_score_computes_ratios():
    v = JudgeVerdict(
        claims=[ClaimVerdict("a", True), ClaimVerdict("b", False)],
        citations=[CitationVerdict(1, True), CitationVerdict(2, True)],
        facts=[FactVerdict("f1", True), FactVerdict("f2", False), FactVerdict("f3", False)],
    )
    m = score(v)
    assert m.faithfulness == 0.5
    assert m.citation_correctness == 1.0
    assert abs(m.relevance - (1 / 3)) < 1e-9


def test_score_returns_none_for_empty_lists():
    m = score(JudgeVerdict(claims=[], citations=[], facts=[]))
    assert m == AnswerMetrics(faithfulness=None, relevance=None, citation_correctness=None)


from src.eval.generation import AnswerReport, AnswerResult, evaluate_answers


class _FakeJudge(GenerationJudge):
    def __init__(self, verdicts: dict[str, JudgeVerdict]):
        self._verdicts = verdicts

    def judge(self, question, answer, key_facts):
        return self._verdicts[question]


def _answer(question, text="A."):
    return Answer(question=question, text=text, sources=[_src(1)], retrieved=[_src(1)])


def test_evaluate_answers_aggregates_across_questions():
    gold = [
        AnswerGoldItem(id="q1", question="Q1?", book_id="b", key_facts=["f1"]),
        AnswerGoldItem(id="q2", question="Q2?", book_id="b", key_facts=["f1"]),
    ]
    verdicts = {
        "Q1?": JudgeVerdict(
            claims=[ClaimVerdict("a", True)],
            citations=[CitationVerdict(1, True)],
            facts=[FactVerdict("f1", True)],
        ),
        "Q2?": JudgeVerdict(claims=[], citations=[], facts=[FactVerdict("f1", False)]),
    }
    judge = _FakeJudge(verdicts)

    def answer_fn(question):
        return _answer(question)

    report = evaluate_answers(answer_fn, gold, judge)
    assert isinstance(report, AnswerReport)
    assert len(report.per_question) == 2
    assert isinstance(report.per_question[0], AnswerResult)
    # faithfulness: only q1 has claims -> aggregate == 1.0 (q2 excluded, not 0)
    assert report.aggregate.faithfulness == 1.0
    # relevance: (1.0 + 0.0) / 2
    assert report.aggregate.relevance == 0.5
    # citation_correctness: only q1 has citations -> 1.0
    assert report.aggregate.citation_correctness == 1.0


def test_evaluate_answers_all_none_gives_none_aggregate():
    gold = [AnswerGoldItem(id="q1", question="Q1?", book_id="b", key_facts=["f1"])]
    judge = _FakeJudge({"Q1?": JudgeVerdict(claims=[], citations=[], facts=[])})
    report = evaluate_answers(lambda q: _answer(q), gold, judge)
    assert report.aggregate == AnswerMetrics(faithfulness=None, relevance=None, citation_correctness=None)


from src.eval.generation import format_answer_report


def test_format_answer_report_smoke():
    gold = [
        AnswerGoldItem(id="q1", question="Q1?", book_id="b", key_facts=["f1"]),
        AnswerGoldItem(id="q2", question="Q2?", book_id="b", key_facts=["f1"]),
    ]
    verdicts = {
        "Q1?": JudgeVerdict(
            claims=[ClaimVerdict("a", True)],
            citations=[CitationVerdict(1, True)],
            facts=[FactVerdict("f1", True)],
        ),
        "Q2?": JudgeVerdict(
            claims=[ClaimVerdict("a", False)],
            citations=[],
            facts=[FactVerdict("f1", False)],
        ),
    }
    report = evaluate_answers(lambda q: _answer(q), gold, _FakeJudge(verdicts))
    text = format_answer_report(report)
    assert "questions: 2" in text
    assert "faithfulness" in text
    assert "relevance" in text
    assert "citation_correctness" in text
    assert "q2" in text  # worst-by-faithfulness question shows up


def test_format_answer_report_handles_all_none():
    gold = [AnswerGoldItem(id="q1", question="Q1?", book_id="b", key_facts=["f1"])]
    report = evaluate_answers(
        lambda q: _answer(q), gold, _FakeJudge({"Q1?": JudgeVerdict([], [], [])}),
    )
    text = format_answer_report(report)
    assert "n/a" in text


def test_public_exports_available_from_package():
    import src.eval as ev

    assert ev.AnswerGoldItem is AnswerGoldItem
    assert ev.load_answer_gold is load_answer_gold
    assert ev.evaluate_answers is evaluate_answers
    assert ev.format_answer_report is format_answer_report
    assert ev.LLMJudge is LLMJudge
    assert ev.JudgeConfig is JudgeConfig

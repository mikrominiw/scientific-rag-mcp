import pytest

from src.eval.gold import load_crosslingual_gold

_ONE_CONCEPT = """
- concept: ivt
  ru_question: "Теорема о промежуточном значении"
  en_question: "Intermediate value theorem"
  ru: {book_id: zorich_v1, pages: [159]}
  en: {book_id: lebl, pages: [98]}
  note: "Теорема 2"
"""


def test_expands_concept_to_four_tagged_units(tmp_path):
    p = tmp_path / "x.yaml"
    p.write_text(_ONE_CONCEPT, encoding="utf-8")
    items = load_crosslingual_gold(p)
    by_cell = {it.cell: it for it in items}
    assert set(by_cell) == {"RU->RU", "RU->EN", "EN->RU", "EN->EN"}
    # cross-lingual RU->EN: russian question, english book/pages
    assert by_cell["RU->EN"].question == "Теорема о промежуточном значении"
    assert by_cell["RU->EN"].book_id == "lebl"
    assert by_cell["RU->EN"].pages == [98]
    assert by_cell["RU->EN"].id == "ivt__ru2en"
    # cross-lingual EN->RU: english question, russian book/pages
    assert by_cell["EN->RU"].question == "Intermediate value theorem"
    assert by_cell["EN->RU"].book_id == "zorich_v1"
    assert by_cell["EN->RU"].pages == [159]


def test_missing_pages_raises_with_concept_name(tmp_path):
    p = tmp_path / "x.yaml"
    p.write_text(
        "- concept: bad\n"
        "  ru_question: q\n"
        "  en_question: q2\n"
        "  ru: {book_id: zorich_v1, pages: []}\n"
        "  en: {book_id: lebl, pages: [1]}\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="bad"):
        load_crosslingual_gold(p)


from src.eval.runner import cell_report  # noqa: E402
from src.eval.schema import EvalReport, GoldItem, QuestionResult  # noqa: E402


def _qr(cell, rank, ks=(1, 5, 10)):
    item = GoldItem(id="x", question="q", book_id="b", pages=[1], cell=cell)
    return QuestionResult(
        item=item,
        first_relevant_rank=rank,
        hits={k: (rank is not None and rank <= k) for k in ks},
        recall={k: 0.0 for k in ks},
    )


def test_cell_report_aggregates_by_cell():
    per_q = [_qr("RU->EN", 1), _qr("RU->EN", None), _qr("EN->EN", 2)]
    rep = EvalReport(ks=(1, 5, 10), hit_at_k={}, mrr=0.0, recall_at_k={}, per_question=per_q)
    out = cell_report(rep)
    assert "RU->EN" in out
    assert "EN->EN" in out
    assert "0.500" in out   # RU->EN hit@1 = 1 of 2

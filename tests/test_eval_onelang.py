import pytest

from src.eval.gold import load_onelang_gold

_ONE = """
- concept: implicit_function
  lang: RU
  book_id: zorich_v1
  pages: [463, 464]
  ru_question: "Сформулируйте теорему о неявной функции."
  en_question: "State the implicit function theorem."
  note: "multivariable; absent from Lebl vol.1"
"""


def test_onelang_expands_to_two_cells(tmp_path):
    p = tmp_path / "x.yaml"
    p.write_text(_ONE, encoding="utf-8")
    items = load_onelang_gold(p)
    by_cell = {it.cell: it for it in items}
    assert set(by_cell) == {"RU->RU", "EN->RU"}
    # cross-lingual unit: English question, Russian-only target
    assert by_cell["EN->RU"].question == "State the implicit function theorem."
    assert by_cell["EN->RU"].book_id == "zorich_v1"
    assert by_cell["EN->RU"].pages == [463, 464]
    # same-language control
    assert by_cell["RU->RU"].id == "implicit_function__ru"


def test_onelang_missing_pages_raises(tmp_path):
    p = tmp_path / "x.yaml"
    p.write_text(
        "- concept: bad\n  lang: EN\n  book_id: lebl\n  pages: []\n"
        "  ru_question: a\n  en_question: b\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="bad"):
        load_onelang_gold(p)

# tests/test_eval_gold.py
import pytest

from src.eval.gold import load_gold


def _write(tmp_path, text):
    p = tmp_path / "gold.yaml"
    p.write_text(text, encoding="utf-8")
    return p


def test_load_gold_parses_items(tmp_path):
    p = _write(tmp_path, """
- id: q1
  question: "Что такое X?"
  book_id: zorich_v1
  pages: [169, 170]
  note: "def"
- id: q2
  question: "What is Y?"
  book_id: zorich_v1
  pages: [42]
""")
    items = load_gold(p)
    assert [i.id for i in items] == ["q1", "q2"]
    assert items[0].pages == [169, 170]
    assert items[0].note == "def"
    assert items[1].note is None


def test_load_gold_missing_field_raises_with_id(tmp_path):
    p = _write(tmp_path, """
- id: q1
  question: "no pages here"
  book_id: zorich_v1
""")
    with pytest.raises(ValueError, match="q1.*pages"):
        load_gold(p)


def test_load_gold_empty_pages_raises(tmp_path):
    p = _write(tmp_path, """
- id: q1
  question: "x"
  book_id: zorich_v1
  pages: []
""")
    with pytest.raises(ValueError, match="q1.*pages"):
        load_gold(p)

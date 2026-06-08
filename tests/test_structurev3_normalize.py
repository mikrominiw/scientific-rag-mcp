import json
from pathlib import Path

from src.parse.engines.structurev3 import normalize_structurev3

RAW = json.loads(
    (Path(__file__).parent / "fixtures" / "sv3_page169.json").read_text(encoding="utf-8")
)


def test_normalize_maps_blocks_and_formula():
    page = normalize_structurev3(RAW["res"], book_id="zorich_t1", page_number=169)

    assert page.page_number == 169
    assert page.book_id == "zorich_t1"
    assert page.engine == "structurev3"

    formula = next(b for b in page.blocks if b.type == "formula")
    assert "f^{\\prime}" in formula.content
    assert len(formula.bbox) == 4

    number = next(b for b in page.blocks if b.type == "number")
    assert number.order is None

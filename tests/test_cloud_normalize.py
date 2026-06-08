import json
from pathlib import Path

from src.parse.engines.cloud_vl import normalize_cloud

RESULT = json.loads(
    (Path(__file__).parent / "fixtures" / "cloud_page169.json").read_text(encoding="utf-8")
)
LPR = RESULT["layoutParsingResults"][0]


def test_normalize_cloud_maps_blocks_and_markdown():
    page = normalize_cloud(LPR, book_id="zorich_t1", page_number=169)
    assert page.engine == "cloud"
    assert page.markdown.strip()
    assert all(len(b.bbox) == 4 for b in page.blocks)

    # The raw fixture really contains cloud-specific labels, and they must be
    # remapped to the canonical vocabulary (not passed through verbatim).
    raw_labels = {b["block_label"] for b in LPR["prunedResult"]["parsing_res_list"]}
    assert "display_formula" in raw_labels  # fixture sanity
    assert not any(b.type in ("display_formula", "inline_formula") for b in page.blocks)
    assert any(b.type == "formula" for b in page.blocks)


def test_normalize_cloud_remaps_inline_formula():
    # inline_formula isn't on the fixture page; cover it with a synthetic result.
    synthetic = {
        "prunedResult": {"parsing_res_list": [
            {"block_label": "inline_formula", "block_content": "$x$",
             "block_order": 1, "block_bbox": [0.0, 0.0, 10.0, 5.0]},
        ]},
        "markdown": {"text": "some markdown"},
    }
    page = normalize_cloud(synthetic, book_id="t", page_number=1)
    assert page.blocks[0].type == "formula"

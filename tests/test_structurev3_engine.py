import json
from pathlib import Path

import pymupdf

from src.parse.cache import Cache
from src.parse.engines.structurev3 import StructureV3Parser

RAW = json.loads(
    (Path(__file__).parent / "fixtures" / "sv3_page169.json").read_text(encoding="utf-8")
)


class _FakeResult:
    def __init__(self, res):
        self._res = res

    def save_to_markdown(self, save_path):
        Path(save_path).mkdir(parents=True, exist_ok=True)
        (Path(save_path) / "page.md").write_text("# fake md", encoding="utf-8")

    def save_to_json(self, save_path):
        Path(save_path).mkdir(parents=True, exist_ok=True)
        (Path(save_path) / "page.json").write_text(
            json.dumps({"res": self._res}, ensure_ascii=False), encoding="utf-8"
        )


class _FakePipeline:
    def predict(self, path):
        return [_FakeResult(RAW["res"])]


def _make_pdf(path, n):
    doc = pymupdf.open()
    for _ in range(n):
        doc.new_page()
    doc.save(path)
    doc.close()


def test_extract_pages_uses_pipeline_and_normalizes(tmp_path, monkeypatch):
    pdf = tmp_path / "doc.pdf"
    _make_pdf(pdf, 2)
    parser = StructureV3Parser(cache=Cache(root=tmp_path / "parsed"))

    # replace the expensive GPU pipeline with a stub
    monkeypatch.setattr(type(parser), "pipeline", property(lambda self: _FakePipeline()))

    pages = parser._extract_pages(pdf, "doc", [1, 2])
    assert [p.page_number for p in pages] == [1, 2]
    assert all(p.engine == "structurev3" for p in pages)
    assert pages[0].markdown == "# fake md"
    assert any(b.type == "formula" for b in pages[0].blocks)
    # temp work dirs must be cleaned up (no unbounded disk growth)
    assert not list((tmp_path / "parsed" / "doc").glob("_sv3_work_*"))

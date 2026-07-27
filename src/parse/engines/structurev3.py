from __future__ import annotations

import json
import logging
import shutil
from pathlib import Path

import pymupdf

from ..base import Parser
from ..schema import Page
from ._common import blocks_from_parsing_res

log = logging.getLogger(__name__)


def normalize_structurev3(res: dict, book_id: str, page_number: int, markdown: str = "") -> Page:
    """Parse a StructureV3 result dict (the value under ``res``) into a Page.

    Expects ``res["parsing_res_list"]``. StructureV3 labels are already canonical,
    so no label remapping is applied.
    """
    return Page(
        book_id=book_id,
        page_number=page_number,
        markdown=markdown,
        blocks=blocks_from_parsing_res(res["parsing_res_list"]),
        engine="structurev3",
    )


class StructureV3Parser(Parser):
    def __init__(self, cache=None):
        super().__init__(cache=cache)
        self._pipeline = None

    @property
    def pipeline(self):
        if self._pipeline is None:
            from paddleocr import PPStructureV3
            self._pipeline = PPStructureV3(
                use_doc_orientation_classify=False, use_doc_unwarping=False
            )
        return self._pipeline

    def _single_page_pdf(self, pdf: Path, page_no: int, dst: Path) -> Path:
        with pymupdf.open(pdf) as src, pymupdf.open() as one:
            one.insert_pdf(src, from_page=page_no - 1, to_page=page_no - 1)
            one.save(dst)
        return dst

    def _extract_pages(self, pdf: Path, book_id: str, page_numbers: list[int],
                        on_progress=None) -> list[Page]:
        out = []
        for page_no in page_numbers:
            workdir = self.cache._dir(book_id) / f"_sv3_work_{page_no:04d}"
            try:
                workdir.mkdir(parents=True, exist_ok=True)
                tmp = workdir / "page.pdf"
                self._single_page_pdf(pdf, page_no, tmp)

                res = list(self.pipeline.predict(str(tmp)))[0]
                res.save_to_markdown(save_path=str(workdir))
                res.save_to_json(save_path=str(workdir))

                raw = json.loads(next(workdir.glob("*.json")).read_text(encoding="utf-8"))
                res_dict = raw.get("res", raw)
                markdown = next(workdir.glob("*.md")).read_text(encoding="utf-8")
                page = normalize_structurev3(res_dict, book_id, page_no, markdown)

                src_imgs = workdir / "imgs"
                if src_imgs.exists():
                    dst_imgs = self.cache.imgs_dir(book_id)
                    dst_imgs.mkdir(parents=True, exist_ok=True)
                    for img in src_imgs.iterdir():
                        shutil.move(str(img), str(dst_imgs / img.name))

                out.append(page)
            except Exception:  # one bad page must not kill the book
                log.warning("StructureV3 failed on %s p%d", book_id, page_no, exc_info=True)
            finally:
                shutil.rmtree(workdir, ignore_errors=True)
        return out

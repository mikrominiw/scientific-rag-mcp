from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import pymupdf
import requests

from ..base import Parser
from ..config import CloudConfig
from ..schema import Page
from ._common import blocks_from_parsing_res

log = logging.getLogger(__name__)
MODEL = "PaddleOCR-VL-1.6"
OPTIONAL_PAYLOAD = {
    "useDocOrientationClassify": False,
    "useDocUnwarping": False,
    "useChartRecognition": False,
}
MAX_PAGES_PER_JOB = 100  # AI Studio ignores pages beyond 100 per file/job


class QuotaExceeded(Exception):
    """Raised when the cloud returns HTTP 429 (daily parsing limit reached)."""

# Map cloud block labels to the canonical vocabulary, which is whatever
# StructureV3 emits (it passes labels through unchanged). Cloud only differs on
# formulas (display_/inline_formula vs StructureV3's "formula"); all other labels
# (figure_title, chart, formula_number, ...) already match, so they pass through.
_LABEL_MAP: dict[str, str] = {
    "display_formula": "formula",
    "inline_formula": "formula",
}


def normalize_cloud(layout_parsing_result: dict, book_id: str, page_number: int) -> Page:
    """Parse a single ``layoutParsingResults[i]`` entry from the cloud VL API.

    Expected keys: ``prunedResult.parsing_res_list`` and ``markdown.text``.
    Raises ``KeyError`` if either is absent — the caller validates the response.
    """
    pruned = layout_parsing_result["prunedResult"]
    markdown = layout_parsing_result["markdown"]["text"]
    return Page(
        book_id=book_id,
        page_number=page_number,
        markdown=markdown,
        blocks=blocks_from_parsing_res(pruned["parsing_res_list"], _LABEL_MAP),
        engine="cloud",
    )


class CloudVLParser(Parser):
    _MAX_POLLS = 240  # 240 * 5s = 20 min ceiling on a single job

    def __init__(self, config: CloudConfig | None = None, cache=None):
        super().__init__(cache=cache)
        self.config = config or CloudConfig.from_env_file()
        self._headers = {"Authorization": f"bearer {self.config.token}"}

    def _sub_pdf(self, pdf: Path, page_numbers: list[int], dst: Path) -> None:
        with pymupdf.open(pdf) as src, pymupdf.open() as out:
            for p in page_numbers:
                out.insert_pdf(src, from_page=p - 1, to_page=p - 1)
            out.save(dst)

    def _submit_job(self, sub_pdf: Path) -> str:
        data = {"model": MODEL, "optionalPayload": json.dumps(OPTIONAL_PAYLOAD)}
        with open(sub_pdf, "rb") as f:
            r = requests.post(self.config.job_url, headers=self._headers, data=data, files={"file": f})
        r.raise_for_status()
        return r.json()["data"]["jobId"]

    def _poll_until_done(self, job_id: str) -> str:
        for _ in range(self._MAX_POLLS):
            r = requests.get(f"{self.config.job_url}/{job_id}", headers=self._headers)
            r.raise_for_status()
            data = r.json()["data"]
            state = data["state"]
            if state == "done":
                return data["resultUrl"]["jsonUrl"]
            if state == "failed":
                raise RuntimeError(f"cloud job failed: {data.get('errorMsg')}")
            time.sleep(5)
        raise RuntimeError(f"cloud job {job_id} did not finish within {self._MAX_POLLS} polls")

    def _download_text(self, url: str) -> str:
        r = requests.get(url)  # CDN result URL; no auth header needed
        r.raise_for_status()
        return r.text

    def _download_images(self, book_id: str, lpr: dict) -> None:
        imgs = self.cache.imgs_dir(book_id)
        for rel_path, img_url in lpr.get("markdown", {}).get("images", {}).items():
            try:  # a bad image must not drop the page's text
                r = requests.get(img_url)
                r.raise_for_status()
                dst = imgs.parent / rel_path
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(r.content)
            except Exception:
                log.warning("Failed to download image %s for %s", rel_path, book_id, exc_info=True)

    def _extract_chunk(self, pdf: Path, book_id: str, page_numbers: list[int]) -> list[Page]:
        """Process one chunk of pages (<=MAX_PAGES_PER_JOB) as a single cloud job."""
        sub = self.cache._dir(book_id) / "_cloud_tmp_sub.pdf"
        try:
            sub.parent.mkdir(parents=True, exist_ok=True)
            self._sub_pdf(pdf, page_numbers, sub)
            job_id = self._submit_job(sub)
            jsonl = self._download_text(self._poll_until_done(job_id))
        except requests.HTTPError as e:
            if e.response is not None and e.response.status_code == 429:
                raise QuotaExceeded() from e
            log.warning("Cloud job failed for %s %s", book_id, page_numbers, exc_info=True)
            return []
        except Exception:
            log.warning("Cloud job failed for %s %s", book_id, page_numbers, exc_info=True)
            return []
        finally:
            sub.unlink(missing_ok=True)

        # The cloud may pack all pages into ONE JSONL line: each line's
        # `layoutParsingResults` holds one entry per page. Flatten across lines
        # so we get exactly one entry per page, in sub-PDF order.
        page_results = []
        for line in jsonl.strip().splitlines():
            if not line.strip():
                continue
            try:
                page_results.extend(json.loads(line)["result"]["layoutParsingResults"])
            except Exception:
                log.warning("Failed to parse cloud JSONL line for %s", book_id, exc_info=True)

        if len(page_results) != len(page_numbers):
            # misaligned counts would misattribute page numbers -> drop the whole
            # batch (uncached pages are retried on the next run).
            log.warning(
                "Cloud returned %d page-results for %d pages (%s %s); dropping batch",
                len(page_results), len(page_numbers), book_id, page_numbers,
            )
            return []

        results = []
        # page_results are in sub-PDF order -> zip with the requested page_numbers
        for page_no, lpr in zip(page_numbers, page_results):
            try:  # one bad page must not kill the batch
                self._download_images(book_id, lpr)
                results.append(normalize_cloud(lpr, book_id, page_no))
            except Exception:
                log.warning("Failed to parse cloud result for %s p%d", book_id, page_no, exc_info=True)
        return results

    def _extract_pages(self, pdf: Path, book_id: str, page_numbers: list[int],
                        on_progress=None) -> list[Page]:
        if not page_numbers:
            return []
        results = []
        for i in range(0, len(page_numbers), MAX_PAGES_PER_JOB):
            chunk = page_numbers[i:i + MAX_PAGES_PER_JOB]
            try:
                results.extend(self._extract_chunk(pdf, book_id, chunk))
            except QuotaExceeded:
                log.warning(
                    "Cloud daily quota reached (HTTP 429); stopping after %d pages. "
                    "Re-run later to resume.", len(results),
                )
                break
            if on_progress:
                on_progress(len(results), len(page_numbers))
        return results

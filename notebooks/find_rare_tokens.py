# notebooks/find_rare_tokens.py
"""Offline candidate surfacing for gold curation (no Qdrant, no LLM).
- Lexical (E): tokens with document-frequency == 1 across the WHOLE chunk corpus
  (rare token -> exactly one chunk -> one page). This is sparse's home turf.
- Markers (A/B): chunks carrying theorem/definition markers or formula/table block
  types, as raw material for named-concept and formula questions.
Reads the chunk cache (data/chunks/<book>/), writes candidate lists to
data/eval_candidates/ (gitignored) for manual curation.
Run: uv run --no-sync python notebooks/find_rare_tokens.py
"""
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from src.chunk import load_chunks  # noqa: E402

BOOKS = ["zorich_v1", "zorich_v2", "lebl"]
OUT = ROOT / "data" / "eval_candidates"
OUT.mkdir(parents=True, exist_ok=True)

# Separate alphabets: a token is a run of >=4 chars of one script (lowercased).
TOKEN_RE = re.compile(r"[а-яё]{4,}|[a-z]{4,}")
THEOREM_RE = re.compile(r"\b(теорема|определение|лемма|theorem|definition|lemma)\b",
                        re.IGNORECASE)

# Noise filters for the lexical (E) candidates: strip math/LaTeX/table markup so
# df is computed over PROSE only (removes \commands, $...$ OCR garble, <td> tags),
# and drop index/TOC pages (dense with page numbers) which inflate df==1 with names.
_MATH_RE = re.compile(r"\$\$.*?\$\$|\$.*?\$", re.DOTALL)
_CMD_RE = re.compile(r"\\[a-zA-Z]+")
_TAG_RE = re.compile(r"<[^>]+>")
_NUM_RE = re.compile(r"\d+")


def _prose(text: str) -> str:
    t = _MATH_RE.sub(" ", text)
    t = _CMD_RE.sub(" ", t)
    t = _TAG_RE.sub(" ", t)
    return t


def _is_index_like(prose: str) -> bool:
    """Name-index / table-of-contents page: in PROSE (math already stripped) the
    fraction of standalone numbers (page refs) is high relative to words. Content
    math chunks keep their numbers inside formulas, which _prose() removes, so they
    stay low; index/TOC pages list 'Name 350, 380' and score high."""
    words = len(TOKEN_RE.findall(prose.lower()))
    nums = len(_NUM_RE.findall(prose))
    total = words + nums
    return total >= 12 and nums / total >= 0.4


def _snippet(text: str, token: str, width: int = 50) -> str:
    i = text.lower().find(token)
    if i < 0:
        return text[:width].replace("\n", " ")
    a, b = max(0, i - width), min(len(text), i + len(token) + width)
    return text[a:b].replace("\n", " ")


def main():
    # flat list of all chunks across books (global index == position)
    chunks = []
    for book in BOOKS:
        loaded = load_chunks(book)
        print(f"{book}: {len(loaded)} chunks")
        chunks.extend(loaded)
    print(f"total: {len(chunks)} chunks")

    # document-frequency over PROSE of non-index chunks (noise-filtered)
    df = defaultdict(set)  # token -> set of global chunk index
    skipped_index = 0
    for gi, ch in enumerate(chunks):
        prose = _prose(ch.text)
        if _is_index_like(prose):
            skipped_index += 1
            continue
        for tok in set(TOKEN_RE.findall(prose.lower())):
            df[tok].add(gi)
    print(f"skipped {skipped_index} index/TOC-like chunks for lexical df")

    rare = sorted((tok for tok, s in df.items() if len(s) == 1))
    lines = [f"# lexical candidates: df==1 tokens ({len(rare)})", ""]
    for tok in rare:
        gi = next(iter(df[tok]))
        ch = chunks[gi]
        page = (f"{ch.page_start}" if ch.page_start == ch.page_end
                else f"{ch.page_start}-{ch.page_end}")
        lines.append(f"{tok}\t{ch.book_id}\tp.{page}\t{_snippet(ch.text, tok)}")
    (OUT / "rare_tokens.txt").write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {len(rare)} rare-token candidates -> {OUT / 'rare_tokens.txt'}")

    # marker candidates (A/B raw material)
    mlines = ["# theorem/definition + formula/table candidates", ""]
    for ch in chunks:
        is_marker = bool(THEOREM_RE.search(ch.text))
        is_atomic = any(t in ("formula", "table") for t in ch.block_types)
        if not (is_marker or is_atomic):
            continue
        page = (f"{ch.page_start}" if ch.page_start == ch.page_end
                else f"{ch.page_start}-{ch.page_end}")
        kind = ("M" if is_marker else "") + ("F" if is_atomic else "")
        mlines.append(f"[{kind}] {ch.book_id}\tp.{page}\t{ch.text[:120].strip()}")
    (OUT / "markers.txt").write_text("\n".join(mlines), encoding="utf-8")
    print(f"wrote {len(mlines) - 2} marker/formula candidates -> {OUT / 'markers.txt'}")


if __name__ == "__main__":
    main()

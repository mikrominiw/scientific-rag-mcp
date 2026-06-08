# src/eval/runner.py
from __future__ import annotations

from .metrics import (
    first_relevant_rank,
    hit_at_k,
    recall_at_k,
    reciprocal_rank,
    source_pages,
)
from .schema import EvalReport, GoldItem, QuestionResult


def evaluate(retriever, gold: list[GoldItem], *, ks=(1, 3, 5, 10),
             filter_book: bool = True) -> EvalReport:
    """Run each gold question through ``retriever`` (LLM never called) and score
    page-level hit@k / MRR / recall@k. ``retriever`` is any object with
    ``search(question, *, top_k, book_id=None) -> list[Source]``. With
    ``filter_book=False`` the search is not scoped to the gold book (cross-book:
    other books act as distractors); a retrieved chunk only counts as relevant if
    it is from the gold book AND its pages overlap the gold pages."""
    top_k = max(ks)
    results: list[QuestionResult] = []
    for item in gold:
        book_arg = item.book_id if filter_book else None
        sources = retriever.search(item.question, top_k=top_k, book_id=book_arg)
        ranked = [
            source_pages(s.page_start, s.page_end) if s.book_id == item.book_id else set()
            for s in sources
        ]
        gold_pages = set(item.pages)
        rank = first_relevant_rank(ranked, gold_pages)
        results.append(QuestionResult(
            item=item,
            first_relevant_rank=rank,
            hits={k: hit_at_k(rank, k) for k in ks},
            recall={k: recall_at_k(ranked, gold_pages, k) for k in ks},
        ))

    n = len(results) or 1
    hit = {k: sum(r.hits[k] for r in results) / n for k in ks}
    rec = {k: sum(r.recall[k] for r in results) / n for k in ks}
    mrr = sum(reciprocal_rank(r.first_relevant_rank) for r in results) / n
    return EvalReport(ks=tuple(ks), hit_at_k=hit, mrr=mrr,
                      recall_at_k=rec, per_question=results)


def format_report(report: EvalReport, *, worst: int = 5) -> str:
    """Human-readable aggregate table + the worst questions (misses first)."""
    lines = [f"questions: {len(report.per_question)}", "", "k     hit@k   recall@k"]
    for k in report.ks:
        lines.append(f"{k:<5} {report.hit_at_k[k]:.3f}   {report.recall_at_k[k]:.3f}")
    lines += ["", f"MRR: {report.mrr:.3f}"]

    misses = [r for r in report.per_question if r.first_relevant_rank is None]
    ranked = sorted(
        (r for r in report.per_question if r.first_relevant_rank is not None),
        key=lambda r: -r.first_relevant_rank,
    )
    worst_items = (misses + ranked)[:worst]
    if worst_items:
        lines += ["", f"worst {len(worst_items)}:"]
        for r in worst_items:
            tag = "MISS" if r.first_relevant_rank is None else f"rank {r.first_relevant_rank}"
            lines.append(f"  [{tag}] {r.item.id}: {r.item.question}")
    return "\n".join(lines)


def cell_report(report: EvalReport) -> str:
    """Aggregate per-question results by their ``cell`` tag (cross-lingual eval):
    one row per cell with hit@k / MRR."""
    from collections import defaultdict

    groups: dict = defaultdict(list)
    for r in report.per_question:
        groups[r.item.cell].append(r)

    ks = report.ks
    lines = ["cell      n     " + "  ".join(f"hit@{k}" for k in ks) + "    MRR"]
    for cell in sorted(groups, key=lambda c: (c is None, str(c))):
        rs = groups[cell]
        n = len(rs)
        hits = "  ".join(f"{sum(r.hits[k] for r in rs) / n:.3f}" for k in ks)
        mrr = sum(reciprocal_rank(r.first_relevant_rank) for r in rs) / n
        lines.append(f"{str(cell):8s} {n:3d}   {hits}   {mrr:.3f}")
    return "\n".join(lines)

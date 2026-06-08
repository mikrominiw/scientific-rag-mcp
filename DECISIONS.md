# Decisions

Every retrieval choice here was made by **measurement**, not intuition: `src/eval/`
scores page-level `hit@k` / `MRR` / `recall@k` on a curated gold set, and the weakest
link by the numbers is what gets changed next.

**Caveat:** the gold sets are small (tens of questions — 100 monolingual across 3 books,
17 cross-lingual concepts × 4 cells). Numbers are directional, not statistically tight.
That's stated up front and treated as a known limitation.

---

### 1. Vision PDF parsing — there is no "light text path"

**Context.** The corpus is math textbooks; the copyable text layer of a PDF does not
encode formula structure at all, even for born-digital files.

**What we measured / observed.** A plain text-extraction path (PyMuPDF) loses every
formula's structure. Comparing vision engines on sample pages: cloud PaddleOCR-VL
recovers small-caps, punctuation, and formulas→LaTeX; local PP-StructureV3 is a usable
offline fallback.

**Decision.** Vision parsing is mandatory. Cloud PaddleOCR-VL is primary, local
PP-StructureV3 is the offline fallback — both behind one `parse(pdf, engine) -> Page[]`
interface.

### 2. Vector store — Qdrant, not Chroma

**Context.** BGE-M3 produces both dense and sparse vectors; hybrid (dense+sparse) fusion
is the goal.

**What we measured / observed.** Chroma is effectively dense-only; BGE-M3's native sparse
vectors don't fit it. Qdrant supports named dense+sparse vectors with server-side RRF.

**Decision.** Qdrant. (pgvector remains a future option behind the same `VectorStore`
interface.)

### 3. Retrieval pool — keep hybrid, reject dense-only

**Context.** A single-book test had suggested a dense-only candidate pool might match
hybrid. We expanded the gold (100 questions, 3 books, cross-book) with a dedicated
**lexical-lookup** category (rare exact terms — sparse's home turf).

**What we measured.** On the lexical category, the dense-only pool regressed badly:
`hit@10` 0.92 → 0.69, `MRR` 0.64 → 0.46 (rare terms drop out of the pool entirely without
sparse; a reranker can't recover what was never retrieved). Dense-only was also slightly
worse on Russian overall.

**Decision.** Keep the hybrid pool — **sparse stays**. The earlier single-book result was
an artifact of a gold set that didn't stress lexical recall.

### 4. Reranker — cross-encoder over ColBERT

**Context.** With the pool fixed, which reranker over the top-N? Cross-encoder
(`bge-reranker-v2-m3`) vs ColBERT late-interaction (BGE-M3 MaxSim), head-to-head on the
same hybrid pool.

**What we measured.** The cross-encoder beat ColBERT on `MRR`/`hit` on nearly every slice,
including the key lexical category (LEX `MRR` 0.865 vs 0.726, `hit@5` 1.000 vs 0.923).

**Decision.** Keep the cross-encoder reranker. The ColBERT implementation
(`embed_colbert` + `ColBERTReranker`) stays in the codebase as a building block but is not
wired into the default path.

### 5. Cross-lingual RU→EN ≈ 0 — it's crowding, not sparse

**Context.** The Russian→English cross-lingual cell scored ~0 `hit@10`. Before building a
"script-aware fusion" to fix it, we diagnosed *why* with a 2×2 (pool × search scope).

**What we measured.** Restricting the search to the target (English) book lifts RU→EN
`hit@10` from **0.00 → 0.71**. So BGE-M3 *can* match a Russian query to English text (no
embedding ceiling); the failure is **crowding** — in a cross-book search the same concept's
Russian source buries the English one. dense-vs-hybrid cross-book (0.06 vs 0.00) showed
sparse drag is negligible — not the cause.

**Decision.** Dropped script-aware fusion (it targeted the wrong cause). The right lever is
**book-aware routing**, exposed as `search(book_id=...)` — an agent retrieves the English
source by targeting that book. Cross-lingual synthesis lives at the (future) agent layer.

### 6. Expose retrieval over MCP — no generation

**Context.** The retrieval stack is frozen and measured; the next layer is an agent.

**Decision.** Expose `search` and `list_books` as MCP tools (FastMCP, streamable HTTP);
the consumer/agent composes the answer from the returned fragments. `book_id` is the
cross-lingual routing lever from decision #5. Generation is intentionally *not* exposed.

---

## Roadmap

- **B — model serving as a network service.** OpenAI `/v1/embeddings` returns dense only,
  which would lose the sparse half of the measured hybrid win. So: `Embedder`/`Reranker`
  implementations over Infinity/TEI (BGE-M3 with sparse + rerank), with a dense-only
  OpenAI/LM-Studio fallback. Re-measure via `src/eval/`.
- **C — client-driven ingestion.** Async job API (`submit_document` → `job_id`,
  `get_status`) + background worker over the resumable parse→chunk→index pipeline
  (cloud OCR is slow/quota-bound, so synchronous upload is impossible).
- **Agent layer over MCP** — query decomposition, multi-step search, cross-source synthesis
  (cross-lingual via book-aware `search`), context-sufficiency checks.

# Decisions

Every choice here was made by **measurement**, not intuition: `src/eval/` scores
page-level `hit@k` / `MRR` / `recall@k` for retrieval and, separately, an LLM-judge
harness scores end-to-end answer quality (faithfulness / relevance / citation
correctness). The weakest link by the numbers is what gets changed next.

**Caveat:** the gold sets are small (tens of questions — 100 monolingual across 3
books, 17 cross-lingual concepts × 4 cells, 24 generation-quality questions).
Numbers are directional, not statistically tight. That's stated up front and
treated as a known limitation throughout.

![Six panels: reranker uplift hit@5 0.76→0.85; hybrid vs dense-only pool hit@10 0.92 vs 0.69; cross-encoder vs ColBERT MRR 0.86 vs 0.73; context budget faithfulness 0.96→0.99; agent vs single-shot relevance 0.62→1.00; OpenRouter vs GigaChat faithfulness 0.99 vs 0.82](assets/measured-decisions.png)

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

### 3. Reranker — a measured uplift, then cross-encoder over ColBERT

**Context.** Does a second-stage reranker over the hybrid top-N actually pay for its
latency? And if so, which one?

**What we measured.** Adding a cross-encoder reranker (`bge-reranker-v2-m3`,
`fetch_k=50`) over the single-book baseline: `hit@5` 0.761 → 0.848, `MRR` 0.619 → 0.693,
cross-lingual `hit@1` improves ×2.3. Later, head-to-head against ColBERT
late-interaction (BGE-M3 MaxSim) on the same hybrid pool: the cross-encoder won on
`MRR`/`hit` on nearly every slice, including the key lexical-lookup category
(`MRR` 0.865 vs 0.726, `hit@5` 1.000 vs 0.923).

**Decision.** Keep the cross-encoder reranker. The ColBERT implementation
(`embed_colbert` + `ColBERTReranker`) stays in the codebase as a working, tested
building block but isn't wired into the default path.

### 4. Retrieval pool — keep hybrid, reject dense-only

**Context.** A single-book test had suggested a dense-only candidate pool might match
hybrid. We expanded the gold (100 questions, 3 books, cross-book) with a dedicated
**lexical-lookup** category (rare exact terms — sparse's home turf) before trusting
that result.

**What we measured.** On the lexical category, the dense-only pool regressed badly:
`hit@10` 0.92 → 0.69, `MRR` 0.64 → 0.46 (rare terms drop out of the pool entirely without
sparse; a reranker can't recover what was never retrieved). Dense-only was also slightly
worse on Russian overall.

**Decision.** Keep the hybrid pool — **sparse stays**. The earlier single-book result was
an artifact of a gold set that didn't stress lexical recall.

### 5. Cross-lingual RU→EN ≈ 0 — it's crowding, not sparse, not a dense ceiling

This is the deepest technical dig in the project — see **"Diagnosing the RU→EN gap"**
below for the full walkthrough. Short version:

**Context.** The Russian→English cross-lingual cell scored ~0 `hit@10` cross-book.
Before building a "script-aware fusion" to fix it, we diagnosed *why* with a 2×2
(pool × search scope) experiment.

**What we measured.** Restricting the search to the target (English) book lifts RU→EN
`hit@10` from **0.00 → 0.71**. So BGE-M3 *can* match a Russian query to English text (no
embedding ceiling); the failure is **crowding** — in a cross-book search the same
concept's Russian source buries the English one. dense-vs-hybrid cross-book (0.06 vs
0.00) showed sparse drag is negligible — not the cause either.

**Decision.** Dropped "script-aware fusion" (it would have targeted the wrong cause).
The right lever is **book-aware routing**, exposed as `search(book_id=...)` — a caller
retrieves the English source by targeting that book. This became the reason MCP takes
a `book_id` parameter at all, and the reason the agent layer routes sub-searches per
book instead of always searching the whole index.

### 6. Context optimization — a token budget that costs less and scores higher

**Context.** Feeding the full reranked top-k straight to the LLM is simple but
expensive in tokens, and "lost-in-the-middle" effects can bury relevant context in a
long prompt.

**What we measured.** A `ContextBuilder` (dedup/merge adjacent same-book chunks →
sort by score → cut to a token budget → U-shape reorder so high-value chunks sit at
the edges, not the middle) at `budget=2000` vs. no optimization, on 36 questions:
`faithfulness` 0.964 → **0.987**, `citation_correctness` 0.939 → **0.951**, average
context tokens per question 3713 → **1703** (roughly half). A `budget=4000` run
scored *worse* than no optimization on every metric — a reminder that a single
under-powered run can point the wrong way; `budget=2000` was corroborated by a second
pass before being trusted.

**Decision.** `budget=2000`, on by default (`CONTEXT_ENABLED=true`). Relevance dipped
slightly (0.792 → 0.667) in the same run — flagged as unresolved noise-vs-signal, not
swept under the rug.

### 7. LLM provider — OpenRouter default, GigaChat as a measured fallback

**Context.** Could a second LLM provider (GigaChat, no enforced JSON schema, only
`json_object` mode) sit behind the same `LLMClient` interface without degrading
quality?

**What we measured.** Same gold set (24 questions) and judge, generator swapped:
GigaChat vs. the OpenRouter default —
`faithfulness` 0.817 vs 0.987, `relevance` 0.792 vs 0.917, `citation_correctness`
0.684 vs 0.976. Citation correctness dropped the most, consistent with the lack of an
enforced output schema rather than weaker language understanding.

**Decision.** OpenRouter stays the default; GigaChat remains a working, measured
fallback provider (`LLM_PROVIDER=gigachat`), not a silent regression risk — the gap is
documented, not hidden.

### 8. Agent layer over MCP — measured, not assumed, to help

**Context.** A LangGraph agent (multi-round tool-calling search, book-routed
comparisons) adds latency and complexity. Does it actually answer better than the
single-shot `answer()` baseline on questions that need it?

**What we measured.** On a 12-question multi-hop/cross-book gold set, the agent beat
the baseline on all three generation metrics, most sharply on relevance
(**0.625 → 1.000**).

**Decision.** Ship the agent as an additional path (`run_agent()`/`/answer/agentic`),
not a replacement for the single-shot `answer()` — multi-hop questions benefit,
simple lookups don't need the extra round trips.

### 9. GPU concurrency — three real bugs, found by actually running the measurement

**Context.** Wiring up observability (Langfuse tracing) meant, for the first time,
running `answer()` and `run_agent()` under real concurrent load to produce a
latency/token report. All three of the following were *found*, not anticipated, by
that one script actually failing.

**What broke, in order:**
1. **Agent retry reliability.** The agent's tool-calling `ChatOpenAI` client wasn't
   wrapped in the same retry/backoff logic as the rest of the project — a sustained
   429 from a free-tier model exhausted its default `max_retries=2` almost instantly
   and crashed the whole report run.
2. **Thread-safety of lazy singletons.** Speeding the report up with a thread pool
   (most of the wall-clock time is waiting on network, not GPU) exposed that the
   default retriever, embedder, and reranker were all unguarded lazy singletons —
   concurrent first calls built multiple full model copies on one GPU at once and
   segfaulted the process. Fixed with double-checked locking, plus a shared
   `GPU_LOCK` around every embedder/reranker forward pass — a per-instance lock alone
   still let the embedder and reranker run concurrently against each other.
3. **Cross-process GPU contention.** Even single-threaded, running the report's own
   process alongside the already-running MCP server — each with its own BGE-M3 +
   reranker copy — periodically segfaulted one of the two processes on a 6GB card.

**Decision.** The three fixes (retry wrapping, in-process locking, explicit GPU memory
release before switching phases) stay in the code — they matter for any future
multi-threaded server, not just this report. In-process concurrency for the report
itself was reverted to sequential once the segfaults persisted regardless (likely a
CUDA-context conflict across threads specific to this GPU/driver/torch+paddle
combination, not an application-level race). This is also the practical argument
*for* `src/embed_service/` (decision #10) — one GPU-resident model process instead of
every consumer loading its own copy.

### 10. Embedding as a network service — a ready server was tried and rejected first

**Context.** Multiple processes (MCP server, HTTP serving app, background ingestion
worker) each loading their own BGE-M3 + reranker copy is exactly the GPU-contention
problem from decision #9. The obvious fix is one model-serving process, called over
HTTP.

**What we measured/checked.** Infinity and TEI (Text Embeddings Inference) were the
default choices — both rejected after checking, not assumed to work: current Infinity
doesn't return BGE-M3's sparse output through `/embeddings` (open upstream issue), and
TEI only supports sparse for separate SPLADE-style models, not the hybrid sparse
already measured and kept (decision #4). Neither preserves the exact signal this
project decided to keep.

**Decision.** A small first-party FastAPI service (`src/embed_service/`) wrapping the
*same* `BGEM3Embedder`/`BGEReranker` classes already in the codebase, behind
`NetworkEmbedder`/`NetworkReranker` implementations of the existing `Embedder`/
`Reranker` interfaces — `EMBED_SERVICE_ENABLED` toggles between local and network
without any caller code changing. A parity check (`notebooks/embed_service_parity_check.py`)
confirms local and network retrieval produce identical results before trusting the
switch.

### 11. Async client ingestion — a job API, not a blocking upload

**Context.** Parsing a large book through the cloud OCR engine can take minutes and
is subject to a daily quota; a synchronous "upload and wait" HTTP endpoint would
either time out or hold a connection open for the entire pipeline.

**Decision.** `POST /ingest` returns a `job_id` immediately (202); a single background
worker thread runs the 4-stage pipeline (parse → chunk → index) strictly one job at a
time — sequential by design, for the same GPU-contention reason as decision #9/#10 —
and `GET /ingest/{job_id}` polls status/progress. A parse that returns fewer pages
than the PDF has (silent partial failure inside the parser, e.g. quota exhausted
mid-book) is turned into a hard job failure rather than indexing an incomplete book;
the client just re-submits the same file later and the disk cache makes the retry
cheap.

### 12. Expose retrieval over MCP — no generation

**Context.** The retrieval stack is measured and stable; the natural next layer is an
agent, not more retrieval tuning.

**Decision.** Expose `search` and `list_books` as MCP tools (FastMCP, streamable HTTP);
the consumer/agent composes the answer from the returned fragments. `book_id` is the
cross-lingual routing lever from decision #5. Generation is intentionally *not*
exposed over MCP — that's `src/serve/`'s job for HTTP clients, and the agent's job for
tool-calling LLM clients.

---

## Diagnosing the RU→EN gap

The cross-lingual concept gold set (17 concepts, 4 direction-cells each) showed
`RU→EN hit@10 ≈ 0` in a cross-book search — the worst result in the whole eval suite,
and the one with the least obvious cause. Three candidate explanations were on the
table before writing any fix:

- **(a)** sparse retrieval drags in Russian lexical noise that crowds out the English
  match,
- **(b)** the correct English chunk is in the index and retrievable, but gets buried
  by a same-language competitor once every book is searched together,
- **(c)** BGE-M3's dense embedding space simply has a ceiling on cross-script
  matching for this domain.

A single before/after number can't distinguish these — they'd all produce the same
symptom. So the diagnostic was a **2×2**: pool (hybrid vs. dense-only) × search scope
(the whole index vs. `filter_book=True`, scoped only to the target English book),
holding the reranker out entirely (a reranker can't fix what never made the pool, so
it would have masked the diagnosis).

![RU→EN hit@10 across pool × scope: 0.00/0.06 cross-book, 0.71/0.71 target-filtered](assets/crosslingual-crowding.png)

Reading the four numbers rules two hypotheses out directly:

- **Scoping to the target book alone lifts RU→EN `hit@10` from 0.00 to 0.71** — so
  there's no embedding ceiling (rules out **c**): BGE-M3 matches the Russian query to
  the English text just fine once the Russian competitor is removed from the pool.
- **dense-only vs. hybrid in the cross-book condition (0.06 vs 0.00) is a small gap**,
  not the ~0.7 swing scoping produces — sparse retrieval is a minor contributor at
  most, not the dominant cause (rules out **a**).

What's left is **(b): crowding.** In a cross-book search, the same concept's Russian
source (present in the much larger Russian corpus) systematically outranks the
correct English source — not because the English chunk scores badly, but because a
same-language, same-concept competitor scores better and fills the top-k first. For a
*single* correct answer this is often fine — the Russian source is a legitimate
answer to a Russian question — but it's a real failure the moment the goal is
specifically the English source (comparing two textbooks' treatments of a concept, for
instance).

The fix that would have addressed the wrong cause — "script-aware fusion" reweighting
sparse contributions by detected query script — was dropped once crowding was
confirmed; it targets **(a)**, which the same 2×2 showed contributes almost nothing
here. The lever that actually matches **(b)** is **routing**, not re-weighting:
`search(book_id=...)` lets a caller scope a sub-search to one book exactly the way
the diagnostic did, and is why the MCP tool and the agent's book-routed comparisons
are built the way they are (decision #5, #8) — cross-lingual synthesis is a retrieval
*routing* problem, solved at the agent layer, not a retrieval *scoring* problem to be
solved inside one search call.

---

## Roadmap

All originally planned increments are done: MCP retrieval, the LangGraph agent layer,
LLM-call reliability, a second LLM provider (GigaChat), context optimization,
self-hosted observability (Langfuse), the HTTP serving API, a network embed/rerank
service, and async client-driven ingestion. GraphRAG was considered and explicitly
**not** pursued — the measured cross-lingual and lexical-recall problems this project
actually hit (decisions #4, #5) are retrieval-routing and pool-composition problems,
not graph-structure problems, so a graph index wouldn't have addressed them.

# Architecture

MMWRAG is a retrieval-augmented system over scientific literature (textbooks/papers)
in a **mixed Russian + English** corpus. It is built as two decoupled core phases
behind swappable interfaces, with an agent layer, an HTTP serving API, and
observability wrapped around them — and a measurement harness that drives every
retrieval choice.

## Two core phases, plus agent/serving on top

```
INDEXING (offline, once per book — sync or async via a client-uploaded PDF)
  PDF ──parse(engine)──> Page[] ──chunk_pages──> Chunk[] ──BGE-M3 (dense+sparse)──> Qdrant

QUERY (per question)
  question ──HybridRetriever (dense+sparse, RRF)──────────> top-N candidates
           ──RerankingRetriever (cross-encoder bge-reranker-v2-m3)──> top-k Source[]
           ──ContextBuilder (dedup, token budget, U-shape reorder)──> LLM ──> Answer{text, citations}

MCP (over query, no generation)
  client ──/mcp──> search(query, top_k, book_id) ──> fragments {book_id, pages, text, score}
                   list_books()                  ──> indexed books + language

AGENT (LangGraph, over MCP)
  question ──tool-calling loop (search/list_books, multi-round, book-routed)──> synthesize ──> Answer

HTTP SERVING (src/serve/) — external clients, not the LLM
  POST /answer, /answer/agentic  ──SSE per pipeline stage──> Answer
  POST /ingest, GET /ingest/{job_id}  ──background worker──> job status polling
  GET /healthz, /readyz, /metrics
```

Indexing is idempotent and resumable (deterministic chunk ids; cached parse/chunk
output keyed by `book_id/page_NNNN`), so it parallelizes and re-runs cheaply. The
query path never mutates the index. The MCP layer sits on top of the query path and
**does not generate answers** — it returns context; the consumer (a plain client, or
the agent) composes the response.

## Swappable interfaces

Each stage is an abstract interface with a concrete implementation, so engines and
storage are replaceable details:

| Interface | Contract | Implementation(s) | Why swappable |
|---|---|---|---|
| `Parser` | `parse(pdf, engine, on_progress) -> Page[]` | cloud PaddleOCR-VL (primary), local PP-StructureV3 (offline fallback) | vision parsing is required for formulas; engine is a detail |
| `Embedder` | `embed_texts()`, `embed_colbert()` | `BGEM3Embedder` (local), `NetworkEmbedder` (calls `src/embed_service/`) | move embedding off the serving process's GPU without changing callers |
| `VectorStore` | `upsert()`, `search()`, `count()` | `QdrantStore` (named dense+sparse, server-side RRF) | pgvector/others behind the same interface |
| `Retriever` | `search(question, top_k, book_id) -> Source[]` | `HybridRetriever`, `RerankingRetriever` (decorator) | reranking is opt-in composition |
| `Reranker` | `score(query, passages) -> float[]` | `BGEReranker` (cross-encoder), `ColBERTReranker` (late-interaction), `NetworkReranker` | head-to-head comparable; also network-swappable |
| `LLMClient` | `complete(system, user, json_schema) -> str` | `OpenAICompatibleClient` (OpenRouter, GigaChat via the same class, different config) | swap generation provider without touching prompts |

## Package layout (`src/`)

- `parse/` — vision PDF → `Page{book_id, page_number, markdown, blocks, engine}`; cloud + local engines, idempotent cache, `on_progress` callback for async ingestion.
- `chunk/` — structure-aware recursive packing of blocks into ~512-token `Chunk`s; page spans preserved for citations.
- `index/` — `Embedder` (BGE-M3 dense+sparse+colbert, or network) + `VectorStore` (Qdrant); deterministic point ids; a shared `GPU_LOCK` serializes embedder/reranker forward passes on one process (see DECISIONS.md's GPU-concurrency note).
- `query/` — `HybridRetriever` + `RerankingRetriever` + `ContextBuilder` (token-budget context optimization); `answer()` composes an LLM answer with citations; `LLMClient`/`RetryingLLMClient` (timeout + exponential backoff) behind one interface for both OpenRouter and GigaChat.
- `mcp/` — MCP server exposing `search`/`list_books`; pure core (`service.py`, `books.py`) vs thin FastMCP `server.py`.
- `agent/` — LangGraph agent: multi-round tool-calling search over the MCP tools, book-routed cross-book comparisons, a separate synthesis step producing the same `Answer` shape as `answer()`.
- `serve/` — FastAPI HTTP API for non-LLM clients: SSE-streamed `/answer` and `/answer/agentic`, async `/ingest` + `/ingest/{job_id}`, health/readiness/Prometheus metrics.
- `ingest/` — the async ingestion job: `Job`/`JobStore` (in-memory), a single sequential background worker, and the 4-stage pipeline it runs (parse → chunk → index) per uploaded PDF.
- `embed_service/` — a thin FastAPI wrapper exposing the same BGE-M3 embedder + cross-encoder reranker over HTTP, so `serve`, `mcp`, and `ingest` don't each load their own model copy onto one GPU.
- `observability/` — `traced()`/`update_current_span()` — a no-op-when-disabled tracing layer (self-hosted Langfuse) wrapping the retrieval → rerank → context → LLM span tree and the agent's tool-calling graph.
- `eval/` — page-level `hit@k` / `MRR` / `recall@k` for retrieval, plus an LLM-judge harness (`generation.py`) scoring faithfulness / relevance / citation correctness end-to-end.

## Eval-driven development

`src/eval/` scores retrieval at the page level (a retrieved chunk counts if its page
span overlaps the gold pages), and `src/eval/generation.py` scores full-pipeline answer
quality via an LLM judge. Every change to the search stack or generation pipeline is
decided by numbers on a curated gold set, not intuition. See
[DECISIONS.md](DECISIONS.md) for the choices this produced (hybrid vs dense-only,
cross-encoder vs ColBERT, the cross-lingual crowding diagnostic, context-budget tuning,
provider comparison, …).

## MCP layer

- **Pure core** (`service.py`, `books.py`) has no MCP dependency: `search_fragments()`
  formats `Source`s into citation-ready dicts and clips `top_k`; `book_catalog()` lists
  indexed books. Unit-tested on fakes, offline.
- **Thin server** (`server.py`) wires the FastMCP tools, holds a lazy singleton retriever
  (BGE-M3 + reranker loaded once), and runs over **streamable HTTP**.
- `book_id` on `search` enables **book-aware routing** — the lever that makes
  cross-lingual retrieval work (an agent can target the English book for a Russian
  query). No answer generation: the consumer/agent composes the response from fragments.

## Agent layer

A LangGraph state machine sits on top of the MCP tools: an `agent_node` (LLM with
`search`/`list_books` bound as tools) loops with a `tools_node` for up to
`AGENT_MAX_STEPS` rounds, accumulating fragments across rounds and books, then a
separate `synthesize_node` composes the final cited answer — reusing the exact same
prompt/parse/citation logic as the non-agentic `answer()`, so the two paths produce
directly comparable output. This is what lets a Russian question route a sub-search to
the English book (`book_id=...`) instead of losing that source to crowding in a single
cross-book search (see DECISIONS.md §5).

## HTTP serving layer

`src/serve/` is a separate consumer surface from MCP: MCP exposes tools *to an LLM/
agent*; `serve` exposes an HTTP API *to ordinary clients* (with API-key auth, health/
readiness probes, and Prometheus metrics). `POST /answer`/`/answer/agentic` stream
Server-Sent Events per pipeline stage rather than per token — the LLM call uses
structured-output JSON for citations, so a partial token stream isn't a well-formed
event on its own. `POST /ingest` accepts a PDF upload and returns a `job_id`
immediately; a single background worker thread processes ingestion jobs strictly
sequentially (parse → chunk → index), and `GET /ingest/{job_id}` polls status/progress.

## Observability

`src/observability/` wraps the query pipeline (`retrieval` → `rerank` → `context_build`
→ `llm_call`) and the agent's LangGraph execution in a Langfuse span tree, entirely
optional: with `TRACING_ENABLED=false` (the default), every tracing helper is a
pure no-op and `langfuse` is never imported, so offline tests and CI never depend on
a tracing backend.

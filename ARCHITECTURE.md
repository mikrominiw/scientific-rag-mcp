# Architecture

MMWRAG is a retrieval-augmented system over scientific literature (textbooks/papers)
in a **mixed Russian + English** corpus. It is built as two decoupled phases behind
swappable interfaces, with a measurement harness that drives every retrieval choice.

## Two phases

```
INDEXING (offline, once per book)
  PDF ──parse(engine)──> Page[] ──chunk_pages──> Chunk[] ──BGE-M3 (dense+sparse)──> Qdrant

QUERY (per question)
  question ──HybridRetriever (dense+sparse, RRF)──────────> top-N candidates
           ──RerankingRetriever (cross-encoder bge-reranker-v2-m3)──> top-k Source[]

MCP (over query, no generation)
  client ──/mcp──> search(query, top_k, book_id) ──> fragments {book_id, pages, text, score}
                   list_books()                  ──> indexed books + language
```

Indexing is idempotent and resumable (deterministic chunk ids; cached parse/chunk
output keyed by `book_id/page_NNNN`), so it parallelizes and re-runs cheaply. The
query path never mutates the index. The MCP layer sits on top of the query path and
**does not generate answers** — it returns context; the consumer composes the answer.

## Swappable interfaces

Each stage is an abstract interface with a concrete implementation, so engines and
storage are replaceable details:

| Interface | Contract | Implementation(s) | Why swappable |
|---|---|---|---|
| `Parser` | `parse(pdf, engine) -> Page[]` | cloud PaddleOCR-VL (primary), local PP-StructureV3 (offline fallback) | vision parsing is required for formulas; engine is a detail |
| `Embedder` | `embed_texts()`, `embed_colbert()` | BGE-M3 (dense + sparse + late-interaction) | could move to a network embedding service |
| `VectorStore` | `upsert()`, `search()`, `count()` | `QdrantStore` (named dense+sparse, server-side RRF) | pgvector/others behind the same interface |
| `Retriever` | `search(question, top_k, book_id) -> Source[]` | `HybridRetriever`, `RerankingRetriever` (decorator) | reranking is opt-in composition |
| `Reranker` | `score(query, passages) -> float[]` | `BGEReranker` (cross-encoder), `ColBERTReranker` (late-interaction) | head-to-head comparable |

## Package layout (`src/`)

- `parse/` — vision PDF → `Page{book_id, page_number, markdown, blocks, engine}`; cloud + local engines, idempotent cache.
- `chunk/` — structure-aware recursive packing of blocks into ~512-token `Chunk`s; page spans preserved for citations.
- `index/` — `Embedder` (BGE-M3 dense+sparse+colbert) + `VectorStore` (Qdrant); deterministic point ids.
- `query/` — `HybridRetriever` (server-side RRF) + `RerankingRetriever`; `answer()` composes an LLM answer with citations (used by the app, not by MCP).
- `mcp/` — MCP server exposing `search`/`list_books`; pure core (`service.py`, `books.py`) vs thin FastMCP `server.py`.
- `eval/` — page-level `hit@k` / `MRR` / `recall@k`; cross-book and cross-lingual (per-cell) scoring.

## Eval-driven development

`src/eval/` scores retrieval at the page level (a retrieved chunk counts if its page
span overlaps the gold pages). Every change to the search stack is decided by numbers
on a curated gold set, not intuition. See [DECISIONS.md](DECISIONS.md) for the choices
this produced (hybrid vs dense-only, cross-encoder vs ColBERT, the cross-lingual
crowding diagnostic, …).

## MCP layer

- **Pure core** (`service.py`, `books.py`) has no MCP dependency: `search_fragments()`
  formats `Source`s into citation-ready dicts and clips `top_k`; `book_catalog()` lists
  indexed books. Unit-tested on fakes, offline.
- **Thin server** (`server.py`) wires the FastMCP tools, holds a lazy singleton retriever
  (BGE-M3 + reranker loaded once), and runs over **streamable HTTP**.
- `book_id` on `search` enables **book-aware routing** — the lever that makes
  cross-lingual retrieval work (an agent can target the English book for a Russian
  query). No answer generation: the consumer/agent composes the response from fragments.

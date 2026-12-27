# localRAG

Hybrid retrieval-augmented generation over your own PDF and EPUB library. Documents never leave your machine: text extraction, chunking, embedding and vector search all run locally. Only the final answer generation calls out, to an OpenRouter model you choose.

- **Hybrid retrieval** — BGE-M3 dense embeddings plus sparse lexical weights, fused by Qdrant.
- **Incremental ingestion** — files are hashed; unchanged books are skipped, modified ones have only their own vectors replaced. `--ingest-dir PATH` indexes any folder recursively.
- **Resilient extraction** — malformed EPUBs with missing manifest entries fall back to direct archive parsing, and invalid Unicode from PDF extraction is repaired before chunking.
- **Grounded answers with citations** — the model sees retrieved excerpts only, and is told to cite the file (and page, for PDFs) or say it does not know.
- **Two small services** — a stateless CLI and an embedding server, each replaceable on its own.

Status: working prototype. Unit tests and an evaluation harness are included; no benchmark numbers are claimed until they have been measured on a shareable corpus (see [Evaluation](#evaluation)).

## How it works

```
 PDF / EPUB
     │  pypdf  ·  ebooklib + BeautifulSoup
     ▼
 text extraction
     │  RecursiveCharacterTextSplitter (1000 chars, 150 overlap)
     ▼
 BGE-M3 embedding service  (FastAPI, :7997)
     │  dense 1024-d + sparse lexical weights, one request per batch
     ▼
 Qdrant  (:6333)
     │  one collection, named vectors "dense" (cosine) and "sparse"
     ▼
 hybrid search, top 5
     │  retrieved chunks + source metadata
     ▼
 OpenRouter chat model
     ▼
 streamed answer with citations
```

## Quickstart

### Prerequisites

- Python 3.11+ (the repository's `.python-version` pins development to 3.12)
- Docker with Compose v2
- [uv](https://docs.astral.sh/uv/)
- An [OpenRouter](https://openrouter.ai/) API key
- ~3 GB of disk for the BGE-M3 weights, plus room for Qdrant storage

### 1. Start the embedding service

The embedding service lives in the companion repository `bge-m3-flagemb-fastapi-server`. Clone it next to this one and start it:

```bash
cd ../bge-m3-flagemb-fastapi-server
docker compose -f docker-compose.bge-m3.yml up -d --build
curl http://localhost:7997/health
```

The first start downloads the model (~2.3 GB) into `~/.cache/huggingface`, which is mounted into the container. The model is loaded once at startup, not per request.

### 2. Start Qdrant

```bash
cp env.sh.example env.sh     # then set real keys
chmod 600 env.sh
source env.sh
./start_services.sh
```

`start_services.sh` sources `env.sh` itself if present, so the `source` line is only needed if you want the key in your current shell. Qdrant stores its data in `$HOME/qdrant_storage`.

### 3. Install and index

```bash
uv sync
mkdir -p data
cp ~/Documents/some-book.epub data/

cp .env.example .env                 # then put your real key in .env
# or: export OPENROUTER_API_KEY=sk-or-...
uv run localrag --ingest
```

`--ingest` scans the current directory recursively, so `data/` (already gitignored) is the natural place for books. The first run embeds everything; later runs skip files whose SHA-256 has not changed.

### 4. Ask questions

Drop `--ingest` to chat over what is already indexed:

```bash
uv run localrag
```

```
Ask > What argument does the author make about memory and identity?
```

Type `exit` or `quit` to stop. Answers stream as they are generated, and each retrieved excerpt is labelled with its source file and page number.

### Using a different folder

Pass the folder with `--ingest-dir`; it is scanned recursively and implies `--ingest`:

```bash
uv run localrag --ingest-dir ~/books
```

You can also install the CLI as a tool and invoke it from anywhere:

```bash
uv tool install --editable .
localrag --ingest-dir ~/books
```

## Configuration

### Environment variables

| Variable | Default | Used by |
|---|---|---|
| `OPENROUTER_API_KEY` | — (required) | CLI: answer generation |
| `BGE_M3_URL` | `http://localhost:7997` | CLI: embedding service |
| `QDRANT_URL` | `http://localhost:6333` | CLI: vector store |
| `QDRANT_API_KEY` | unset | CLI and Qdrant container |
| `QDRANT_READ_ONLY_API_KEY` | unset | Qdrant container only |

The CLI loads `.env` from the project root and also reads the process environment; when you install it as a tool and run it elsewhere, export the variables instead. `.env.example` is the template for the CLI; `.env` is gitignored. Compose reads `env.sh` through `start_services.sh`.

### CLI flags

| Flag | Default | Meaning |
|---|---|---|
| `--ingest` | off | Index `.pdf` and `.epub` files found under the current directory |
| `--ingest-dir PATH` | current directory | Recursively index `.pdf` and `.epub` files under `PATH` (implies `--ingest`) |
| `--recreate` | off | Drop the collection first, then re-index everything |
| `--embed-url` | `$BGE_M3_URL` | Embedding service base URL |
| `--qdrant-url` | `$QDRANT_URL` | Qdrant base URL |
| `--qdrant-api-key` | `$QDRANT_API_KEY` | Qdrant API key |
| `--model` | `openrouter/free` | OpenRouter model slug |

`openrouter/free` is a convenience default for trying the pipeline. Use a stronger model for real questions.

## Design decisions

**Hybrid instead of dense-only.** Dense vectors handle paraphrase and concept matching; sparse lexical weights handle names, acronyms and exact identifiers, which is where dense retrieval usually drops the ball. Qdrant fuses both in a single query, so there is no separate search path to keep in sync.

**Embeddings behind HTTP.** BGE-M3 is a 2.3 GB model. Loading it inside the CLI would add seconds to every invocation and pin memory for a process that otherwise only makes a few requests. A small FastAPI service loads it once, encodes in batches, and can be swapped or scaled without touching indexing code. The cost is one extra container and a network hop on localhost.

**One collection with named vectors.** Dense and sparse representations live on the same point, so updating a file is a single delete-by-filter plus re-insert, not two indexes that can drift apart.

**Incremental ingestion by content hash.** Every point carries `metadata.source` and `metadata.file_hash`. On startup the CLI scrolls the collection, compares hashes, and only re-embeds what changed. A payload index on `metadata.source` makes the per-file delete cheap. This matters at library scale: re-embedding an unchanged 500-page book is pure waste.

**Grounded prompting with citations.** The prompt restricts the model to retrieved excerpts, requires file and page citations, and permits "I don't know". That keeps answers checkable and makes an empty retrieval visible instead of silently hallucinated over.

**Batch embedding and batching on insert.** Embedding requests and Qdrant upserts are batched (32 texts per embedding request, 64 chunks per upsert), and the embedding client caches the last batch to avoid duplicate work when the same chunks are requested twice during a run. The Qdrant client uses a 120-second timeout rather than the 5-second gRPC default, since bulk upserts and index operations can stall briefly on large collections.

**Failure cleanup.** If an ingestion run raises during embedding or upsert, points written for that run's source files are deleted in a single filter operation before the error is re-raised, so the next run can retry cleanly instead of treating partially indexed files as unchanged.

## Evaluation

Retrieval quality is the part of a RAG system people skip, and it is the part that decides whether the answers are worth anything. The repository includes a harness, but **no benchmark numbers are published yet** — results depend on the corpus, chunking, model and Qdrant configuration.

The harness reports:

- **recall@k** — whether at least one relevant chunk is retrieved in the top `k`;
- **MRR** — how high the first relevant chunk ranks;
- **answer correctness** — optional LLM-judged comparison against reference answers.

Copy the schema example to a local dataset first, then replace it with questions
and references from your own corpus (the local dataset is gitignored):

```bash
cp eval/dataset.example.jsonl eval/dataset.jsonl
```

```bash
# Retrieval only: no OpenRouter calls
uv run localrag-eval \
  --dataset eval/dataset.jsonl \
  --corpus . \
  --k-values 1,3,5 \
  --output eval/results.json

# Add answer generation and correctness judging
export OPENROUTER_API_KEY=sk-or-...
uv run localrag-eval \
  --dataset eval/dataset.jsonl \
  --corpus . \
  --judge --model openrouter/free \
  --output eval/results.json
```

The dataset is JSONL with `question`, `references` (source path and optional 1-based page) and an optional reference `answer`. See [eval/README.md](eval/README.md) for the schema, metric definitions and caveats. `eval/results.json` is gitignored; a small reviewed summary should be copied into this README only after it has actually been measured.

## Tests

```bash
uv run --with pytest pytest
```

Covers chunking (metadata preservation and overlap), hashing (SHA-256 and chunk boundaries), the HTTP embedding client (batching, caching, dense/sparse adapters) and the evaluation metrics. `pytest` is not part of the locked runtime dependencies; `uv run --with pytest` supplies it without changing `uv.lock`.

## Limitations

- **EPUB citations are filename-only.** EPUBs are loaded as a single document, so there are no chapter or page markers to cite. PDFs carry page numbers.
- **Fixed-size chunking.** Prose is split by character count, not structure. Headings and chapter boundaries are not preserved, and a long argument can be cut mid-thought.
- **No reranker.** The top 5 come straight from fused retrieval; a cross-encoder pass would improve precision at the cost of latency.
- **Renamed or deleted files leave orphaned vectors.** Change detection is keyed on absolute path and content hash. A rename looks like a new file, and a deletion is not noticed until `--recreate`. Cleaning up orphans is on the roadmap.
- **Partial ingest after a hard kill.** Caught failures clean up their partial vectors automatically, but if the process is killed mid-run some batches may remain stored with the current hash. Use `--recreate` to rebuild cleanly in that case.
- **Single-user and unauthenticated by default.** The CLI is interactive, and the local services rely on Qdrant's API key as their only gate. Do not expose the ports.
- **One collection, no filters.** Queries search the whole library; there is no per-book or per-tag scoping yet.

## Project layout

```
src/localrag/
  __init__.py       version
  __main__.py       python -m localrag
  cli.py            ingestion, embedding client, retrieval, chat loop
  evaluation.py     pure retrieval metrics and dataset loading
  eval_cli.py       recall@k / MRR / answer-correctness runner
tests/              pytest suite
eval/               dataset schema, example, harness documentation
docker-compose.qdrant.yml
env.sh.example
.env.example
start_services.sh
```

## Roadmap

- [x] Evaluation harness with recall@k, MRR and answer correctness
- [x] `pytest` suite for chunking, hashing and the embedding client
- [ ] Publish measured evaluation results on a shareable public-domain corpus
- [ ] Reranking and configurable `k`
- [ ] Structure-aware chunking with chapter metadata for EPUBs
- [ ] Orphan cleanup for renamed and deleted files
- [ ] GPU / FP16 profile for the embedding service

## Related projects

- [**bge-m3-flagemb-fastapi-server**](https://github.com/stepanko7/bge-m3-flagemb-fastapi-server) — the companion FastAPI service that serves BGE-M3 dense, sparse and ColBERT vectors from a single endpoint. Clone it alongside this repository (the quickstart assumes `../bge-m3-flagemb-fastapi-server`).
- [**local-rag-mcp**](https://github.com/stepanko7/local-rag-mcp) — an MCP server companion that exposes this local RAG knowledge base to MCP-compatible clients.

## License

MIT — see [LICENSE](LICENSE).

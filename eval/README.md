# Evaluation harness

This directory is for measuring retrieval and answer quality on **your own**
indexed corpus. No benchmark results are checked in: the numbers depend on your
books, model, chunking settings and Qdrant configuration.

## Dataset format

One JSON object per line (JSONL):

```json
{"question": "What does the author argue about memory?", "references": [{"source": "data/book.epub"}], "answer": "The author argues that memory is reconstructed rather than replayed."}
{"question": "Which experiment is described on page 42?", "references": [{"source": "data/paper.pdf", "page": 42}], "answer": "..."}
```

- `question` — the query sent to retrieval.
- `references` — one or more chunks that count as relevant. `source` is a path
  relative to `--corpus` (or an absolute path). `page` is **1-based**, matching
  the citations users see; omit it for EPUBs or when any chunk from the source
  is acceptable.
- `answer` — optional reference answer. Required only for `--judge`.

`dataset.example.jsonl` is a schema example, not a real dataset.

## Run retrieval metrics

Start the embedding service and Qdrant, ingest the corpus, then run:

```bash
uv run localrag-eval \
  --dataset eval/dataset.jsonl \
  --corpus . \
  --k-values 1,3,5 \
  --output eval/results.json
```

This reports:

- **recall@k** — fraction of questions with at least one relevant chunk in the
  top `k`;
- **MRR** — mean reciprocal rank of the first relevant chunk.

The JSON output includes per-question retrieved sources/pages so a low score can
be diagnosed instead of just reported.

## Add answer correctness

```bash
export OPENROUTER_API_KEY=sk-or-...
uv run localrag-eval \
  --dataset eval/dataset.jsonl \
  --corpus . \
  --k-values 1,3,5 \
  --judge --model openrouter/free \
  --output eval/results.json
```

For each row with a reference answer, the harness retrieves chunks, asks the
configured model to answer from them, then asks a second model call to mark the
answer `CORRECT` or `INCORRECT` against the reference. The summary includes
`answer_correctness`, `answers_judged` and `judge_errors` so unparsed verdicts
are visible rather than silently counted.

LLM-as-judge is noisy. Treat answer correctness as directional, and keep the raw
answers in the output for manual review.

## Reporting results

Publish a result only if you can also say which dataset, model, chunk size and
retrieval configuration produced it. `eval/results.json` and `eval/results/` are
gitignored; copy a small, reviewed summary into the main README rather than
committing local book paths or full generated output.

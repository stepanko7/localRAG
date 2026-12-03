"""Run retrieval and answer-quality evaluation against an indexed library.

Example:
    localrag-eval --dataset eval/dataset.jsonl --corpus . --k-values 1,3,5 \\
        --judge --output eval/results.json

Retrieval metrics are computed for every question. Answer correctness is only
computed when ``--judge`` is passed and the dataset rows contain reference
answers. No results are bundled with the repository; publish numbers only after
running the harness yourself.
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openrouter import ChatOpenRouter

from localrag.cli import (
    BGEM3DenseEmbeddings,
    BGEM3SparseEmbeddings,
    COLLECTION_NAME,
    DEFAULT_BGE_M3_URL,
    DEFAULT_QDRANT_URL,
    DEFAULT_TOP_K,
    FastAPIBGEM3Client,
    answer_with_docs,
    get_qdrant_client,
    get_vector_store,
)
from localrag.evaluation import (
    EvalQuestion,
    evaluate_rankings,
    judge_prompt,
    load_dataset,
    parse_judge_verdict,
    reciprocal_rank,
    relevance_for_documents,
)


def _parse_k_values(raw: str) -> list[int]:
    values = sorted({int(part.strip()) for part in raw.split(",") if part.strip()})
    if not values or values[0] < 1:
        raise argparse.ArgumentTypeError("--k-values must be a comma-separated list of positive integers")
    return values


def _judge_answer(
    llm,
    question: EvalQuestion,
    predicted: str,
) -> bool | None:
    chain = (
        ChatPromptTemplate.from_messages([("human", "{prompt}")])
        | llm
        | StrOutputParser()
    )
    verdict = chain.invoke(
        {
            "prompt": judge_prompt(
                question.question,
                question.answer or "",
                predicted,
            )
        }
    )
    return parse_judge_verdict(verdict)


def _doc_summary(doc, rank: int, relevant: bool) -> dict:
    metadata = getattr(doc, "metadata", {}) or {}
    return {
        "rank": rank,
        "relevant": relevant,
        "source": metadata.get("source"),
        "page": metadata.get("page"),
    }


def _run(args: argparse.Namespace) -> dict:
    dataset = load_dataset(args.dataset)
    k_values = args.k_values
    max_k = max(k_values)
    corpus_root = Path(args.corpus).resolve()

    if args.judge and not any(q.answer for q in dataset):
        raise SystemExit("--judge was requested but no dataset row has a reference answer.")
    if args.judge and not os.getenv("OPENROUTER_API_KEY"):
        raise SystemExit("Set OPENROUTER_API_KEY to use --judge.")

    bge_api = FastAPIBGEM3Client(base_url=args.embed_url)
    bge_api.check_health()
    dense_embeddings = BGEM3DenseEmbeddings(bge_api)
    sparse_embeddings = BGEM3SparseEmbeddings(bge_api)

    client = get_qdrant_client(args.qdrant_url, args.qdrant_api_key)
    if not client.collection_exists(COLLECTION_NAME):
        raise SystemExit(
            f"Qdrant collection '{COLLECTION_NAME}' does not exist. Run `localrag --ingest` first."
        )
    vector_store = get_vector_store(
        client,
        dense_embeddings,
        sparse_embeddings,
    )

    llm = (
        ChatOpenRouter(model=args.model, temperature=0.0)
        if args.judge
        else None
    )

    rankings: list[list[bool]] = []
    details: list[dict] = []
    judge_results: list[bool] = []
    judge_errors = 0

    for index, question in enumerate(dataset, start=1):
        print(f"[{index}/{len(dataset)}] {question.question}")
        documents = vector_store.similarity_search(question.question, k=max_k)
        relevance = relevance_for_documents(
            documents,
            question.references,
            corpus_root=corpus_root,
        )
        rankings.append(relevance)

        detail = {
            "question": question.question,
            "references": [
                {"source": ref.source, "page": ref.page}
                for ref in question.references
            ],
            "retrieved": [
                _doc_summary(doc, rank, relevant)
                for rank, (doc, relevant) in enumerate(
                    zip(documents, relevance),
                    start=1,
                )
            ],
            "reciprocal_rank": reciprocal_rank(relevance),
        }

        if args.judge and question.answer:
            predicted = answer_with_docs(
                llm,
                question.question,
                documents[: args.answer_k],
            )
            verdict = _judge_answer(llm, question, predicted)
            detail["answer"] = predicted
            if verdict is None:
                detail["judge"] = "unparsed"
                judge_errors += 1
            else:
                detail["judge"] = "correct" if verdict else "incorrect"
                judge_results.append(verdict)
        else:
            detail["answer"] = None
            detail["judge"] = None

        details.append(detail)

    metrics = evaluate_rankings(rankings, k_values)
    if args.judge:
        metrics["answers_judged"] = len(judge_results)
        metrics["judge_errors"] = judge_errors
        if judge_results:
            metrics["answer_correctness"] = (
                sum(1 for correct in judge_results if correct) / len(judge_results)
            )

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset": str(Path(args.dataset).resolve()),
        "corpus": str(corpus_root),
        "k_values": k_values,
        "answer_k": args.answer_k if args.judge else None,
        "model": args.model if args.judge else None,
        "metrics": metrics,
        "questions": details,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate localRAG retrieval (recall@k, MRR) and optionally answer correctness."
    )
    parser.add_argument("--dataset", required=True, help="JSONL evaluation set")
    parser.add_argument("--corpus", default=".", help="Root used to resolve relative reference paths")
    parser.add_argument("--k-values", type=_parse_k_values, default=[1, 3, 5], help="Comma-separated k values (default: 1,3,5)")
    parser.add_argument("--answer-k", type=int, default=DEFAULT_TOP_K, help="Retrieved chunks passed to the answer model when judging")
    parser.add_argument("--judge", action="store_true", help="Generate answers and judge them against reference answers")
    parser.add_argument("--model", default="openrouter/free", help="OpenRouter model used for judging")
    parser.add_argument("--embed-url", default=os.getenv("BGE_M3_URL", DEFAULT_BGE_M3_URL))
    parser.add_argument("--qdrant-url", default=os.getenv("QDRANT_URL", DEFAULT_QDRANT_URL))
    parser.add_argument("--qdrant-api-key", default=os.getenv("QDRANT_API_KEY"))
    parser.add_argument("--output", help="Write full JSON results to this path")
    args = parser.parse_args()

    if args.answer_k < 1:
        parser.error("--answer-k must be >= 1")

    results = _run(args)
    rendered = json.dumps(results, indent=2, ensure_ascii=False)
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(rendered + "\n", encoding="utf-8")
        print(f"\nWrote {output_path}")
    else:
        print("\n" + rendered)


if __name__ == "__main__":
    main()

"""Dataset loading and retrieval metrics for the evaluation harness.

These helpers are deliberately dependency-free so they can be tested without
Qdrant, an embedding server, or a model provider.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence


@dataclass(frozen=True)
class Reference:
    """One chunk that should be retrieved.

    ``page`` is 1-based, matching the citations shown to users. Stored Qdrant
    payloads use 0-based PDF page numbers; :func:`is_relevant` converts between
    the two.
    """

    source: str
    page: int | None = None


@dataclass(frozen=True)
class EvalQuestion:
    question: str
    references: tuple[Reference, ...]
    answer: str | None = None


def _parse_reference(raw: Any, line_number: int) -> Reference:
    if not isinstance(raw, Mapping):
        raise ValueError(f"line {line_number}: each reference must be an object")
    source = raw.get("source")
    if not isinstance(source, str) or not source.strip():
        raise ValueError(f"line {line_number}: reference.source must be a non-empty string")
    page = raw.get("page")
    if page is not None and (not isinstance(page, int) or isinstance(page, bool) or page < 1):
        raise ValueError(f"line {line_number}: reference.page must be a positive integer or null")
    return Reference(source=source.strip(), page=page)


def load_dataset(path: str | Path) -> list[EvalQuestion]:
    """Load a JSONL evaluation set.

    Each non-blank line is an object with ``question``, ``references`` and an
    optional ``answer`` (reference answer for correctness judging).
    """
    dataset: list[EvalQuestion] = []
    with open(path, encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                raw = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"line {line_number}: invalid JSON: {exc}") from exc
            if not isinstance(raw, Mapping):
                raise ValueError(f"line {line_number}: each line must be a JSON object")

            question = raw.get("question")
            if not isinstance(question, str) or not question.strip():
                raise ValueError(f"line {line_number}: question must be a non-empty string")

            raw_references = raw.get("references")
            if not isinstance(raw_references, list) or not raw_references:
                raise ValueError(f"line {line_number}: references must be a non-empty list")

            answer = raw.get("answer")
            if answer is not None and not isinstance(answer, str):
                raise ValueError(f"line {line_number}: answer must be a string or null")

            dataset.append(
                EvalQuestion(
                    question=question.strip(),
                    references=tuple(
                        _parse_reference(ref, line_number) for ref in raw_references
                    ),
                    answer=answer.strip() if isinstance(answer, str) else None,
                )
            )

    if not dataset:
        raise ValueError(f"no evaluation questions found in {path}")
    return dataset


def normalize_source(
    source: str,
    corpus_root: str | Path | None = None,
) -> str:
    """Return a stable, comparable representation of a document path."""
    path = Path(source)
    if corpus_root is not None and path.is_absolute():
        try:
            path = path.resolve().relative_to(Path(corpus_root).resolve())
        except ValueError:
            pass
    return path.as_posix()


def is_relevant(
    doc_source: str,
    doc_page: int | None,
    reference: Reference,
    corpus_root: str | Path | None = None,
) -> bool:
    """Whether a retrieved chunk matches a reference source (and page, if given)."""
    if normalize_source(doc_source, corpus_root) != normalize_source(
        reference.source, corpus_root
    ):
        return False
    if reference.page is None:
        return True
    return isinstance(doc_page, int) and doc_page + 1 == reference.page


def _doc_parts(doc: Any) -> tuple[str, int | None]:
    if isinstance(doc, Mapping):
        metadata = doc.get("metadata", doc)
    else:
        metadata = getattr(doc, "metadata", {}) or {}
    if not isinstance(metadata, Mapping):
        metadata = {}
    source = metadata.get("source", "")
    page = metadata.get("page")
    return str(source), page if isinstance(page, int) else None


def relevance_for_documents(
    documents: Sequence[Any],
    references: Sequence[Reference],
    corpus_root: str | Path | None = None,
) -> list[bool]:
    """One boolean per retrieved document: is it relevant to any reference?"""
    ranked: list[bool] = []
    for doc in documents:
        source, page = _doc_parts(doc)
        ranked.append(
            any(
                is_relevant(source, page, reference, corpus_root=corpus_root)
                for reference in references
            )
        )
    return ranked


def recall_at_k(rankings: Sequence[Sequence[bool]], k: int) -> float:
    """Fraction of questions with at least one relevant chunk in the top k."""
    if not rankings:
        return 0.0
    if k < 1:
        raise ValueError("k must be >= 1")
    hits = sum(1 for ranking in rankings if any(ranking[:k]))
    return hits / len(rankings)


def reciprocal_rank(ranking: Sequence[bool]) -> float:
    """Reciprocal rank of the first relevant chunk (0.0 if there is none)."""
    for rank, relevant in enumerate(ranking, start=1):
        if relevant:
            return 1.0 / rank
    return 0.0


def mean_reciprocal_rank(rankings: Sequence[Sequence[bool]]) -> float:
    if not rankings:
        return 0.0
    return sum(reciprocal_rank(ranking) for ranking in rankings) / len(rankings)


def evaluate_rankings(
    rankings: Sequence[Sequence[bool]],
    k_values: Sequence[int] = (1, 3, 5),
) -> dict[str, float | int]:
    """Compute recall@k and MRR over one relevance ranking per question."""
    metrics: dict[str, float | int] = {"queries": len(rankings)}
    for k in k_values:
        metrics[f"recall@{k}"] = recall_at_k(rankings, k)
    metrics["mrr"] = mean_reciprocal_rank(rankings)
    return metrics


def judge_prompt(question: str, reference_answer: str, predicted_answer: str) -> str:
    """Prompt used to decide whether an answer agrees with the reference."""
    return (
        "You are grading a question-answering system. Decide whether the predicted "
        "answer is correct given the reference answer. It is correct if it conveys "
        "the same key facts; wording and extra detail do not matter. If it is "
        "contradictory, missing the key fact, or says it does not know, it is "
        "incorrect.\n\n"
        f"Question:\n{question}\n\n"
        f"Reference answer:\n{reference_answer}\n\n"
        f"Predicted answer:\n{predicted_answer}\n\n"
        "Reply with exactly one word: CORRECT or INCORRECT."
    )


def parse_judge_verdict(text: str) -> bool | None:
    """Parse the first alphabetic token; return None if it is not a verdict."""
    token = ""
    for char in text.strip().upper():
        if char.isalpha():
            token += char
        elif token:
            break
    if token == "CORRECT":
        return True
    if token == "INCORRECT":
        return False
    return None

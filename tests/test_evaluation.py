import json
from pathlib import Path

import pytest

from localrag.evaluation import (
    Reference,
    evaluate_rankings,
    is_relevant,
    load_dataset,
    mean_reciprocal_rank,
    parse_judge_verdict,
    recall_at_k,
    reciprocal_rank,
    relevance_for_documents,
)


def test_recall_at_k() -> None:
    rankings = [
        [False, True, False],
        [False, False, False],
        [True, False, False],
    ]
    assert recall_at_k(rankings, 1) == pytest.approx(1 / 3)
    assert recall_at_k(rankings, 2) == pytest.approx(2 / 3)
    assert recall_at_k(rankings, 3) == pytest.approx(2 / 3)


def test_reciprocal_rank_uses_first_hit() -> None:
    assert reciprocal_rank([False, False, True]) == pytest.approx(1 / 3)
    assert reciprocal_rank([True, True]) == 1.0
    assert reciprocal_rank([False, False]) == 0.0
    assert mean_reciprocal_rank([[False, True], [True]]) == pytest.approx((1 / 2 + 1) / 2)


def test_evaluate_rankings_summary() -> None:
    metrics = evaluate_rankings([[False, True, False], [True]], k_values=(1, 2))
    assert metrics["queries"] == 2
    assert metrics["recall@1"] == pytest.approx(0.5)
    assert metrics["recall@2"] == pytest.approx(1.0)
    assert metrics["mrr"] == pytest.approx(0.75)


def test_source_and_page_matching(tmp_path: Path) -> None:
    absolute_source = str(tmp_path / "data" / "book.pdf")
    reference = Reference(source="data/book.pdf", page=5)

    assert is_relevant(absolute_source, 4, reference, corpus_root=tmp_path)
    assert not is_relevant(absolute_source, 3, reference, corpus_root=tmp_path)
    assert not is_relevant(str(tmp_path / "other.pdf"), 4, reference, corpus_root=tmp_path)


def test_epub_reference_matches_any_page(tmp_path: Path) -> None:
    reference = Reference(source="data/book.epub")
    assert is_relevant(str(tmp_path / "data" / "book.epub"), None, reference, corpus_root=tmp_path)
    assert is_relevant(str(tmp_path / "data" / "book.epub"), 42, reference, corpus_root=tmp_path)


def test_relevance_for_documents_accepts_metadata_dicts(tmp_path: Path) -> None:
    documents = [
        {"metadata": {"source": str(tmp_path / "data" / "book.pdf"), "page": 0}},
        {"metadata": {"source": str(tmp_path / "data" / "book.pdf"), "page": 1}},
    ]
    rankings = relevance_for_documents(
        documents,
        [Reference(source="data/book.pdf", page=2)],
        corpus_root=tmp_path,
    )
    assert rankings == [False, True]


def test_load_dataset_validates_rows(tmp_path: Path) -> None:
    dataset_path = tmp_path / "dataset.jsonl"
    rows = [
        {
            "question": "What is the claim?",
            "references": [{"source": "data/book.pdf", "page": 2}],
            "answer": "The claim.",
        },
        {
            "question": "Second question?",
            "references": [{"source": "data/book.epub"}],
        },
    ]
    dataset_path.write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n",
        encoding="utf-8",
    )

    dataset = load_dataset(dataset_path)
    assert len(dataset) == 2
    assert dataset[0].references[0].page == 2
    assert dataset[1].references[0].page is None
    assert dataset[1].answer is None


def test_load_dataset_rejects_invalid_reference(tmp_path: Path) -> None:
    dataset_path = tmp_path / "bad.jsonl"
    dataset_path.write_text(
        json.dumps({"question": "Q?", "references": [{"source": ""}]}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="reference.source"):
        load_dataset(dataset_path)


def test_parse_judge_verdict() -> None:
    assert parse_judge_verdict("CORRECT") is True
    assert parse_judge_verdict("INCORRECT because ...") is False
    assert parse_judge_verdict("incorrect") is False
    assert parse_judge_verdict("maybe") is None

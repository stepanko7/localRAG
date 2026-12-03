from langchain_core.documents import Document

from localrag.cli import split_documents


def _document(text: str) -> Document:
    return Document(
        page_content=text,
        metadata={"source": "/books/example.pdf", "page": 3, "file_hash": "abc"},
    )


def test_split_preserves_metadata() -> None:
    document = _document("Sentence one. " * 100)
    chunks = split_documents([document], chunk_size=200, chunk_overlap=20)

    assert len(chunks) > 1
    for chunk in chunks:
        assert chunk.metadata == document.metadata
        assert chunk.page_content
        assert len(chunk.page_content) <= 200


def test_split_uses_overlap() -> None:
    text = "".join(f"word-{index} " for index in range(200))
    chunks = split_documents([_document(text)], chunk_size=120, chunk_overlap=40)

    assert len(chunks) > 1
    # Adjacent chunks should share some text when overlap is configured.
    overlaps = [
        len(set(left.page_content.split()) & set(right.page_content.split()))
        for left, right in zip(chunks, chunks[1:])
    ]
    assert any(overlap > 0 for overlap in overlaps)


def test_split_empty_input() -> None:
    assert split_documents([]) == []


def test_split_short_document_stays_whole() -> None:
    document = _document("Short text.")
    chunks = split_documents([document], chunk_size=500, chunk_overlap=50)
    assert len(chunks) == 1
    assert chunks[0].page_content == "Short text."

import hashlib
from pathlib import Path

from localrag.cli import compute_file_hash


def test_hash_matches_sha256(tmp_path: Path) -> None:
    path = tmp_path / "book.txt"
    path.write_bytes(b"localRAG test content")
    assert compute_file_hash(path) == hashlib.sha256(b"localRAG test content").hexdigest()


def test_hash_is_content_based_not_path_based(tmp_path: Path) -> None:
    first = tmp_path / "a.txt"
    second = tmp_path / "b.txt"
    first.write_bytes(b"same bytes")
    second.write_bytes(b"same bytes")
    assert compute_file_hash(first) == compute_file_hash(second)


def test_hash_changes_with_content(tmp_path: Path) -> None:
    path = tmp_path / "book.txt"
    path.write_bytes(b"one")
    first = compute_file_hash(path)
    path.write_bytes(b"two")
    assert compute_file_hash(path) != first


def test_hash_reads_across_chunk_boundaries(tmp_path: Path) -> None:
    data = bytes(range(256)) * 1024  # 256 KiB, larger than the 64 KiB read buffer
    path = tmp_path / "large.bin"
    path.write_bytes(data)
    assert compute_file_hash(path) == hashlib.sha256(data).hexdigest()

from __future__ import annotations

from pathlib import Path

import pytest

from rag.loaders import load_documents


def test_load_documents_valid_directory(temp_document_dir: Path) -> None:
    documents = load_documents(temp_document_dir)

    assert len(documents) == 2
    assert [doc.filename for doc in documents] == ["alpha.txt", "beta.txt"]
    assert documents[0].text == "alpha beta gamma\n"


def test_document_ids_distinguish_files_with_the_same_stem(tmp_path: Path) -> None:
    for name in ("notes.txt", "notes.md", "notes.md.txt"):
        (tmp_path / name).write_text("same contents", encoding="utf-8")

    first = load_documents(tmp_path)
    second = load_documents(tmp_path)

    assert [doc.document_id for doc in first] == ["notes.md", "notes.md.txt", "notes.txt"]
    assert [(doc.filename, doc.document_id) for doc in second] == [
        (doc.filename, doc.document_id) for doc in first
    ]


def test_load_documents_empty_directory(tmp_path: Path) -> None:
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()

    assert load_documents(empty_dir) == []


def test_load_documents_missing_directory(tmp_path: Path) -> None:
    missing_dir = tmp_path / "missing"

    with pytest.raises(FileNotFoundError):
        load_documents(missing_dir)


def test_load_documents_utf8_and_unsupported_extensions(tmp_path: Path) -> None:
    doc_dir = tmp_path / "utf8"
    doc_dir.mkdir()
    (doc_dir / "hello.txt").write_text("héllo\n", encoding="utf-8")
    (doc_dir / "skip.bin").write_bytes(b"\x00\x01\x02")
    (doc_dir / "notes.md").write_text("markdown\n", encoding="utf-8")

    documents = load_documents(doc_dir)

    assert [doc.filename for doc in documents] == ["hello.txt", "notes.md"]
    assert documents[0].text == "héllo\n"
    assert documents[0].source == "hello.txt"
    assert "/tmp" not in documents[0].source


def test_load_documents_markdown_files_are_supported(tmp_path: Path) -> None:
    doc_dir = tmp_path / "workshop"
    doc_dir.mkdir()
    (doc_dir / "overview.md").write_text("# Overview\n\nRAG helps retrieval.\n", encoding="utf-8")
    (doc_dir / "notes.txt").write_text("plain text\n", encoding="utf-8")

    documents = load_documents(doc_dir)

    assert [doc.filename for doc in documents] == ["notes.txt", "overview.md"]
    assert all(doc.source.endswith((".txt", ".md")) for doc in documents)


def test_workshop_corpus_is_a_markdown_collection() -> None:
    documents = load_documents(Path(__file__).resolve().parents[1] / "fixtures" / "documents")

    assert len(documents) == 6
    assert all(doc.filename.endswith(".md") for doc in documents)
    assert all(doc.metadata["source"].endswith(".md") for doc in documents)


def test_load_documents_skips_invalid_utf8_files(tmp_path: Path) -> None:
    doc_dir = tmp_path / "invalid_utf8"
    doc_dir.mkdir()
    (doc_dir / "valid.txt").write_text("valid utf-8 content\n", encoding="utf-8")
    (doc_dir / "invalid.txt").write_bytes(b"\xff\xfe invalid utf-8 \x80")

    documents = load_documents(doc_dir)

    filenames = [doc.filename for doc in documents]
    assert "invalid.txt" not in filenames
    assert filenames == ["valid.txt"]
    assert documents[0].text == "valid utf-8 content\n"


def test_load_documents_continues_after_invalid_utf8_file(tmp_path: Path) -> None:
    doc_dir = tmp_path / "continues_after_invalid"
    doc_dir.mkdir()
    (doc_dir / "01_first.txt").write_text("first valid document\n", encoding="utf-8")
    (doc_dir / "02_corrupt.txt").write_bytes(b"\x80\xff corrupt bytes")
    (doc_dir / "03_second.txt").write_text("second valid document\n", encoding="utf-8")

    documents = load_documents(doc_dir)

    assert [doc.filename for doc in documents] == ["01_first.txt", "03_second.txt"]
    assert [doc.text for doc in documents] == ["first valid document\n", "second valid document\n"]


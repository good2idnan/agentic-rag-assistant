import pytest

from app.ingestion import Chunk, build_chunks, chunk_text, load_file


def test_short_text_is_single_chunk():
    assert chunk_text("hello world", chunk_size=100, overlap=20) == ["hello world"]


def test_empty_text_returns_no_chunks():
    assert chunk_text("   ", chunk_size=100, overlap=20) == []


def test_chunks_respect_size_limit():
    text = "\n\n".join(f"Paragraph {i} " + "word " * 30 for i in range(20))
    chunks = chunk_text(text, chunk_size=300, overlap=50)
    assert len(chunks) > 1
    assert all(len(c) <= 300 + 50 + 2 for c in chunks)  # tail + separator slack


def test_long_paragraph_is_hard_split():
    text = "x" * 5000
    chunks = chunk_text(text, chunk_size=1000, overlap=100)
    assert len(chunks) >= 5
    # Overlap means consecutive chunks share content.
    assert chunks[0][-100:] == chunks[1][:100]


def test_overlap_must_be_smaller_than_chunk_size():
    with pytest.raises(ValueError):
        chunk_text("abc", chunk_size=100, overlap=100)


def test_unsupported_extension_raises(tmp_path):
    bad = tmp_path / "data.xyz"
    bad.write_text("nope")
    with pytest.raises(ValueError, match="Unsupported file type"):
        load_file(bad)


def test_build_chunks_from_text_file(tmp_path):
    doc = tmp_path / "notes.txt"
    doc.write_text("First paragraph.\n\nSecond paragraph.", encoding="utf-8")
    chunks = build_chunks(doc)
    assert len(chunks) == 1
    assert isinstance(chunks[0], Chunk)
    assert chunks[0].metadata["source"] == "notes.txt"
    assert chunks[0].metadata["page"] == 1

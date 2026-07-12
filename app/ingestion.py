"""Document loading and chunking.

Supports PDF, Markdown and plain-text files. Chunking is
paragraph-aware with a sliding-window overlap so that context
is not lost at chunk boundaries.
"""

from dataclasses import dataclass, field
from pathlib import Path

from pypdf import PdfReader

from app import config

SUPPORTED_EXTENSIONS = {".pdf", ".md", ".markdown", ".txt"}


@dataclass
class Chunk:
    text: str
    metadata: dict = field(default_factory=dict)


def load_file(path: str | Path) -> list[tuple[str, dict]]:
    """Return a list of (text, metadata) pages/sections for a file."""
    path = Path(path)
    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{ext}'. Supported: {sorted(SUPPORTED_EXTENSIONS)}"
        )

    if ext == ".pdf":
        reader = PdfReader(str(path))
        pages = []
        for i, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                pages.append((text, {"source": path.name, "page": i}))
        return pages

    # utf-8-sig strips the BOM that Windows editors often prepend.
    text = path.read_text(encoding="utf-8-sig", errors="replace").strip()
    return [(text, {"source": path.name, "page": 1})] if text else []


def chunk_text(
    text: str,
    chunk_size: int = config.CHUNK_SIZE,
    overlap: int = config.CHUNK_OVERLAP,
) -> list[str]:
    """Split text into overlapping chunks, preferring paragraph boundaries."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    text = text.strip()
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks: list[str] = []
    current = ""

    for para in paragraphs:
        # Paragraph alone exceeds the chunk size: hard-split it.
        if len(para) > chunk_size:
            if current:
                chunks.append(current)
                current = ""
            start = 0
            while start < len(para):
                end = start + chunk_size
                chunks.append(para[start:end])
                if end >= len(para):
                    break
                start = end - overlap
            continue

        candidate = f"{current}\n\n{para}" if current else para
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            chunks.append(current)
            # Carry a tail of the previous chunk forward as overlap.
            tail = current[-overlap:] if overlap else ""
            current = f"{tail}\n\n{para}".strip()

    if current:
        chunks.append(current)
    return chunks


def build_chunks(path: str | Path) -> list[Chunk]:
    """Load a file and return embedding-ready chunks with metadata."""
    chunks: list[Chunk] = []
    for text, meta in load_file(path):
        for i, piece in enumerate(chunk_text(text)):
            chunks.append(Chunk(text=piece, metadata={**meta, "chunk": i}))
    return chunks

from __future__ import annotations

from pathlib import Path
import re

from docx import Document as DocxDocument
from pypdf import PdfReader
from pptx import Presentation

SUPPORTED_EXTENSIONS = {".txt", ".md", ".pdf", ".docx", ".pptx"}


def discover_files(paths: list[str]) -> list[Path]:
    discovered: list[Path] = []
    for path_str in paths:
        p = Path(path_str).expanduser().resolve()
        if not p.exists():
            continue
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS:
            discovered.append(p)
        if p.is_dir():
            for item in p.rglob("*"):
                if item.is_file() and item.suffix.lower() in SUPPORTED_EXTENSIONS:
                    discovered.append(item)
    return discovered


def _clean_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def read_file_content(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in {".txt", ".md"}:
        return _clean_text(path.read_text(encoding="utf-8", errors="ignore"))
    if suffix == ".pdf":
        reader = PdfReader(str(path))
        pages = [page.extract_text() or "" for page in reader.pages]
        return _clean_text("\n".join(pages))
    if suffix == ".docx":
        doc = DocxDocument(str(path))
        paragraphs = [p.text for p in doc.paragraphs]
        return _clean_text("\n".join(paragraphs))
    if suffix == ".pptx":
        prs = Presentation(str(path))
        text_blocks: list[str] = []
        for slide in prs.slides:
            for shape in slide.shapes:
                if hasattr(shape, "text"):
                    text_blocks.append(shape.text)
        return _clean_text("\n".join(text_blocks))
    return ""


def chunk_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    if not text:
        return []

    words = text.split()
    if not words:
        return []

    chunks: list[str] = []
    start = 0
    step = max(1, chunk_size - chunk_overlap)

    while start < len(words):
        end = min(len(words), start + chunk_size)
        chunk = " ".join(words[start:end]).strip()
        if chunk:
            chunks.append(chunk)
        start += step

    return chunks


def build_chunks(paths: list[str], chunk_size: int, chunk_overlap: int) -> list[dict]:
    docs: list[dict] = []
    files = discover_files(paths)
    for file in files:
        text = read_file_content(file)
        for i, chunk in enumerate(chunk_text(text, chunk_size, chunk_overlap)):
            docs.append(
                {
                    "chunk_id": f"{file.stem}-{i}",
                    "source": str(file),
                    "chunk_index": i,
                    "text": chunk,
                }
            )
    return docs

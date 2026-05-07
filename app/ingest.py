from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import fitz  # PyMuPDF
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import CHUNK_OVERLAP, CHUNK_SIZE


@dataclass
class TextChunk:
    id: str
    text: str
    document_name: str
    page_number: int
    chunk_index: int


def _pdf_pages(pdf_path: Path) -> Iterable[tuple[int, str]]:
    with fitz.open(pdf_path) as doc:
        for page_idx, page in enumerate(doc, start=1):
            text = page.get_text("text")
            if text and text.strip():
                yield page_idx, text


def extract_chunks_from_pdf(pdf_path: Path) -> list[TextChunk]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks: list[TextChunk] = []
    for page_number, page_text in _pdf_pages(pdf_path):
        split_texts = splitter.split_text(page_text)
        for chunk_index, chunk_text in enumerate(split_texts):
            normalized = " ".join(chunk_text.split())
            if not normalized:
                continue
            digest = hashlib.md5(
                f"{pdf_path.name}:{page_number}:{chunk_index}:{normalized}".encode("utf-8")
            ).hexdigest()
            chunks.append(
                TextChunk(
                    id=digest,
                    text=normalized,
                    document_name=pdf_path.stem,
                    page_number=page_number,
                    chunk_index=chunk_index,
                )
            )

    return chunks

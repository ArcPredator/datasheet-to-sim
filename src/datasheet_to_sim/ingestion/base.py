"""Base ingestion models, SHA-256 audit hashing, and DocumentParser protocol."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Protocol

from pydantic import BaseModel, Field


class ParsedTable(BaseModel):
    """Single table extracted from a specific PDF page."""

    page_number: int
    table_index: int
    rows: list[list[str]]


class ParsedPage(BaseModel):
    """Text and tables extracted from a single 1-indexed PDF page."""

    page_number: int
    text: str
    tables: list[ParsedTable] = Field(default_factory=list)


class ParsedDocument(BaseModel):
    """Auditable representation of an ingested datasheet PDF."""

    source_path: str
    file_name: str
    file_size_bytes: int
    sha256: str
    parser_name: str
    page_count: int
    pages: list[ParsedPage]

    @property
    def full_text(self) -> str:
        parts = []
        for page in self.pages:
            parts.append(f"--- PAGE {page.page_number} ---\n{page.text}")
        return "\n\n".join(parts)

    def to_markdown_context(self) -> str:
        """Render pages and extracted tables into clean Markdown context for LLM extraction."""
        sections: list[str] = []
        for page in self.pages:
            sections.append(f"## Page {page.page_number}\n\n{page.text.strip()}")
            for tbl in page.tables:
                if not tbl.rows:
                    continue
                lines = ["| " + " | ".join(cell.replace("\n", " ") for cell in row) + " |" for row in tbl.rows]
                if len(lines) >= 1:
                    col_count = max(len(r) for r in tbl.rows)
                    sep = "| " + " | ".join("---" for _ in range(col_count)) + " |"
                    lines.insert(1, sep)
                sections.append(
                    f"### Table {tbl.table_index + 1} (Page {page.page_number})\n" + "\n".join(lines)
                )
        return "\n\n".join(sections)


class DocumentParser(Protocol):
    """Protocol implemented by PDF parser backends."""

    name: str

    def parse(self, pdf_path: Path) -> ParsedDocument:
        ...


def compute_sha256(file_path: Path) -> str:
    """Compute SHA-256 hex digest of a file in streaming chunks."""
    hasher = hashlib.sha256()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def load_parser(backend: str = "auto") -> DocumentParser:
    """Select PDF parser backend (`auto`, `pdfplumber`, or `docling`)."""
    from datasheet_to_sim.ingestion.docling_parser import DoclingParser, is_docling_available
    from datasheet_to_sim.ingestion.pdfplumber_parser import PdfPlumberParser

    normalized = backend.strip().lower()
    if normalized == "pdfplumber":
        return PdfPlumberParser()
    if normalized == "docling":
        return DoclingParser()
    if normalized == "auto":
        if is_docling_available():
            return DoclingParser()
        return PdfPlumberParser()
    raise ValueError(f"Unsupported parser backend '{backend}'. Choose: auto, pdfplumber, docling.")

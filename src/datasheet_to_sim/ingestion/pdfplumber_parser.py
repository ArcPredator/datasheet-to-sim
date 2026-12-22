"""Lightweight default PDF parser using pdfplumber (text + structured tables per page)."""

from __future__ import annotations

from pathlib import Path

import pdfplumber

from datasheet_to_sim.ingestion.base import (
    ParsedDocument,
    ParsedPage,
    ParsedTable,
    compute_sha256,
)


class PdfPlumberParser:
    """Extracts page-indexed text and tables without heavy ML model downloads."""

    name: str = "pdfplumber"

    def parse(self, pdf_path: Path) -> ParsedDocument:
        resolved = pdf_path.resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"Datasheet PDF not found: {resolved}")

        sha256 = compute_sha256(resolved)
        pages: list[ParsedPage] = []

        with pdfplumber.open(resolved) as pdf:
            for page_idx, page in enumerate(pdf.pages, start=1):
                text = page.extract_text(layout=False) or ""
                raw_tables = page.extract_tables() or []
                parsed_tables: list[ParsedTable] = []
                for tbl_idx, raw_table in enumerate(raw_tables):
                    cleaned_rows: list[list[str]] = []
                    for row in raw_table:
                        if row is None:
                            continue
                        cleaned = [(cell or "").strip() for cell in row]
                        if any(cleaned):
                            cleaned_rows.append(cleaned)
                    if cleaned_rows:
                        parsed_tables.append(
                            ParsedTable(
                                page_number=page_idx,
                                table_index=tbl_idx,
                                rows=cleaned_rows,
                            )
                        )
                pages.append(
                    ParsedPage(
                        page_number=page_idx,
                        text=text,
                        tables=parsed_tables,
                    )
                )

        return ParsedDocument(
            source_path=str(resolved),
            file_name=resolved.name,
            file_size_bytes=resolved.stat().st_size,
            sha256=sha256,
            parser_name=self.name,
            page_count=len(pages),
            pages=pages,
        )

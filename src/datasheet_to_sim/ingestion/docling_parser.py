"""Optional IBM Docling PDF parser adapter with true per-page provenance."""

from __future__ import annotations

import importlib.util
from collections import defaultdict
from pathlib import Path
from typing import Any

from datasheet_to_sim.ingestion.base import (
    ParsedDocument,
    ParsedPage,
    ParsedTable,
    compute_sha256,
)


def is_docling_available() -> bool:
    """Return True if optional `docling` extra is installed."""
    return importlib.util.find_spec("docling") is not None


def _extract_pages_from_docling_document(doc: Any) -> tuple[int, list[ParsedPage]]:
    """Build page-indexed `ParsedPage` objects from a Docling document preserving page provenance."""
    tables_by_page: dict[int, list[ParsedTable]] = defaultdict(list)
    max_page = max(1, len(getattr(doc, "pages", {}) or {}))

    for idx, table in enumerate(getattr(doc, "tables", []) or []):
        df = table.export_to_dataframe()
        rows = [list(map(str, df.columns))] + [
            [str(cell) for cell in row] for row in df.values.tolist()
        ]
        page_no = 1
        prov = getattr(table, "prov", None)
        if prov:
            page_no = int(getattr(prov[0], "page_no", 1) or 1)
        max_page = max(max_page, page_no)
        tables_by_page[page_no].append(ParsedTable(page_number=page_no, table_index=idx, rows=rows))

    # Extract per-page text: prefer Docling's native `export_to_markdown(page_no=p)`,
    # fall back to grouping `iterate_items()` by item provenance, then full markdown on page 1.
    page_texts: dict[int, str] = {}
    used_page_export = True
    for p in range(1, max_page + 1):
        try:
            page_texts[p] = str(doc.export_to_markdown(page_no=p) or "")
        except TypeError:
            used_page_export = False
            page_texts.clear()
            break

    if not used_page_export:
        iter_fn = getattr(doc, "iterate_items", None)
        if callable(iter_fn):
            by_page: dict[int, list[str]] = defaultdict(list)
            for item_tuple in iter_fn():
                item = item_tuple[0] if isinstance(item_tuple, tuple) else item_tuple
                txt = getattr(item, "text", None)
                if not txt:
                    continue
                prov = getattr(item, "prov", None)
                p_no = int(getattr(prov[0], "page_no", 1) or 1) if prov else 1
                max_page = max(max_page, p_no)
                by_page[p_no].append(str(txt))
            for p, parts in by_page.items():
                page_texts[p] = "\n".join(parts)

        if not page_texts:
            page_texts[1] = str(doc.export_to_markdown() or "")

    pages = [
        ParsedPage(
            page_number=p,
            text=page_texts.get(p, ""),
            tables=tables_by_page.get(p, []),
        )
        for p in range(1, max_page + 1)
    ]
    return max_page, pages


class DoclingParser:
    """Extracts structured Markdown and tables via IBM Docling when installed."""

    name: str = "docling"

    def parse(self, pdf_path: Path) -> ParsedDocument:
        if not is_docling_available():
            raise RuntimeError(
                "Docling backend requested, but `docling` is not installed. "
                "Install it with `pip install -e '.[docling]'` or use `--parser pdfplumber`."
            )

        from docling.document_converter import DocumentConverter  # type: ignore[import-not-found]

        resolved = pdf_path.resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"Datasheet PDF not found: {resolved}")

        sha256 = compute_sha256(resolved)
        converter = DocumentConverter()
        conv_result = converter.convert(resolved)
        page_count, pages = _extract_pages_from_docling_document(conv_result.document)

        return ParsedDocument(
            source_path=str(resolved),
            file_name=resolved.name,
            file_size_bytes=resolved.stat().st_size,
            sha256=sha256,
            parser_name=self.name,
            page_count=page_count,
            pages=pages,
        )

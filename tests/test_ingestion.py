"""Tests for PDF ingestion, SHA-256 hashing, and table extraction."""

from __future__ import annotations

from pathlib import Path

from datasheet_to_sim.ingestion.base import compute_sha256, load_parser
from datasheet_to_sim.ingestion.docling_parser import _extract_pages_from_docling_document

SAMPLES_DIR = Path(__file__).resolve().parent.parent / "samples"


def test_pdfplumber_ingests_sample_datasheet() -> None:
    pdf_path = SAMPLES_DIR / "dc3590_24v_datasheet.pdf"
    parser = load_parser("pdfplumber")
    doc = parser.parse(pdf_path)

    assert doc.file_name == "dc3590_24v_datasheet.pdf"
    assert doc.page_count == 2
    assert len(doc.sha256) == 64
    assert doc.sha256 == compute_sha256(pdf_path)
    assert "Nominal voltage" in doc.full_text
    assert "Thermal resistance" in doc.full_text
    md = doc.to_markdown_context()
    assert "## Page 1" in md
    assert "## Page 2" in md


def test_docling_parser_preserves_multi_page_provenance() -> None:
    """P2 regression: multi-page Docling docs must produce distinct ParsedPage objects per page."""
    class _FakeProv:
        def __init__(self, page_no: int) -> None:
            self.page_no = page_no

    class _FakeDf:
        columns = ["Param", "Value"]

        class _Values:
            def tolist(self) -> list[list[str]]:
                return [["R_th", "8.2 K/W"]]

        values = _Values()

    class _FakeTable:
        prov = [_FakeProv(2)]

        def export_to_dataframe(self) -> _FakeDf:
            return _FakeDf()

    class _FakeDoc:
        pages = {1: object(), 2: object()}
        tables = [_FakeTable()]

        def export_to_markdown(self, page_no: int | None = None) -> str:
            if page_no == 1:
                return "Page 1 electrical specs"
            if page_no == 2:
                return "Page 2 thermal specs"
            return "Combined"

    page_count, pages = _extract_pages_from_docling_document(_FakeDoc())
    assert page_count == 2
    assert len(pages) == 2
    assert pages[0].page_number == 1 and "electrical" in pages[0].text and len(pages[0].tables) == 0
    assert pages[1].page_number == 2 and "thermal" in pages[1].text and len(pages[1].tables) == 1
    assert pages[1].tables[0].page_number == 2

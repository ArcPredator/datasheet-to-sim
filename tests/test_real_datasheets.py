"""Regression tests against unmodified real-world manufacturer catalog PDFs (FAULHABER & maxon)."""

from __future__ import annotations

from pathlib import Path

import pytest

from datasheet_to_sim.core.types import AuditStatus
from datasheet_to_sim.ingestion.base import load_parser
from datasheet_to_sim.models.dc_motor import DcMotorPlugin
from datasheet_to_sim.pipeline import run_pipeline

REAL_DIR = Path(__file__).resolve().parent.parent / "samples" / "real"
FAULHABER_PDF = REAL_DIR / "faulhaber_2342_cr.pdf"
MAXON_PDF = REAL_DIR / "maxon_re35.pdf"


@pytest.mark.skipif(not FAULHABER_PDF.is_file(), reason="Vendor PDF not present (run scripts/fetch_real_samples.py)")
def test_real_faulhaber_2342_cr_024cr_extraction_and_simulation(tmp_path: Path) -> None:
    pdf_path = FAULHABER_PDF
    res = run_pipeline(
        pdf_path=pdf_path,
        output_dir=tmp_path / "fh_024",
        model_type="dc_motor",
        variant="024 CR",
        extractor_provider="deterministic",
        export_matlab=True,
        generate_report=True,
    )
    assert "024 CR" in res.audit.component_name
    assert res.spec["nominal_voltage"]["value"] == pytest.approx(24.0)
    assert res.spec["terminal_resistance"]["value"] == pytest.approx(7.14)
    assert res.spec["terminal_inductance"]["value"] == pytest.approx(264.0)
    assert res.spec["no_load_speed"]["value"] == pytest.approx(7870.0)
    assert res.spec["torque_constant"]["value"] == pytest.approx(28.6)
    assert res.spec["speed_constant"]["value"] == pytest.approx(334.0)
    # Real manufacturer catalog values must never trigger FAIL (PASS or minor real-world rounding WARN)
    assert res.audit.overall_status in (AuditStatus.PASS, AuditStatus.WARN)
    assert res.audit.fail_count == 0
    assert res.simulation is not None
    assert res.report_pdf is not None and res.report_pdf.is_file()


@pytest.mark.skipif(not FAULHABER_PDF.is_file(), reason="Vendor PDF not present (run scripts/fetch_real_samples.py)")
def test_real_faulhaber_variant_switching_48v_thousands_space() -> None:
    plugin = DcMotorPlugin()
    doc = load_parser("pdfplumber").parse(FAULHABER_PDF)
    spec_48 = plugin.extract_deterministic(doc, variant="048 CR")
    assert spec_48.nominal_voltage.value == pytest.approx(48.0)
    # "1 130 µH" has a European thin-space thousands separator
    assert spec_48.terminal_inductance.value == pytest.approx(1130.0)
    assert spec_48.torque_constant.value == pytest.approx(59.1)


@pytest.mark.skipif(not MAXON_PDF.is_file(), reason="Vendor PDF not present (run scripts/fetch_real_samples.py)")
def test_real_maxon_re35_multi_variant_and_alias_order_number(tmp_path: Path) -> None:
    pdf_path = MAXON_PDF
    res = run_pipeline(
        pdf_path=pdf_path,
        output_dir=tmp_path / "mx_273755",
        model_type="dc_motor",
        variant="273755",
        extractor_provider="deterministic",
        export_matlab=True,
        generate_report=True,
    )
    assert "273755" in res.audit.component_name
    assert res.spec["nominal_voltage"]["value"] == pytest.approx(48.0)
    assert res.spec["terminal_resistance"]["value"] == pytest.approx(3.09)
    assert res.spec["torque_constant"]["value"] == pytest.approx(62.2)
    assert res.spec["speed_constant"]["value"] == pytest.approx(154.0)
    assert res.audit.overall_status in (AuditStatus.PASS, AuditStatus.WARN)
    assert res.audit.fail_count == 0
    assert res.simulation is not None
    assert res.report_pdf is not None and res.report_pdf.is_file()

    # Verify alias order number (2nd row 285788 = same column as 273755)
    plugin = DcMotorPlugin()
    doc = load_parser("pdfplumber").parse(pdf_path)
    spec_alias = plugin.extract_deterministic(doc, variant="285788")
    assert spec_alias.terminal_resistance.value == pytest.approx(3.09)
    assert spec_alias.torque_constant.value == pytest.approx(62.2)

    # Verify unknown variant raises descriptive ValueError listing available options
    with pytest.raises(ValueError, match="Available variants"):
        plugin.extract_deterministic(doc, variant="999999")

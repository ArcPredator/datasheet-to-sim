"""Tests for DC-motor extraction, crash guards, thermal R(T) audit & deterministic physics consistency."""

from __future__ import annotations

from pathlib import Path

import pytest

from datasheet_to_sim.core.types import AuditStatus, MeasuredValue
from datasheet_to_sim.core.units import UnitValidationError
from datasheet_to_sim.ingestion.base import load_parser
from datasheet_to_sim.models.dc_motor import DcMotorPlugin, normalize_dc_motor

SAMPLES_DIR = Path(__file__).resolve().parent.parent / "samples"


def test_healthy_motor_datasheet_passes_all_physics_checks() -> None:
    plugin = DcMotorPlugin()
    doc = load_parser("pdfplumber").parse(SAMPLES_DIR / "dc3590_24v_datasheet.pdf")
    spec = plugin.extract_deterministic(doc)

    assert spec.component_name == "DC-3590-24V"
    assert spec.part_number == "AD-3590-24-GB"
    assert spec.nominal_voltage.source_page == 1
    assert spec.thermal_resistance_housing_ambient is not None
    assert spec.thermal_resistance_housing_ambient.source_page == 2

    report = plugin.audit(spec, document=doc, extractor_name="deterministic")
    assert report.overall_status == AuditStatus.PASS
    assert len(report.checks) in (9, 10)
    assert report.fail_count == 0
    assert report.warn_count == 0


def test_faulty_motor_datasheet_triggers_fail_audit() -> None:
    plugin = DcMotorPlugin()
    doc = load_parser("pdfplumber").parse(SAMPLES_DIR / "faulty_dc_motor_datasheet.pdf")
    spec = plugin.extract_deterministic(doc)
    report = plugin.audit(spec, document=doc, extractor_name="deterministic")

    assert report.overall_status == AuditStatus.FAIL
    failed_ids = {c.check_id for c in report.checks if c.status == AuditStatus.FAIL}
    assert {"CHK-02", "CHK-04", "CHK-05", "CHK-07", "CHK-08"}.issubset(failed_ids)


def test_moderate_discrepancy_triggers_warn_not_fail() -> None:
    plugin = DcMotorPlugin()
    doc = load_parser("pdfplumber").parse(SAMPLES_DIR / "dc3590_24v_datasheet.pdf")
    spec = plugin.extract_deterministic(doc)
    spec.mechanical_time_constant = MeasuredValue(value=4.18, unit="ms", source_page=1)
    report = plugin.audit(spec, document=doc, extractor_name="deterministic")

    assert report.overall_status == AuditStatus.WARN
    chk5 = next(c for c in report.checks if c.check_id == "CHK-05")
    assert chk5.status == AuditStatus.WARN


def test_non_positive_core_parameters_return_clean_fail_without_crashing(tmp_path: Path) -> None:
    """P1 regression: R <= 0 or L <= 0 must return AuditReport(FAIL), never ZeroDivisionError."""
    plugin = DcMotorPlugin()
    doc = load_parser("pdfplumber").parse(SAMPLES_DIR / "dc3590_24v_datasheet.pdf")
    spec = plugin.extract_deterministic(doc)
    spec.terminal_resistance = MeasuredValue(value=0.0, unit="Ohm", source_page=1)

    report = plugin.audit(spec, document=doc, extractor_name="deterministic")
    assert report.overall_status == AuditStatus.FAIL
    assert len(report.checks) == 1
    assert report.checks[0].check_id == "CHK-01"
    assert report.checks[0].status == AuditStatus.FAIL

    with pytest.raises(ValueError, match="non-positive"):
        plugin.simulate(spec, output_dir=tmp_path)


def test_thermal_pint_units_and_hot_resistance_chk10_audit() -> None:
    """P1 regression: max_winding_temperature goes through Pint & CHK-10 checks hot R(T) thermal safety."""
    plugin = DcMotorPlugin()
    doc = load_parser("pdfplumber").parse(SAMPLES_DIR / "dc3590_24v_datasheet.pdf")
    spec = plugin.extract_deterministic(doc)

    # Kelvin and Fahrenheit convert cleanly to degC via Pint
    spec.max_winding_temperature = MeasuredValue(value=398.15, unit="K", source_page=2)
    si_k, _, _ = normalize_dc_motor(spec)
    assert si_k.T_max_c == pytest.approx(125.0, abs=1e-2)

    spec.max_winding_temperature = MeasuredValue(value=257.0, unit="°F", source_page=2)
    si_f, _, _ = normalize_dc_motor(spec)
    assert si_f.T_max_c == pytest.approx(125.0, abs=1e-2)

    # Bare "C" (Coulomb) must be rejected by Pint
    spec.max_winding_temperature = MeasuredValue(value=125.0, unit="C", source_page=2)
    with pytest.raises(UnitValidationError):
        normalize_dc_motor(spec)

    # Severe thermal overload (tiny T_max = 40 °C) must trigger CHK-10 FAIL
    spec.max_winding_temperature = MeasuredValue(value=40.0, unit="°C", source_page=2)
    rep_over = plugin.audit(spec, document=doc, extractor_name="deterministic")
    chk10 = next(c for c in rep_over.checks if c.check_id == "CHK-10")
    assert chk10.status == AuditStatus.FAIL
    assert rep_over.overall_status == AuditStatus.FAIL


def test_optional_non_positive_and_dimensionless_efficiency_guards() -> None:
    """Round-2 P0/P1 regression: optional params validated in CHK-01 and max_efficiency routed through Pint."""
    plugin = DcMotorPlugin()
    doc = load_parser("pdfplumber").parse(SAMPLES_DIR / "dc3590_24v_datasheet.pdf")

    # Bad unit on max_efficiency must fail strictly via Pint
    spec_bad_unit = plugin.extract_deterministic(doc)
    spec_bad_unit.max_efficiency = MeasuredValue(value=85.0, unit="Ohm", source_page=1)
    with pytest.raises(UnitValidationError):
        normalize_dc_motor(spec_bad_unit)

    # Negative thermal resistance must fail CHK-01 cleanly
    spec_neg_rth = plugin.extract_deterministic(doc)
    spec_neg_rth.thermal_resistance_winding_housing = MeasuredValue(value=-5.0, unit="K/W", source_page=2)
    rep_rth = plugin.audit(spec_neg_rth, document=doc, extractor_name="deterministic")
    assert rep_rth.overall_status == AuditStatus.FAIL
    assert rep_rth.checks[0].check_id == "CHK-01"
    assert rep_rth.checks[0].status == AuditStatus.FAIL

    # Efficiency > 100% must fail CHK-01 cleanly
    spec_bad_eta = plugin.extract_deterministic(doc)
    spec_bad_eta.max_efficiency = MeasuredValue(value=120.0, unit="%", source_page=1)
    rep_eta = plugin.audit(spec_bad_eta, document=doc, extractor_name="deterministic")
    assert rep_eta.overall_status == AuditStatus.FAIL
    assert rep_eta.checks[0].check_id == "CHK-01"

    # Negative no-load current must fail CHK-01 cleanly
    spec_neg_i0 = plugin.extract_deterministic(doc)
    spec_neg_i0.no_load_current = MeasuredValue(value=-10.0, unit="mA", source_page=1)
    rep_i0 = plugin.audit(spec_neg_i0, document=doc, extractor_name="deterministic")
    assert rep_i0.overall_status == AuditStatus.FAIL
    assert rep_i0.checks[0].check_id == "CHK-01"


def test_thermal_runaway_uses_none_not_999_sentinel() -> None:
    """Round-2 P1 regression: thermal runaway (1 - alpha*I^2*R*R_th <= 0) must not emit fake 999 °C."""
    plugin = DcMotorPlugin()
    doc = load_parser("pdfplumber").parse(SAMPLES_DIR / "dc3590_24v_datasheet.pdf")
    spec = plugin.extract_deterministic(doc)
    spec.thermal_resistance_housing_ambient = MeasuredValue(value=500.0, unit="K/W", source_page=2)

    rep = plugin.audit(spec, document=doc, extractor_name="deterministic")
    chk10 = next(c for c in rep.checks if c.check_id == "CHK-10")
    assert chk10.status == AuditStatus.FAIL
    assert chk10.computed_value is None
    assert chk10.relative_error_pct is None
    assert "runaway" in chk10.notes.lower()

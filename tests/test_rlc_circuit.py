"""Tests for the Series RLC Filter / Resonant Network plugin (audit, crash guard, step ODE, Bode, MATLAB, Typst PDF)."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
from typer.testing import CliRunner

from datasheet_to_sim.cli import app
from datasheet_to_sim.core.types import AuditStatus, MeasuredValue
from datasheet_to_sim.core.units import UnitValidationError
from datasheet_to_sim.ingestion.base import load_parser
from datasheet_to_sim.models.rlc_circuit import (
    RlcCircuitPlugin,
    RlcCircuitSpec,
    normalize_rlc_circuit,
)
from datasheet_to_sim.pipeline import run_pipeline

SAMPLES_DIR = Path(__file__).resolve().parent.parent / "samples"
runner = CliRunner()


def test_verified_rlc_datasheet_passes_all_7_checks_and_bode_matches_theory(tmp_path: Path) -> None:
    out_dir = tmp_path / "rlc_pass"
    res = run_pipeline(
        pdf_path=SAMPLES_DIR / "rlc_emi_filter_datasheet.pdf",
        output_dir=out_dir,
        model_type="rlc_circuit",
        extractor_provider="deterministic",
        export_matlab=True,
        generate_report=True,
    )
    assert res.audit.overall_status == AuditStatus.PASS
    assert len(res.audit.checks) == 7
    assert res.audit.fail_count == 0
    assert res.simulation is not None

    # Analytical verification of f_0, Z_0, zeta, Q, and step overshoot M_p
    r, l_h, c_f = 4.70, 10e-3, 47e-6
    f0_exact = 1.0 / (2.0 * math.pi * math.sqrt(l_h * c_f))
    zeta_exact = (r / 2.0) * math.sqrt(c_f / l_h)
    mp_exact = 100.0 * math.exp(-math.pi * zeta_exact / math.sqrt(1.0 - zeta_exact**2))
    u2_lp = (1.0 - 2.0 * zeta_exact**2) + math.sqrt((1.0 - 2.0 * zeta_exact**2) ** 2 + 1.0)
    fc_exact = f0_exact * math.sqrt(u2_lp)

    assert res.simulation.kpis["damping_regime"] == "underdamped"
    assert res.simulation.kpis["natural_frequency_Hz"] == pytest.approx(f0_exact, rel=1e-3)
    assert res.simulation.kpis["step_overshoot_pct"] == pytest.approx(mp_exact, rel=0.015)
    assert res.simulation.kpis["lowpass_cutoff_minus3dB_Hz"] == pytest.approx(fc_exact, rel=1e-2)
    assert res.simulation.kpis["bode_peak_gain_dB"] > 9.0
    assert (out_dir / "rlc_step_response.png").is_file()
    assert (out_dir / "rlc_bode_diagram.png").is_file()
    assert (out_dir / "simulate_rlc_circuit.m").is_file()
    assert res.report_pdf is not None and res.report_pdf.is_file()


def test_faulty_rlc_nf_vs_uf_prefix_error_triggers_fail_and_blocks_sim(tmp_path: Path) -> None:
    out_dir = tmp_path / "rlc_fail"
    cli_res = runner.invoke(
        app,
        [
            "run",
            str(SAMPLES_DIR / "faulty_rlc_filter_datasheet.pdf"),
            "--model",
            "rlc_circuit",
            "--extractor",
            "deterministic",
            "--out",
            str(out_dir),
            "--strict",
        ],
    )
    assert cli_res.exit_code == 2
    assert (out_dir / "report.pdf").is_file()
    assert not (out_dir / "simulation_kpis.json").exists()


def test_overdamped_rlc_has_zero_overshoot(tmp_path: Path) -> None:
    plugin = RlcCircuitPlugin()
    spec = RlcCircuitSpec(
        component_name="Overdamped-RC-Dominated",
        resistance=MeasuredValue(value=100.0, unit="Ohm"),
        inductance=MeasuredValue(value=10.0, unit="mH"),
        capacitance=MeasuredValue(value=47.0, unit="uF"),
        step_voltage=MeasuredValue(value=12.0, unit="V"),
    )
    sim = plugin.simulate(spec, output_dir=tmp_path)
    assert sim.kpis["damping_regime"] == "overdamped"
    assert sim.kpis["damping_ratio_zeta"] > 1.0
    assert sim.kpis["step_overshoot_pct"] == pytest.approx(0.0, abs=0.05)


def test_butterworth_rlc_lowpass_cutoff_equals_f0_and_differs_from_bandpass_bw(tmp_path: Path) -> None:
    """P1 regression: low-pass -3 dB cutoff != series-resonant bandpass bandwidth R/(2*pi*L)."""
    plugin = RlcCircuitPlugin()
    # Butterworth: zeta = 1/sqrt(2) -> R = sqrt(2 * L / C)
    l_h = 10e-3
    c_f = 10e-6
    r_bw = math.sqrt(2.0 * l_h / c_f)
    f0 = 1.0 / (2.0 * math.pi * math.sqrt(l_h * c_f))
    spec = RlcCircuitSpec(
        component_name="Butterworth-2nd-Order",
        resistance=MeasuredValue(value=r_bw, unit="Ohm"),
        inductance=MeasuredValue(value=10.0, unit="mH"),
        capacitance=MeasuredValue(value=10.0, unit="uF"),
        step_voltage=MeasuredValue(value=10.0, unit="V"),
    )
    sim = plugin.simulate(spec, output_dir=tmp_path)
    assert sim.kpis["lowpass_cutoff_minus3dB_Hz"] == pytest.approx(f0, rel=1e-2)
    assert sim.kpis["lowpass_cutoff_analytical_Hz"] == pytest.approx(f0, rel=1e-4)
    assert sim.kpis["series_resonant_bandpass_bw_Hz"] == pytest.approx(f0 * math.sqrt(2.0), rel=1e-2)


def test_rlc_non_positive_elements_return_clean_fail_without_crashing(tmp_path: Path) -> None:
    """P1 regression: C <= 0 or L <= 0 must return AuditReport(FAIL), never ValueError/ZeroDivisionError."""
    plugin = RlcCircuitPlugin()
    doc = load_parser("pdfplumber").parse(SAMPLES_DIR / "rlc_emi_filter_datasheet.pdf")
    spec = RlcCircuitSpec(
        component_name="Invalid-Neg-Cap",
        resistance=MeasuredValue(value=4.7, unit="Ohm"),
        inductance=MeasuredValue(value=10.0, unit="mH"),
        capacitance=MeasuredValue(value=-47.0, unit="uF"),
    )
    report = plugin.audit(spec, document=doc, extractor_name="deterministic")
    assert report.overall_status == AuditStatus.FAIL
    assert len(report.checks) == 1
    assert report.checks[0].check_id == "CHK-01"
    assert report.checks[0].status == AuditStatus.FAIL

    with pytest.raises(ValueError, match="non-positive"):
        plugin.simulate(spec, output_dir=tmp_path)


def test_overdamped_chk07_uses_absolute_pp_tolerance_and_monotone_bode(tmp_path: Path) -> None:
    """Round-2 P1 regression: overdamped RLC must not blow up CHK-07 (1e13%) or report f0/100 Bode peak."""
    plugin = RlcCircuitPlugin()
    doc = load_parser("pdfplumber").parse(SAMPLES_DIR / "rlc_emi_filter_datasheet.pdf")

    # Small datasheet rounding overshoot (0.1%) on overdamped filter -> PASS (abs <= 0.5 pp)
    spec_ok = RlcCircuitSpec(
        component_name="Overdamped-Pass",
        resistance=MeasuredValue(value=100.0, unit="Ohm"),
        inductance=MeasuredValue(value=10.0, unit="mH"),
        capacitance=MeasuredValue(value=47.0, unit="uF"),
        overshoot_pct=MeasuredValue(value=0.1, unit="%"),
    )
    rep_ok = plugin.audit(spec_ok, document=doc, extractor_name="deterministic")
    chk7_ok = next(c for c in rep_ok.checks if c.check_id == "CHK-07")
    assert chk7_ok.status == AuditStatus.PASS
    assert chk7_ok.relative_error_pct == pytest.approx(0.1, abs=1e-6)

    # Real contradiction (5.0% overshoot claimed for overdamped filter) -> FAIL
    spec_bad = spec_ok.model_copy(update={"overshoot_pct": MeasuredValue(value=5.0, unit="%")})
    rep_bad = plugin.audit(spec_bad, document=doc, extractor_name="deterministic")
    chk7_bad = next(c for c in rep_bad.checks if c.check_id == "CHK-07")
    assert chk7_bad.status == AuditStatus.FAIL

    # Monotone Bode peak reporting (both overdamped and Butterworth)
    sim = plugin.simulate(spec_ok, output_dir=tmp_path)
    assert sim.kpis["bode_peak_gain_dB"] == pytest.approx(0.0, abs=1e-9)
    assert sim.kpis["bode_peak_freq_Hz"] == "none (monotone)"


def test_rlc_dimensionless_unit_rejection_and_optional_chk01_guards() -> None:
    """Round-2 P0/P1 regression: zeta/Q/overshoot go through Pint and negative optional params fail CHK-01."""
    plugin = RlcCircuitPlugin()
    doc = load_parser("pdfplumber").parse(SAMPLES_DIR / "rlc_emi_filter_datasheet.pdf")

    spec_bad_unit = RlcCircuitSpec(
        component_name="Bad-Zeta-Unit",
        resistance=MeasuredValue(value=4.7, unit="Ohm"),
        inductance=MeasuredValue(value=10.0, unit="mH"),
        capacitance=MeasuredValue(value=47.0, unit="uF"),
        damping_ratio=MeasuredValue(value=0.16, unit="Ohm"),
    )
    with pytest.raises(UnitValidationError):
        normalize_rlc_circuit(spec_bad_unit)

    spec_neg_q = RlcCircuitSpec(
        component_name="Neg-Q",
        resistance=MeasuredValue(value=4.7, unit="Ohm"),
        inductance=MeasuredValue(value=10.0, unit="mH"),
        capacitance=MeasuredValue(value=47.0, unit="uF"),
        quality_factor=MeasuredValue(value=-3.1, unit="-"),
    )
    rep = plugin.audit(spec_neg_q, document=doc, extractor_name="deterministic")
    assert rep.overall_status == AuditStatus.FAIL
    assert rep.checks[0].check_id == "CHK-01"

"""Tests for DC-motor ODE simulation accuracy, stiff inrush peak capture & hot R(T) thermal estimate."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from datasheet_to_sim.core.types import MeasuredValue
from datasheet_to_sim.ingestion.base import load_parser
from datasheet_to_sim.models.dc_motor import DcMotorPlugin, normalize_dc_motor

SAMPLES_DIR = Path(__file__).resolve().parent.parent / "samples"


def test_ode_simulation_matches_analytical_steady_states(tmp_path: Path) -> None:
    plugin = DcMotorPlugin()
    doc = load_parser("pdfplumber").parse(SAMPLES_DIR / "dc3590_24v_datasheet.pdf")
    spec = plugin.extract_deterministic(doc)
    si, _, _ = normalize_dc_motor(spec)

    sim = plugin.simulate(spec, output_dir=tmp_path, export_matlab=True)

    denom = si.R * si.b + si.k_t * si.k_e
    expected_noload_rpm = ((si.k_t * si.U_n) / denom) * 60.0 / (2.0 * math.pi)
    expected_loaded_rpm = ((si.k_t * si.U_n - si.R * (si.M_n or 0.0)) / denom) * 60.0 / (2.0 * math.pi)
    expected_loaded_i = (si.b * si.U_n + si.k_e * (si.M_n or 0.0)) / denom

    assert sim.kpis["noload_steady_speed_rpm"] == pytest.approx(expected_noload_rpm, rel=1e-3)
    assert sim.kpis["loaded_steady_speed_rpm"] == pytest.approx(expected_loaded_rpm, rel=1e-3)
    assert sim.kpis["loaded_steady_current_A"] == pytest.approx(expected_loaded_i, rel=2e-3)
    assert sim.kpis["rise_time_63pct_ms"] == pytest.approx(sim.kpis["mechanical_time_constant_ms"], rel=0.12)

    # Hot copper resistance R(T) must yield a strictly higher winding temperature than cold R_25
    if si.R_th1 is not None and si.R_th2 is not None:
        cold_t = 25.0 + (expected_loaded_i**2) * si.R * (si.R_th1 + si.R_th2)
        assert sim.kpis["est_steady_winding_temp_hot_R_C"] > cold_t

    assert (tmp_path / "step_and_load_response.png").is_file()
    assert (tmp_path / "torque_speed_characteristic.png").is_file()
    assert (tmp_path / "step_response.csv").is_file()
    matlab_script = tmp_path / "simulate_dc_motor.m"
    assert matlab_script.is_file()
    assert "sys = ss(A, B, C, D);" in matlab_script.read_text(encoding="utf-8")


def test_stiff_motor_inrush_peak_is_not_undersampled(tmp_path: Path) -> None:
    """P1 regression: when tau_m / tau_e > 500, dual-timescale integration still resolves true i_peak_inrush."""
    plugin = DcMotorPlugin()
    doc = load_parser("pdfplumber").parse(SAMPLES_DIR / "dc3590_24v_datasheet.pdf")
    spec = plugin.extract_deterministic(doc)
    # Shrink inductance to 3 uH -> tau_e ~ 5 us while tau_m ~ 3.8 ms (stiff ratio ~ 760:1!)
    spec.terminal_inductance = MeasuredValue(value=3.0, unit="uH", source_page=1)
    si, _, _ = normalize_dc_motor(spec)

    sim = plugin.simulate(spec, output_dir=tmp_path)
    i_stall = si.U_n / si.R
    assert sim.kpis["timescale_ratio_tau_m_over_tau_e"] > 500.0
    # True electrical peak on a 760:1 stiff motor reaches > 97% of U_N / R before rotor accelerates
    assert sim.kpis["inrush_peak_current_A"] > 0.97 * i_stall

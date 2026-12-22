"""Series RLC Filter / Resonant Network plugin: schema, deterministic extractor, physics audit, SciPy step + Bode plot & MATLAB export."""

from __future__ import annotations

import csv
import math
import re
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
from pydantic import BaseModel, Field
from scipy.integrate import solve_ivp

from datasheet_to_sim.core.types import (
    AuditCheck,
    AuditReport,
    AuditStatus,
    MeasuredValue,
    NormalizedParameter,
    SimulationArtifact,
    SimulationResult,
)
from datasheet_to_sim.core.units import (
    convert_dimensionless_fraction,
    convert_percentage,
    convert_to_target,
)
from datasheet_to_sim.ingestion.base import ParsedDocument

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


class RlcCircuitSpec(BaseModel):
    """Strict datasheet specification for a Series RLC Low-Pass Filter / Resonant Power Stage."""

    component_name: str = Field(..., min_length=1, description="Filter / network model designation.")
    manufacturer: str | None = Field(default=None, description="Manufacturer name if stated.")
    part_number: str | None = Field(default=None, description="Part / order number if stated.")

    # Core passive elements
    resistance: MeasuredValue = Field(..., description="Series / winding ESR resistance R.")
    inductance: MeasuredValue = Field(..., description="Series inductance L.")
    capacitance: MeasuredValue = Field(..., description="Shunt capacitance C.")

    # Optional operating & cross-check specs
    step_voltage: MeasuredValue | None = Field(default=None, description="Nominal DC input step voltage U_in.")
    resonant_frequency: MeasuredValue | None = Field(default=None, description="Natural resonant frequency f_0.")
    characteristic_impedance: MeasuredValue | None = Field(
        default=None, description="Characteristic impedance Z_0 = sqrt(L/C)."
    )
    damping_ratio: MeasuredValue | None = Field(default=None, description="Damping ratio zeta (dimensionless).")
    quality_factor: MeasuredValue | None = Field(default=None, description="Quality factor Q (dimensionless).")
    bandwidth: MeasuredValue | None = Field(
        default=None,
        description="Series-resonant -3 dB bandpass bandwidth df = R/(2*pi*L) = f_0/Q (not low-pass cutoff).",
    )
    overshoot_pct: MeasuredValue | None = Field(default=None, description="Step overshoot M_p (%).")


class RlcSiParams(BaseModel):
    """Canonical SI-unit parameters derived strictly from RlcCircuitSpec."""

    R: float  # Ohm
    L: float  # H
    C: float  # F
    U_step: float = 24.0  # V

    f_0: float | None = None  # Hz
    Z_0: float | None = None  # Ohm
    zeta: float | None = None  # 1
    Q: float | None = None  # 1
    bandwidth_hz: float | None = None  # Hz
    overshoot_pct: float | None = None  # %


_RLC_LABEL_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("step_voltage", re.compile(r"(?:nominal|step|input)\s*voltage|nennspannung", re.I)),
    ("resistance", re.compile(r"(?:series|dc|esr|total)?\s*resistance|widerstand", re.I)),
    ("inductance", re.compile(r"(?:series|filter)?\s*inductance|induktivit", re.I)),
    ("capacitance", re.compile(r"(?:shunt|filter|load)?\s*capacitance|kapazit", re.I)),
    ("resonant_frequency", re.compile(r"(?:natural\s*)?resonant\s*frequency|resonanzfrequenz", re.I)),
    ("characteristic_impedance", re.compile(r"characteristic\s*impedance|wellenwiderstand|kennimpedanz", re.I)),
    ("damping_ratio", re.compile(r"damping\s*(?:ratio|factor)|d[aä]mpfungsgrad", re.I)),
    ("quality_factor", re.compile(r"quality\s*factor|g[uü]tefaktor", re.I)),
    ("bandwidth", re.compile(r"(?:resonant\s*)?bandwidth|bandbreite", re.I)),
    ("overshoot_pct", re.compile(r"(?:step\s*)?overshoot|[uü]berschwing", re.I)),
]


def normalize_rlc_circuit(spec: RlcCircuitSpec) -> tuple[RlcSiParams, list[NormalizedParameter], list[str]]:
    """Strictly normalize all extracted RLC parameters to SI units via Pint."""
    params_list: list[NormalizedParameter] = []
    warnings: list[str] = []

    def add_param(
        key: str,
        label: str,
        symbol: str,
        mv: MeasuredValue,
        si_val: float,
        si_unit: str,
    ) -> float:
        params_list.append(
            NormalizedParameter(
                key=key,
                label=label,
                symbol=symbol,
                raw_value=mv.value,
                raw_unit=mv.unit,
                si_value=si_val,
                si_unit=si_unit,
                source_page=mv.source_page,
                source_quote=mv.source_quote,
            )
        )
        return si_val

    R = add_param(
        "resistance", "Series resistance", "R",
        spec.resistance,
        convert_to_target(spec.resistance.value, spec.resistance.unit, "ohm"),
        "Ohm",
    )
    L = add_param(
        "inductance", "Series inductance", "L",
        spec.inductance,
        convert_to_target(spec.inductance.value, spec.inductance.unit, "henry"),
        "H",
    )
    C = add_param(
        "capacitance", "Shunt capacitance", "C",
        spec.capacitance,
        convert_to_target(spec.capacitance.value, spec.capacitance.unit, "farad"),
        "F",
    )

    if spec.step_voltage is not None:
        U_step = add_param(
            "step_voltage", "Nominal input voltage", "U_in",
            spec.step_voltage,
            convert_to_target(spec.step_voltage.value, spec.step_voltage.unit, "volt"),
            "V",
        )
    else:
        U_step = 24.0
        warnings.append("Nominal step voltage not stated in datasheet; simulating with default U_in = 24.0 V.")

    f_0 = None
    if spec.resonant_frequency is not None:
        f_0 = add_param(
            "resonant_frequency", "Resonant frequency", "f_0",
            spec.resonant_frequency,
            convert_to_target(spec.resonant_frequency.value, spec.resonant_frequency.unit, "hertz"),
            "Hz",
        )
    Z_0 = None
    if spec.characteristic_impedance is not None:
        Z_0 = add_param(
            "characteristic_impedance", "Characteristic impedance", "Z_0",
            spec.characteristic_impedance,
            convert_to_target(spec.characteristic_impedance.value, spec.characteristic_impedance.unit, "ohm"),
            "Ohm",
        )
    zeta = None
    if spec.damping_ratio is not None:
        zeta = add_param(
            "damping_ratio", "Damping ratio", "zeta",
            spec.damping_ratio,
            convert_dimensionless_fraction(spec.damping_ratio.value, spec.damping_ratio.unit),
            "1",
        )
    Q = None
    if spec.quality_factor is not None:
        Q = add_param(
            "quality_factor", "Quality factor", "Q",
            spec.quality_factor,
            convert_dimensionless_fraction(spec.quality_factor.value, spec.quality_factor.unit),
            "1",
        )
    bw = None
    if spec.bandwidth is not None:
        bw = add_param(
            "bandwidth", "Resonant bandwidth", "df",
            spec.bandwidth,
            convert_to_target(spec.bandwidth.value, spec.bandwidth.unit, "hertz"),
            "Hz",
        )
    mp = None
    if spec.overshoot_pct is not None:
        mp = add_param(
            "overshoot_pct", "Step overshoot", "M_p",
            spec.overshoot_pct,
            convert_percentage(spec.overshoot_pct.value, spec.overshoot_pct.unit),
            "%",
        )

    si = RlcSiParams(
        R=R,
        L=L,
        C=C,
        U_step=U_step,
        f_0=f_0,
        Z_0=Z_0,
        zeta=zeta,
        Q=Q,
        bandwidth_hz=bw,
        overshoot_pct=mp,
    )
    return si, params_list, warnings


def _rel_check(
    check_id: str,
    name: str,
    formula: str,
    ds_val: float,
    calc_val: float,
    unit: str,
    warn_pct: float = 4.0,
    fail_pct: float = 12.0,
) -> AuditCheck:
    denom = max(abs(calc_val), 1e-12)
    rel_err = abs(ds_val - calc_val) / denom * 100.0
    if rel_err <= warn_pct:
        status = AuditStatus.PASS
        notes = f"Matches analytical RLC identity (delta {rel_err:.2f}% <= {warn_pct:.1f}%)."
    elif rel_err <= fail_pct:
        status = AuditStatus.WARN
        notes = f"Moderate deviation ({rel_err:.2f}% > {warn_pct:.1f}%). Verify component tolerances."
    else:
        status = AuditStatus.FAIL
        notes = (
            f"Physical inconsistency ({rel_err:.2f}% > {fail_pct:.1f}%)! "
            "Likely unit prefix mismatch (e.g. nF vs uF, uH vs mH) or wrong datasheet figure."
        )
    return AuditCheck(
        check_id=check_id,
        name=name,
        formula=formula,
        datasheet_value=round(ds_val, 6),
        computed_value=round(calc_val, 6),
        unit=unit,
        relative_error_pct=round(rel_err, 3),
        warn_threshold_pct=warn_pct,
        fail_threshold_pct=fail_pct,
        status=status,
        notes=notes,
    )


def run_rlc_audit(
    spec: RlcCircuitSpec,
    document: ParsedDocument,
    extractor_name: str,
) -> AuditReport:
    """Execute deterministic RLC frequency, damping, impedance, Q-factor, and overshoot checks."""
    si, norm_params, warnings = normalize_rlc_circuit(spec)
    checks: list[AuditCheck] = []

    core = {"R": si.R, "L": si.L, "C": si.C, "U_in": si.U_step}
    bad_core = [k for k, v in core.items() if v <= 0 or not math.isfinite(v)]
    opt_pos = {"f_0": si.f_0, "Z_0": si.Z_0, "zeta": si.zeta, "Q": si.Q, "df": si.bandwidth_hz}
    bad_opt = [k for k, v in opt_pos.items() if v is not None and (v <= 0 or not math.isfinite(v))]
    if si.overshoot_pct is not None and (si.overshoot_pct < 0 or not math.isfinite(si.overshoot_pct)):
        bad_opt.append("M_p")
    all_bad = bad_core + bad_opt
    checked_total = len(core) + sum(1 for v in opt_pos.values() if v is not None) + (1 if si.overshoot_pct is not None else 0)
    checks.append(
        AuditCheck(
            check_id="CHK-01",
            name="Passive element positivity & bounds",
            formula="R, L, C, U_in > 0",
            datasheet_value=float(checked_total - len(all_bad)),
            computed_value=float(checked_total),
            unit="params",
            relative_error_pct=0.0 if not all_bad else round(len(all_bad) / max(checked_total, 1) * 100.0, 2),
            warn_threshold_pct=0.0,
            fail_threshold_pct=0.0,
            status=AuditStatus.PASS if not all_bad else AuditStatus.FAIL,
            notes=(
                f"All {checked_total} checked RLC parameters satisfy physical sign bounds."
                if not all_bad
                else f"Invalid non-positive/out-of-bounds parameter(s): {', '.join(all_bad)}."
            ),
        )
    )

    if bad_core:
        warnings.append(
            f"Aborted downstream RLC frequency/damping checks because core element(s) {', '.join(bad_core)} are <= 0 or non-finite."
        )
        return AuditReport(
            component_type="rlc_circuit",
            component_name=spec.component_name,
            source_file=document.file_name,
            source_sha256=document.sha256,
            extractor_name=extractor_name,
            parser_name=document.parser_name,
            overall_status=AuditStatus.FAIL,
            checks=checks,
            parameters=norm_params,
            warnings=warnings,
        )

    omega_0 = 1.0 / math.sqrt(si.L * si.C)
    f_0_calc = omega_0 / (2.0 * math.pi)
    z_0_calc = math.sqrt(si.L / si.C)
    zeta_calc = (si.R / 2.0) * math.sqrt(si.C / si.L)
    q_calc = 1.0 / (2.0 * zeta_calc)
    # Series-resonant current/bandpass -3 dB width (distinct from low-pass voltage cutoff f_-3dB)
    bw_bandpass_calc = si.R / (2.0 * math.pi * si.L)

    if si.f_0 is not None:
        checks.append(
            _rel_check(
                "CHK-02",
                "Natural resonant frequency",
                "f_0 = 1 / (2*pi*sqrt(L*C))",
                si.f_0,
                f_0_calc,
                "Hz",
            )
        )
    if si.Z_0 is not None:
        checks.append(
            _rel_check(
                "CHK-03",
                "Characteristic impedance",
                "Z_0 = sqrt(L / C)",
                si.Z_0,
                z_0_calc,
                "Ohm",
            )
        )
    if si.zeta is not None:
        checks.append(
            _rel_check(
                "CHK-04",
                "Damping ratio consistency",
                "zeta = (R / 2) * sqrt(C / L)",
                si.zeta,
                zeta_calc,
                "-",
            )
        )
    if si.Q is not None:
        checks.append(
            _rel_check(
                "CHK-05",
                "Quality factor (Q = 1/(2*zeta))",
                "Q = (1 / R) * sqrt(L / C)",
                si.Q,
                q_calc,
                "-",
            )
        )
    if si.bandwidth_hz is not None:
        checks.append(
            _rel_check(
                "CHK-06",
                "Series-resonant bandpass bandwidth",
                "df_res = R / (2*pi*L) = f_0 / Q",
                si.bandwidth_hz,
                bw_bandpass_calc,
                "Hz",
            )
        )
    if si.overshoot_pct is not None:
        if zeta_calc < 1.0:
            mp_calc = 100.0 * math.exp(-math.pi * zeta_calc / math.sqrt(1.0 - zeta_calc**2))
        else:
            mp_calc = 0.0
        # For heavily damped / critically damped / overdamped filters (mp_calc < 2%), use absolute
        # percentage-point tolerance instead of dividing by ~0 (avoids 1e13% false FAIL on 0.1% vs 0.0%).
        if mp_calc < 2.0:
            abs_pp = abs(si.overshoot_pct - mp_calc)
            if abs_pp <= 0.5:
                st_mp = AuditStatus.PASS
                note_mp = f"Matches zero/negligible overshoot regime (|Δ| = {abs_pp:.2f} pp <= 0.5 pp)."
            elif abs_pp <= 1.5:
                st_mp = AuditStatus.WARN
                note_mp = f"Minor overshoot discrepancy in heavily damped regime (|Δ| = {abs_pp:.2f} pp)."
            else:
                st_mp = AuditStatus.FAIL
                note_mp = (
                    f"Physical inconsistency: heavily damped filter predicts {mp_calc:.2f}% overshoot, "
                    f"but datasheet claims {si.overshoot_pct:.2f}% (|Δ| = {abs_pp:.2f} pp > 1.5 pp)."
                )
            checks.append(
                AuditCheck(
                    check_id="CHK-07",
                    name="Analytical step overshoot",
                    formula="M_p = 100 * exp(-pi*zeta / sqrt(1 - zeta^2))",
                    datasheet_value=round(si.overshoot_pct, 6),
                    computed_value=round(mp_calc, 6),
                    unit="%",
                    relative_error_pct=round(abs_pp, 3),
                    warn_threshold_pct=0.5,
                    fail_threshold_pct=1.5,
                    status=st_mp,
                    notes=note_mp,
                )
            )
        else:
            checks.append(
                _rel_check(
                    "CHK-07",
                    "Analytical step overshoot",
                    "M_p = 100 * exp(-pi*zeta / sqrt(1 - zeta^2))",
                    si.overshoot_pct,
                    mp_calc,
                    "%",
                    warn_pct=5.0,
                    fail_pct=15.0,
                )
            )

    if any(c.status == AuditStatus.FAIL for c in checks):
        overall = AuditStatus.FAIL
    elif any(c.status == AuditStatus.WARN for c in checks):
        overall = AuditStatus.WARN
    else:
        overall = AuditStatus.PASS

    return AuditReport(
        component_type="rlc_circuit",
        component_name=spec.component_name,
        source_file=document.file_name,
        source_sha256=document.sha256,
        extractor_name=extractor_name,
        parser_name=document.parser_name,
        overall_status=overall,
        checks=checks,
        parameters=norm_params,
        warnings=warnings,
    )


def _matlab_comment(text: str) -> str:
    """Sanitize untrusted text for a single-line MATLAB `%` comment (blocks newline injection)."""
    return re.sub(r"\s*[\r\n]+\s*", " ", text).strip()


def _matlab_str(text: str) -> str:
    """Sanitize untrusted text for a single-quoted MATLAB character vector `'...'` (CWE-94 defense)."""
    return _matlab_comment(text).replace("'", "''")


def _export_rlc_matlab_script(spec: RlcCircuitSpec, si: RlcSiParams, script_path: Path) -> None:
    name_comment = _matlab_comment(spec.component_name)
    name_str = _matlab_str(spec.component_name)
    content = f"""%% Auto-generated by datasheet-to-sim (d2s)
% Component: {name_comment} (Series RLC Low-Pass / Resonant Network)

clear; clc;

R = {si.R:.6g};        % Series resistance [Ohm]
L = {si.L:.6e};     % Inductance [H]
C = {si.C:.6e};     % Capacitance [F]
U_step = {si.U_step:.6g}; % Step input voltage [V]

H = tf(1, [L*C, R*C, 1]);
disp(stepinfo(H));

figure('Name', '{name_str} — Step & Bode');
subplot(2,1,1);
step(U_step * H); grid on; title('{name_str} Step Response v_C(t)');
subplot(2,1,2);
bode(H); grid on;
"""
    script_path.write_text(content, encoding="utf-8")


def simulate_rlc_circuit(
    spec: RlcCircuitSpec,
    output_dir: Path,
    export_matlab: bool = False,
) -> SimulationResult:
    """Run SciPy transient step response + exact frequency-domain Bode response & generate plots."""
    output_dir.mkdir(parents=True, exist_ok=True)
    si, _, warnings = normalize_rlc_circuit(spec)

    core = {"R": si.R, "L": si.L, "C": si.C, "U_in": si.U_step}
    bad = [k for k, v in core.items() if v <= 0 or not math.isfinite(v)]
    if bad:
        raise ValueError(
            f"Cannot simulate RLC circuit with non-positive or non-finite element(s): {', '.join(bad)}."
        )

    omega_0 = 1.0 / math.sqrt(si.L * si.C)
    f_0 = omega_0 / (2.0 * math.pi)
    z_0 = math.sqrt(si.L / si.C)
    zeta = (si.R / 2.0) * math.sqrt(si.C / si.L)
    q_val = 1.0 / (2.0 * zeta)
    # Series-resonant bandpass -3 dB width (f_0 / Q) vs. exact 2nd-order low-pass voltage -3 dB cutoff
    bw_bandpass_hz = si.R / (2.0 * math.pi * si.L)
    # Rationalized form avoids catastrophic cancellation when zeta >> 1 (x << 0)
    x_lp = 1.0 - 2.0 * zeta**2
    if x_lp >= 0.0:
        u2_lp = x_lp + math.sqrt(x_lp * x_lp + 1.0)
    else:
        u2_lp = 1.0 / (math.sqrt(x_lp * x_lp + 1.0) - x_lp)
    f_cutoff_analytical_hz = f_0 * math.sqrt(max(u2_lp, 0.0))

    if zeta < 0.99:
        regime = "underdamped"
        tau_env = 1.0 / (zeta * omega_0)
        t_end = max(6.0 * tau_env, 4.0 / f_0)
    elif zeta <= 1.01:
        regime = "critically damped"
        t_end = 10.0 / omega_0
    else:
        regime = "overdamped"
        # Rationalized slow-pole formula avoids cancellation at large zeta
        slow_pole = omega_0 / (zeta + math.sqrt(zeta**2 - 1.0))
        t_end = 7.0 / max(slow_pole, 1e-12)

    def ode_rhs(t: float, y: np.ndarray) -> list[float]:
        v_c, i_l = float(y[0]), float(y[1])
        dv_dt = i_l / si.C
        di_dt = (si.U_step - si.R * i_l - v_c) / si.L
        return [dv_dt, di_dt]

    if zeta < 0.99:
        # Period-adaptive grid (>= 40 samples/period, capped at 20,000) with dense initial cycles for high-Q peaks
        n_osc = max(1, int(math.ceil(t_end * f_0)))
        if n_osc * 40 > 20000 and (4.0 / f_0) < t_end:
            t_first = 4.0 / f_0
            t_early = np.linspace(0.0, t_first, 1200)
            t_late = np.linspace(t_first, t_end, 18801)[1:]
            t_eval = np.concatenate([t_early, t_late])
        else:
            t_eval = np.linspace(0.0, t_end, min(max(1600, n_osc * 40), 20000))
    else:
        t_eval = np.linspace(0.0, t_end, 1600)
    sol = solve_ivp(ode_rhs, (0.0, t_end), [0.0, 0.0], method="Radau", t_eval=t_eval, rtol=1e-8, atol=1e-10)
    if not sol.success:
        raise RuntimeError(f"RLC ODE integration failed: {sol.message}")

    t_ms = sol.t * 1e3
    v_c = sol.y[0]
    i_l = sol.y[1]

    v_peak = float(np.max(v_c))
    overshoot_sim_pct = max(0.0, (v_peak - si.U_step) / si.U_step * 100.0)
    i_peak_a = float(np.max(np.abs(i_l)))

    # 2% settling time
    outside = np.where(np.abs(v_c - si.U_step) > 0.02 * si.U_step)[0]
    t_settle_ms = float(t_ms[outside[-1]]) if len(outside) > 0 else 0.0

    # Frequency-domain Bode transfer function H(jw) = 1 / (1 - (w/w0)^2 + j*2*zeta*(w/w0))
    log_f_min = min(math.log10(f_0) - 2.0, math.log10(max(f_cutoff_analytical_hz, 1e-12)) - 1.0)
    freqs = np.logspace(log_f_min, math.log10(f_0) + 2.0, 1200)
    w = 2.0 * math.pi * freqs
    s = 1j * w
    H = 1.0 / (si.L * si.C * s**2 + si.R * si.C * s + 1.0)
    mag_db = 20.0 * np.log10(np.abs(H))
    phase_deg = np.degrees(np.angle(H))

    # A 2nd-order low-pass filter only exhibits a resonant magnitude peak when zeta < 1/sqrt(2)
    has_resonant_peak = zeta < (1.0 / math.sqrt(2.0))
    if has_resonant_peak:
        peak_idx = int(np.argmax(mag_db))
        peak_gain_db = float(mag_db[peak_idx])
        f_peak_hz: float | str = round(float(freqs[peak_idx]), 2)
    else:
        peak_idx = 0
        peak_gain_db = 0.0
        f_peak_hz = "none (monotone)"
    # Low-pass -3 dB cutoff frequency: first roll-off crossing below -3 dB after the passband peak,
    # cross-checked with exact analytical formula f_0 * sqrt((1 - 2*zeta^2) + sqrt((1 - 2*zeta^2)^2 + 1)).
    post_peak_below = np.where(mag_db[peak_idx:] <= -3.0)[0]
    if len(post_peak_below) > 0:
        idx_hi = peak_idx + int(post_peak_below[0])
        if idx_hi > 0:
            y0, y1 = float(mag_db[idx_hi - 1]), float(mag_db[idx_hi])
            frac = (-3.0 - y0) / (y1 - y0) if abs(y1 - y0) > 1e-12 else 0.0
            f_cutoff_hz = float(
                10.0 ** (math.log10(freqs[idx_hi - 1]) + frac * (math.log10(freqs[idx_hi]) - math.log10(freqs[idx_hi - 1])))
            )
        else:
            f_cutoff_hz = f_cutoff_analytical_hz
    else:
        f_cutoff_hz = f_cutoff_analytical_hz

    artifacts: list[SimulationArtifact] = []

    csv_path = output_dir / "rlc_step_response.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["time_ms", "capacitor_voltage_V", "inductor_current_A"])
        for t_v, vc_v, il_v in zip(t_ms, v_c, i_l, strict=True):
            writer.writerow([f"{t_v:.4f}", f"{vc_v:.5f}", f"{il_v:.5f}"])
    artifacts.append(SimulationArtifact(kind="csv", title="RLC Step Response CSV", path=csv_path))

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.edgecolor": "#94a3b8",
            "axes.linewidth": 0.8,
            "grid.color": "#e2e8f0",
            "grid.linewidth": 0.7,
        }
    )

    # Plot 1: Step Response (v_C & i_L)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.6, 4.4), sharex=True, dpi=240)
    ax1.plot(t_ms, v_c, color="#0f4c81", linewidth=2.0, label="Capacitor voltage $v_C(t)$")
    ax1.axhline(si.U_step, color="#059669", linestyle=":", linewidth=1.2, label=f"Step input $U_{{\\mathrm{{in}}}} = {si.U_step:.1f}$ V")
    ax1.axhspan(0.98 * si.U_step, 1.02 * si.U_step, color="#dcfce7", alpha=0.55, label="±2% settling band")
    ax1.set_ylabel("Voltage [V]", fontsize=9.5, fontweight="bold")
    ax1.set_title(
        f"{spec.component_name} — Step Response ($\\zeta={zeta:.3f}$, {regime}, $M_p={overshoot_sim_pct:.1f}\\%$)",
        fontsize=10.2,
        fontweight="bold",
        color="#0f2b46",
    )
    ax1.grid(True)
    ax1.legend(loc="lower right", fontsize=8, frameon=True, facecolor="white", framealpha=0.92)

    ax2.plot(t_ms, i_l, color="#d97706", linewidth=2.0, label="Inductor current $i_L(t)$")
    ax2.axhline(0.0, color="#64748b", linewidth=0.8)
    ax2.set_xlabel("Time [ms]", fontsize=9.5, fontweight="bold")
    ax2.set_ylabel("Current [A]", fontsize=9.5, fontweight="bold")
    ax2.grid(True)
    ax2.legend(loc="upper right", fontsize=8, frameon=True, facecolor="white", framealpha=0.92)

    fig.tight_layout()
    plot1_path = output_dir / "rlc_step_response.png"
    fig.savefig(plot1_path, dpi=240)
    plt.close(fig)
    artifacts.append(SimulationArtifact(kind="plot", title="Transient Step Response (v_C & i_L)", path=plot1_path))

    # Plot 2: Bode Diagram (Magnitude & Phase)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.6, 4.1), sharex=True, dpi=240)
    ax1.semilogx(freqs, mag_db, color="#0f4c81", linewidth=2.0, label="$|H(j\\omega)|$ [dB]")
    ax1.axvline(f_0, color="#dc2626", linestyle="--", linewidth=1.1, label=f"$f_0 = {f_0:.1f}$ Hz")
    ax1.axhline(-3.0, color="#059669", linestyle=":", linewidth=1.1, label=f"$-3$ dB ($f_c = {f_cutoff_analytical_hz:.1f}$ Hz)")
    ax1.set_ylabel("Magnitude [dB]", fontsize=9.5, fontweight="bold")
    peak_title = f"Peak ${peak_gain_db:+.2f}$ dB" if has_resonant_peak else "Monotone LP (0.00 dB DC)"
    ax1.set_title(
        f"{spec.component_name} — Bode Diagram ($Q={q_val:.2f}$, {peak_title})",
        fontsize=10.2,
        fontweight="bold",
        color="#0f2b46",
    )
    ax1.grid(True, which="both")
    ax1.legend(loc="lower left", fontsize=8, frameon=True, facecolor="white", framealpha=0.92)

    ax2.semilogx(freqs, phase_deg, color="#7c3aed", linewidth=1.9, label="$\\angle H(j\\omega)$ [deg]")
    ax2.axvline(f_0, color="#dc2626", linestyle="--", linewidth=1.1)
    ax2.axhline(-90.0, color="#64748b", linestyle=":", linewidth=0.9)
    ax2.set_xlabel("Frequency [Hz]", fontsize=9.5, fontweight="bold")
    ax2.set_ylabel("Phase [deg]", fontsize=9.5, fontweight="bold")
    ax2.set_yticks([0, -45, -90, -135, -180])
    ax2.grid(True, which="both")

    fig.tight_layout()
    plot2_path = output_dir / "rlc_bode_diagram.png"
    fig.savefig(plot2_path, dpi=240)
    plt.close(fig)
    artifacts.append(SimulationArtifact(kind="plot", title="Frequency Response (Bode Diagram)", path=plot2_path))

    if export_matlab:
        matlab_path = output_dir / "simulate_rlc_circuit.m"
        _export_rlc_matlab_script(spec, si, matlab_path)
        artifacts.append(SimulationArtifact(kind="matlab", title="MATLAB Transfer Function & Bode Script", path=matlab_path))

    kpis: dict[str, Any] = {
        "damping_regime": regime,
        "natural_frequency_Hz": round(f_0, 2),
        "characteristic_impedance_Ohm": round(z_0, 3),
        "damping_ratio_zeta": round(zeta, 4),
        "quality_factor_Q": round(q_val, 3),
        "series_resonant_bandpass_bw_Hz": round(bw_bandpass_hz, 2),
        "bode_peak_gain_dB": round(peak_gain_db, 2),
        "bode_peak_freq_Hz": f_peak_hz,
        "lowpass_cutoff_minus3dB_Hz": round(f_cutoff_hz, 4) if f_cutoff_hz < 10.0 else round(f_cutoff_hz, 2),
        "lowpass_cutoff_analytical_Hz": round(f_cutoff_analytical_hz, 4) if f_cutoff_analytical_hz < 10.0 else round(f_cutoff_analytical_hz, 2),
        "step_peak_voltage_V": round(v_peak, 3),
        "step_overshoot_pct": round(overshoot_sim_pct, 2),
        "settling_time_2pct_ms": round(t_settle_ms, 2),
        "peak_inductor_current_A": round(i_peak_a, 3),
        "dc_steady_voltage_V": round(float(v_c[-1]), 3),
    }

    return SimulationResult(
        component_type="rlc_circuit",
        component_name=spec.component_name,
        kpis=kpis,
        artifacts=artifacts,
        notes=warnings,
    )


class RlcCircuitPlugin:
    """ComponentPlugin implementation for Series RLC Low-Pass Filters / Resonant Networks."""

    component_type: str = "rlc_circuit"
    display_name: str = "Series RLC Filter / Resonant Network"
    description: str = (
        "2nd-order electrical RLC network with 7-point frequency/damping physics audit, "
        "transient step response, Bode magnitude/phase diagram, and MATLAB tf/bode export."
    )
    spec_model: type[BaseModel] = RlcCircuitSpec

    def extract_deterministic(
        self, document: ParsedDocument, variant: str | None = None
    ) -> RlcCircuitSpec:
        """Deterministically parse RLC filter tables and text lines with page provenance."""
        found: dict[str, MeasuredValue] = {}
        component_name = Path(document.file_name).stem
        part_number: str | None = None

        if document.pages:
            p1_text = document.pages[0].text
            first_lines = [ln.strip() for ln in p1_text.splitlines() if ln.strip()]
            if first_lines:
                hdr = re.match(r"^([A-Za-z0-9][A-Za-z0-9\-_. ]{2,42}?)(?:\s+[—–|]|\s*$)", first_lines[0])
                if hdr:
                    component_name = hdr.group(1).strip()
            pn_m = re.search(r"Part\s*No\.?\s*[:#]?\s*([A-Za-z0-9\-_.]+)", p1_text, re.I)
            if pn_m:
                part_number = pn_m.group(1).strip()

        def try_row(label: str, val_str: str, unit_str: str, page_no: int, quote: str) -> None:
            for field_name, pattern in _RLC_LABEL_PATTERNS:
                if field_name in found:
                    continue
                if pattern.search(label):
                    num_m = re.search(r"[-+]?\d+(?:[.,]\d+)?(?:[eE][-+]?\d+)?", val_str)
                    if num_m:
                        val = float(num_m.group(0).replace(",", "."))
                        unit = unit_str.strip() or "-"
                        found[field_name] = MeasuredValue(
                            value=val,
                            unit=unit,
                            source_page=page_no,
                            source_quote=quote,
                        )

        # Pass 1: Structured tables
        for page in document.pages:
            for table in page.tables:
                for row in table.rows:
                    non_empty = [c.strip() for c in row if c and c.strip()]
                    if len(non_empty) == 3:
                        try_row(non_empty[0], non_empty[1], non_empty[2], page.page_number, " | ".join(non_empty))
                    elif len(non_empty) == 2:
                        m = re.match(r"^\s*([-+]?\d+(?:[.,]\d+)?)\s*(.*)$", non_empty[1])
                        if m:
                            try_row(non_empty[0], m.group(1), m.group(2) or "-", page.page_number, " | ".join(non_empty))

        # Pass 2: Text line fallback
        for page in document.pages:
            for raw_line in page.text.splitlines():
                line = raw_line.strip()
                if not line:
                    continue
                for field_name, pattern in _RLC_LABEL_PATTERNS:
                    if field_name in found:
                        continue
                    match = pattern.search(line)
                    if not match:
                        continue
                    tail = re.sub(r"^\([^)]*\)\s*", "", line[match.end() :].strip())
                    m = re.match(r"^[:\-]?\s*([-+]?\d+(?:[.,]\d+)?)\s*([^\s,;]*)", tail)
                    if m:
                        found[field_name] = MeasuredValue(
                            value=float(m.group(1).replace(",", ".")),
                            unit=m.group(2).strip() or "-",
                            source_page=page.page_number,
                            source_quote=line,
                        )

        missing = [k for k in ("resistance", "inductance", "capacitance") if k not in found]
        if missing:
            raise ValueError(
                f"Deterministic RLC extractor missing required parameters in '{document.file_name}': {', '.join(missing)}."
            )

        if variant is not None and variant.strip():
            req_norm = re.sub(r"\s+", "", variant.strip()).lower()
            haystack = re.sub(r"\s+", "", f"{component_name} {part_number or ''}").lower()
            if req_norm not in haystack:
                raise ValueError(
                    f"Requested variant {variant!r} did not match single-variant RLC datasheet "
                    f"'{component_name}' (part_number={part_number!r}). Omit --variant or use an LLM extractor."
                )

        return RlcCircuitSpec(
            component_name=component_name,
            part_number=part_number,
            **found,
        )

    def extraction_prompt_guidance(self) -> str:
        return (
            "Extract Series RLC low-pass / resonant filter datasheet specs. "
            "Preserve exact prefixes on capacitance (uF, nF, pF), inductance (mH, uH, H), "
            "resistance (mOhm, Ohm, kOhm), and frequency (Hz, kHz, MHz) verbatim."
        )

    def audit(
        self,
        spec: BaseModel,
        document: ParsedDocument,
        extractor_name: str,
    ) -> AuditReport:
        rlc_spec = RlcCircuitSpec.model_validate(spec)
        return run_rlc_audit(rlc_spec, document=document, extractor_name=extractor_name)

    def simulate(
        self,
        spec: BaseModel,
        output_dir: Path,
        export_matlab: bool = False,
    ) -> SimulationResult:
        rlc_spec = RlcCircuitSpec.model_validate(spec)
        return simulate_rlc_circuit(rlc_spec, output_dir=output_dir, export_matlab=export_matlab)

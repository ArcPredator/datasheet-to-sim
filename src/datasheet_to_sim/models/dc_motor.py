"""Permanent-Magnet DC Motor plugin: schema, deterministic extractor, physics audit, SciPy ODE sim, plots & MATLAB export."""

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
    convert_angular_speed_to_rad_s,
    convert_dimensionless_fraction,
    convert_speed_constant_to_ke_si,
    convert_speed_torque_gradient_to_rad_s_per_nm,
    convert_temperature_to_celsius,
    convert_to_target,
)
from datasheet_to_sim.ingestion.base import ParsedDocument

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


class DcMotorSpec(BaseModel):
    """Strict datasheet specification for a Permanent-Magnet Brushed DC Motor."""

    component_name: str = Field(..., min_length=1, description="Motor designation / model name.")
    manufacturer: str | None = Field(default=None, description="Manufacturer name if stated.")
    part_number: str | None = Field(default=None, description="Order / part number if stated.")

    # Core electromechanical parameters required for state-space modeling
    nominal_voltage: MeasuredValue = Field(..., description="Nominal supply voltage U_N.")
    terminal_resistance: MeasuredValue = Field(..., description="Armature terminal resistance R.")
    terminal_inductance: MeasuredValue = Field(..., description="Armature terminal inductance L.")
    torque_constant: MeasuredValue = Field(..., description="Torque constant k_t (e.g. mNm/A).")
    speed_constant: MeasuredValue = Field(
        ..., description="Speed constant k_n (rpm/V) or back-EMF constant k_e (V*s/rad)."
    )
    rotor_inertia: MeasuredValue = Field(..., description="Rotor moment of inertia J (e.g. g*cm^2).")

    # Operating-point & cross-check values used for deterministic physics consistency auditing
    no_load_speed: MeasuredValue | None = Field(default=None, description="No-load speed n_0.")
    no_load_current: MeasuredValue | None = Field(default=None, description="No-load current I_0.")
    nominal_speed: MeasuredValue | None = Field(default=None, description="Nominal speed n_N.")
    nominal_torque: MeasuredValue | None = Field(default=None, description="Nominal continuous torque M_N.")
    nominal_current: MeasuredValue | None = Field(default=None, description="Nominal continuous current I_N.")
    stall_torque: MeasuredValue | None = Field(default=None, description="Stall torque M_stall.")
    stall_current: MeasuredValue | None = Field(default=None, description="Stall / starting current I_stall.")
    mechanical_time_constant: MeasuredValue | None = Field(
        default=None, description="Mechanical time constant tau_m."
    )
    speed_torque_gradient: MeasuredValue | None = Field(
        default=None, description="Speed/torque gradient dn/dM (e.g. rpm/mNm)."
    )
    max_efficiency: MeasuredValue | None = Field(default=None, description="Maximum efficiency eta_max.")

    # Optional thermal specs
    thermal_resistance_winding_housing: MeasuredValue | None = Field(
        default=None, description="Thermal resistance winding-housing R_th1 (K/W)."
    )
    thermal_resistance_housing_ambient: MeasuredValue | None = Field(
        default=None, description="Thermal resistance housing-ambient R_th2 (K/W)."
    )
    max_winding_temperature: MeasuredValue | None = Field(
        default=None, description="Maximum permissible winding temperature T_max (°C)."
    )


class DcMotorSiParams(BaseModel):
    """Canonical SI-unit parameters derived strictly from DcMotorSpec."""

    U_n: float  # V
    R: float  # Ohm
    L: float  # H
    k_t: float  # N*m/A
    k_e: float  # V*s/rad
    J: float  # kg*m^2
    b: float  # N*m*s/rad (viscous friction inferred from no-load operating point)
    b_inferred: bool = True

    # Optional normalized datasheet reference values
    omega_0: float | None = None  # rad/s
    I_0: float | None = None  # A
    omega_n: float | None = None  # rad/s
    M_n: float | None = None  # N*m
    I_n: float | None = None  # A
    M_stall: float | None = None  # N*m
    I_stall: float | None = None  # A
    tau_m: float | None = None  # s
    dn_dM: float | None = None  # (rad/s)/(N*m)
    eta_max: float | None = None  # fraction (0..1)
    R_th1: float | None = None  # K/W
    R_th2: float | None = None  # K/W
    T_max_c: float | None = None  # °C


# Patterns mapping normalized table/line labels to DcMotorSpec field names
# (\s* supports both normal text and collapsed-space PDF font tables like Maxon catalogs)
_LABEL_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("nominal_voltage", re.compile(r"nominal\s*voltage|nennspannung", re.I)),
    ("no_load_speed", re.compile(r"no[\s-]*load\s*speed|leerlaufdrehzahl", re.I)),
    ("no_load_current", re.compile(r"no[\s-]*load\s*current|leerlaufstrom", re.I)),
    ("nominal_speed", re.compile(r"(?:nominal|rated)\s*speed|nenndrehzahl", re.I)),
    (
        "nominal_torque",
        re.compile(r"(?:nominal|rated)\s*torque|max\.?\s*continuous\s*torque|nenndrehmoment", re.I),
    ),
    (
        "nominal_current",
        re.compile(r"(?:nominal|rated)\s*current|max\.?\s*continuous\s*current|nennstrom", re.I),
    ),
    ("stall_torque", re.compile(r"stall\s*torque|anhaltemoment|stillstandsmoment", re.I)),
    ("stall_current", re.compile(r"(?:stall|starting)\s*current|anlaufstrom", re.I)),
    (
        "max_efficiency",
        re.compile(r"max\.?\s*efficiency|efficiency,\s*max\.?|max\.?\s*wirkungsgrad", re.I),
    ),
    ("terminal_resistance", re.compile(r"terminal\s*resistance|anschlusswiderstand", re.I)),
    (
        "terminal_inductance",
        re.compile(r"(?:terminal|rotor)\s*inductance|anschlussinduktivit", re.I),
    ),
    ("torque_constant", re.compile(r"torque\s*constant|drehmomentkonstante", re.I)),
    (
        "speed_constant",
        re.compile(r"speed\s*constant|back[\s-]*emf\s*constant|drehzahlkonstante", re.I),
    ),
    (
        "speed_torque_gradient",
        re.compile(r"speed\s*/\s*torque\s*gradient|slope\s*of\s*n[\s-]*m\s*curve|kennliniensteigung", re.I),
    ),
    (
        "mechanical_time_constant",
        re.compile(r"mechanical\s*time\s*constant|mechanische\s*zeitkonstante", re.I),
    ),
    ("rotor_inertia", re.compile(r"rotor\s*inertia|rotortr[aä]gheitsmoment", re.I)),
    (
        "thermal_resistance_winding_housing",
        re.compile(
            r"thermal\s*resistance\s*(?:winding|rotor)[\s-]+housing|winding\s+to\s+housing", re.I
        ),
    ),
    (
        "thermal_resistance_housing_ambient",
        re.compile(
            r"thermal\s*resistance\s*housing[\s-]+ambient|housing\s+to\s+ambient\s*\(external\s+plastic\s+flange\)",
            re.I,
        ),
    ),
    (
        "max_winding_temperature",
        re.compile(r"max\.?\s*(?:winding|rotor)\s*temperature|winding,\s*max\.?\s*permissible", re.I),
    ),
]

_FLOAT_RE = re.compile(r"[-+]?\d+(?:[.,]\d+)?(?:[eE][-+]?\d+)?")
# Case-sensitive engineering unit regex so symbols like `MH` (stall torque) or `MN` (rated torque)
# are NEVER misparsed as units like `mH` (millihenry).
_KNOWN_UNIT_RE = re.compile(
    r"(?:min(?:\^-1|-1|⁻¹)\s*/\s*(?:mNm|Nm|V)|rpm\s*/\s*(?:mNm|Nm|V)|"
    r"mNm\s*/\s*A|Nm\s*/\s*A|mN[·*]m\s*/\s*A|N[·*]m\s*/\s*A|"
    r"g[·*]cm(?:²|\^2|2)|gcm(?:²|\^2|2)|kg[·*]m(?:²|\^2|2)|"
    r"min(?:\^-1|-1|⁻¹)|rpm|rad/s|mNm|Nm|MOhm|mOhm|kOhm|Ohm|MΩ|mΩ|kΩ|Ω|"
    r"mH|µH|μH|uH|H|mA|A|Volt|mV|V|ms|s|K/W|°C|%|W)"
)


def _parse_float(raw: str) -> float | None:
    cleaned = raw.strip()
    if "..." in cleaned or ".." in cleaned:
        return None
    m = _FLOAT_RE.search(cleaned)
    if not m:
        return None
    return float(m.group(0).replace(",", "."))


def _tokenize_row_numbers(span: str, expected_count: int | None = None) -> list[float]:
    """Parse numbers from a datasheet row, merging European thin-space thousands (e.g. '8 310') when needed."""
    tokens = re.findall(r"[+-]?\d+(?:[.,]\d+)?", span)
    if expected_count is not None and len(tokens) > expected_count:
        merged: list[str] = []
        i = 0
        while i < len(tokens):
            if (
                i + 1 < len(tokens)
                and len(merged) + (len(tokens) - i) > expected_count
                and re.fullmatch(r"\d{1,2}", tokens[i])
                and re.fullmatch(r"\d{3}", tokens[i + 1])
            ):
                merged.append(tokens[i] + tokens[i + 1])
                i += 2
            else:
                merged.append(tokens[i])
                i += 1
        tokens = merged
    return [float(t.replace(",", ".")) for t in tokens]


def _extract_value_unit_from_row(cells: list[str]) -> tuple[float, str] | None:
    """Extract (numeric_value, unit) from a 2- or 3-column single-variant table row."""
    non_empty = [c.strip() for c in cells if c and c.strip()]
    if len(non_empty) == 3:
        val = _parse_float(non_empty[1])
        unit = non_empty[2]
        if val is not None and unit and unit != "-" and _KNOWN_UNIT_RE.fullmatch(unit):
            return val, unit
    if len(non_empty) == 2:
        rhs = non_empty[1]
        m = re.match(r"^\s*([-+]?\d+(?:[.,]\d+)?)\s+(.+?)\s*$", rhs)
        if m and _KNOWN_UNIT_RE.fullmatch(m.group(2).strip()):
            return float(m.group(1).replace(",", ".")), m.group(2).strip()
    return None


def _parse_tail_values_and_unit(
    tail: str, expected_count: int | None = None
) -> tuple[list[float], str] | None:
    """Parse `(values, unit)` from either `[symbol] <v1..vN> <unit>` (Faulhaber) or `<unit> <v1..vN>` (Maxon)."""
    clean = tail.strip()
    # Strip optional parenthetical notes or punctuation like "(max. continuous torque)" or ", typ."
    clean = re.sub(r"^(?:,\s*typ\.?|\([^)]*\))\s*", "", clean, flags=re.I)
    clean = re.sub(r"^[:\-]\s*", "", clean)

    # Case 0: Direct scalar + temperature unit (e.g. maxon "+155°C 1000" where adjacent chart labels trail on the line)
    temp_m = re.match(r"^([+-]?\d+(?:[.,]\d+)?)\s*(°C|°F|K)\b", clean)
    if temp_m:
        return [float(temp_m.group(1).replace(",", "."))], temp_m.group(2)

    # Case 1 (preferred): Trailing unit token at end of line (e.g. Faulhaber: "MH 95,6 ... 89 mNm")
    trail_m = re.search(rf"\s+({_KNOWN_UNIT_RE.pattern})\s*$", clean)
    if trail_m:
        unit = trail_m.group(1).strip()
        middle = clean[: trail_m.start()].strip()
        # Strip leading engineering symbol token (e.g. UN, R, L, η max., I0, n0, MH, kM, kn, Δn/ΔM, Rth1, Rth2 p)
        middle = re.sub(
            r"^(?:[A-Za-zηΔτ][A-Za-z0-9/Δ_.-]*(?:\s+(?:max\.?|[pm]))?)\s+(?=[+-]?\d)",
            "",
            middle,
        )
        vals = _tokenize_row_numbers(middle, expected_count=expected_count)
        if vals:
            return vals, unit

    # Case 2: Leading unit token before values (e.g. Maxon: "Volt 15.0 30.0 42.0 ..." or "mNm/A 19.4 38.9 ...")
    lead_m = re.match(rf"^({_KNOWN_UNIT_RE.pattern})\s+(.+)$", clean)
    if lead_m:
        unit = lead_m.group(1).strip()
        vals = _tokenize_row_numbers(lead_m.group(2), expected_count=expected_count)
        if vals:
            return vals, unit

    return None


def _detect_catalog_variants(document: ParsedDocument) -> tuple[list[str], list[list[str]], list[float]]:
    """Detect multi-variant columns: primary variant codes, per-column alias codes, and nominal voltages."""
    if not document.pages:
        return [], [], []
    lines = [ln.strip() for ln in document.pages[0].text.splitlines() if ln.strip()]

    voltages: list[float] = []
    for ln in lines:
        m = re.search(r"nominal\s*voltage|nennspannung", ln, re.I)
        if m:
            parsed = _parse_tail_values_and_unit(ln[m.end() :])
            if parsed and len(parsed[0]) > 1:
                voltages = parsed[0]
                break

    if len(voltages) <= 1:
        return [], [], voltages

    n_cols = len(voltages)
    variant_rows: list[list[str]] = []

    for ln in lines:
        # Faulhaber style: "Values at 22°C and nominal voltage 2342 S 006 CR 012 CR ..."
        fh_codes = re.findall(r"\b\d{3}\s+[A-Z]{2,3}\b", ln)
        if len(fh_codes) == n_cols:
            variant_rows.append(fh_codes)
            continue
        # Maxon style: 6-digit order numbers (supports both spaced and collapsed pdfplumber runs)
        mx_codes = re.findall(r"\d{6}", ln)
        if len(mx_codes) == n_cols:
            variant_rows.append(mx_codes)

    if variant_rows:
        primary_codes = variant_rows[0]
        aliases_per_col = [
            [row[c] for row in variant_rows] for c in range(n_cols)
        ]
    else:
        primary_codes = [f"{v:g} V (#{idx + 1})" for idx, v in enumerate(voltages)]
        aliases_per_col = [[c] for c in primary_codes]
    return primary_codes, aliases_per_col, voltages


def _select_variant_index(
    variant_codes: list[str],
    aliases_per_col: list[list[str]],
    voltages: list[float],
    requested: str | None,
) -> int:
    """Resolve user-requested `--variant` (order no., alias code, voltage, or #index) to a 0-based column index."""
    if not variant_codes:
        return 0
    if requested is None:
        for idx, v in enumerate(voltages):
            if abs(v - 24.0) < 1e-6:
                return idx
        return 0

    req = requested.strip()
    if req.startswith("#") and req[1:].isdigit():
        idx = int(req[1:]) - 1
        if 0 <= idx < len(variant_codes):
            return idx

    req_norm = re.sub(r"\s+", "", req).lower()
    for idx, aliases in enumerate(aliases_per_col):
        if any(req_norm in re.sub(r"\s+", "", a).lower() for a in aliases):
            return idx

    v_m = re.fullmatch(r"(\d+(?:[.,]\d+)?)\s*v(?:olt)?", req, flags=re.I)
    if v_m and voltages:
        target_v = float(v_m.group(1).replace(",", "."))
        for idx, v in enumerate(voltages):
            if abs(v - target_v) < 1e-6:
                return idx

    available = ", ".join(
        f"{c} ({v:g}V)" if i < len(voltages) else c
        for i, (c, v) in enumerate(zip(variant_codes, voltages, strict=False))
    )
    raise ValueError(
        f"Variant '{requested}' not found in multi-variant datasheet. Available variants: {available}"
    )


def normalize_dc_motor(spec: DcMotorSpec) -> tuple[DcMotorSiParams, list[NormalizedParameter], list[str]]:
    """Strictly convert all extracted DC-motor parameters to SI units via Pint."""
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

    U_n = add_param(
        "nominal_voltage", "Nominal voltage", "U_N",
        spec.nominal_voltage,
        convert_to_target(spec.nominal_voltage.value, spec.nominal_voltage.unit, "volt"),
        "V",
    )
    R = add_param(
        "terminal_resistance", "Terminal resistance", "R",
        spec.terminal_resistance,
        convert_to_target(spec.terminal_resistance.value, spec.terminal_resistance.unit, "ohm"),
        "Ohm",
    )
    L = add_param(
        "terminal_inductance", "Terminal inductance", "L",
        spec.terminal_inductance,
        convert_to_target(spec.terminal_inductance.value, spec.terminal_inductance.unit, "henry"),
        "H",
    )
    k_t = add_param(
        "torque_constant", "Torque constant", "k_t",
        spec.torque_constant,
        convert_to_target(spec.torque_constant.value, spec.torque_constant.unit, "newton * meter / ampere"),
        "N*m/A",
    )
    k_e = add_param(
        "speed_constant", "Speed / back-EMF constant", "k_e",
        spec.speed_constant,
        convert_speed_constant_to_ke_si(spec.speed_constant.value, spec.speed_constant.unit),
        "V*s/rad",
    )
    J = add_param(
        "rotor_inertia", "Rotor inertia", "J",
        spec.rotor_inertia,
        convert_to_target(spec.rotor_inertia.value, spec.rotor_inertia.unit, "kilogram * meter**2"),
        "kg*m^2",
    )

    omega_0 = None
    if spec.no_load_speed is not None:
        omega_0 = add_param(
            "no_load_speed", "No-load speed", "omega_0",
            spec.no_load_speed,
            convert_angular_speed_to_rad_s(spec.no_load_speed.value, spec.no_load_speed.unit),
            "rad/s",
        )
    I_0 = None
    if spec.no_load_current is not None:
        I_0 = add_param(
            "no_load_current", "No-load current", "I_0",
            spec.no_load_current,
            convert_to_target(spec.no_load_current.value, spec.no_load_current.unit, "ampere"),
            "A",
        )
    omega_n = None
    if spec.nominal_speed is not None:
        omega_n = add_param(
            "nominal_speed", "Nominal speed", "omega_N",
            spec.nominal_speed,
            convert_angular_speed_to_rad_s(spec.nominal_speed.value, spec.nominal_speed.unit),
            "rad/s",
        )
    M_n = None
    if spec.nominal_torque is not None:
        M_n = add_param(
            "nominal_torque", "Nominal torque", "M_N",
            spec.nominal_torque,
            convert_to_target(spec.nominal_torque.value, spec.nominal_torque.unit, "newton * meter"),
            "N*m",
        )
    I_n = None
    if spec.nominal_current is not None:
        I_n = add_param(
            "nominal_current", "Nominal current", "I_N",
            spec.nominal_current,
            convert_to_target(spec.nominal_current.value, spec.nominal_current.unit, "ampere"),
            "A",
        )
    M_stall = None
    if spec.stall_torque is not None:
        M_stall = add_param(
            "stall_torque", "Stall torque", "M_stall",
            spec.stall_torque,
            convert_to_target(spec.stall_torque.value, spec.stall_torque.unit, "newton * meter"),
            "N*m",
        )
    I_stall = None
    if spec.stall_current is not None:
        I_stall = add_param(
            "stall_current", "Stall current", "I_stall",
            spec.stall_current,
            convert_to_target(spec.stall_current.value, spec.stall_current.unit, "ampere"),
            "A",
        )
    tau_m = None
    if spec.mechanical_time_constant is not None:
        tau_m = add_param(
            "mechanical_time_constant", "Mechanical time constant", "tau_m",
            spec.mechanical_time_constant,
            convert_to_target(
                spec.mechanical_time_constant.value, spec.mechanical_time_constant.unit, "second"
            ),
            "s",
        )
    dn_dM = None
    if spec.speed_torque_gradient is not None:
        dn_dM = add_param(
            "speed_torque_gradient", "Speed/torque gradient", "dn/dM",
            spec.speed_torque_gradient,
            convert_speed_torque_gradient_to_rad_s_per_nm(
                spec.speed_torque_gradient.value, spec.speed_torque_gradient.unit
            ),
            "(rad/s)/(N*m)",
        )
    eta_max = None
    if spec.max_efficiency is not None:
        eta_frac = convert_dimensionless_fraction(spec.max_efficiency.value, spec.max_efficiency.unit)
        eta_max = add_param(
            "max_efficiency", "Max. efficiency", "eta_max",
            spec.max_efficiency,
            eta_frac,
            "1",
        )
    R_th1 = None
    if spec.thermal_resistance_winding_housing is not None:
        R_th1 = add_param(
            "thermal_resistance_winding_housing", "Thermal res. winding-housing", "R_th1",
            spec.thermal_resistance_winding_housing,
            convert_to_target(
                spec.thermal_resistance_winding_housing.value,
                spec.thermal_resistance_winding_housing.unit,
                "kelvin / watt",
            ),
            "K/W",
        )
    R_th2 = None
    if spec.thermal_resistance_housing_ambient is not None:
        R_th2 = add_param(
            "thermal_resistance_housing_ambient", "Thermal res. housing-ambient", "R_th2",
            spec.thermal_resistance_housing_ambient,
            convert_to_target(
                spec.thermal_resistance_housing_ambient.value,
                spec.thermal_resistance_housing_ambient.unit,
                "kelvin / watt",
            ),
            "K/W",
        )
    T_max_c = None
    if spec.max_winding_temperature is not None:
        T_max_c = add_param(
            "max_winding_temperature", "Max. winding temperature", "T_max",
            spec.max_winding_temperature,
            convert_temperature_to_celsius(
                spec.max_winding_temperature.value, spec.max_winding_temperature.unit
            ),
            "degC",
        )

    # Infer viscous friction coefficient b = k_t * I_0 / omega_0 from no-load operating point
    if I_0 is not None and I_0 > 0:
        omega_ref = omega_0 if (omega_0 is not None and omega_0 > 0) else (U_n - R * I_0) / k_e
        b = (k_t * I_0) / max(omega_ref, 1e-6)
        b_inferred = True
    else:
        b = 1e-6
        b_inferred = False
        warnings.append(
            "No-load current I_0 not provided; using nominal fallback viscous friction b = 1e-6 N*m*s/rad."
        )

    si = DcMotorSiParams(
        U_n=U_n,
        R=R,
        L=L,
        k_t=k_t,
        k_e=k_e,
        J=J,
        b=b,
        b_inferred=b_inferred,
        omega_0=omega_0,
        I_0=I_0,
        omega_n=omega_n,
        M_n=M_n,
        I_n=I_n,
        M_stall=M_stall,
        I_stall=I_stall,
        tau_m=tau_m,
        dn_dM=dn_dM,
        eta_max=eta_max,
        R_th1=R_th1,
        R_th2=R_th2,
        T_max_c=T_max_c,
    )
    return si, params_list, warnings


def _evaluate_relative_check(
    check_id: str,
    name: str,
    formula: str,
    datasheet_val: float,
    computed_val: float,
    unit: str,
    warn_pct: float,
    fail_pct: float,
    note_ok: str,
) -> AuditCheck:
    denom = max(abs(computed_val), 1e-12)
    rel_err = abs(datasheet_val - computed_val) / denom * 100.0
    if rel_err <= warn_pct:
        status = AuditStatus.PASS
        notes = f"{note_ok} (delta {rel_err:.2f}% <= {warn_pct:.1f}%)."
    elif rel_err <= fail_pct:
        status = AuditStatus.WARN
        notes = f"Moderate discrepancy ({rel_err:.2f}% > {warn_pct:.1f}%). Verify datasheet rounding or test temperature."
    else:
        status = AuditStatus.FAIL
        notes = (
            f"Physical inconsistency detected ({rel_err:.2f}% > {fail_pct:.1f}%)! "
            "Likely unit mismatch, OCR decimal error, or corrupted datasheet entry."
        )
    return AuditCheck(
        check_id=check_id,
        name=name,
        formula=formula,
        datasheet_value=round(datasheet_val, 6),
        computed_value=round(computed_val, 6),
        unit=unit,
        relative_error_pct=round(rel_err, 3),
        warn_threshold_pct=warn_pct,
        fail_threshold_pct=fail_pct,
        status=status,
        notes=notes,
    )


ALPHA_CU_PER_K = 0.00393  # Copper winding temperature coefficient at 25 °C [1/K]


def estimate_hot_winding_temp_c(
    current_a: float,
    r_25_ohm: float,
    r_th_total_k_per_w: float,
    t_amb_c: float = 25.0,
    alpha_cu: float = ALPHA_CU_PER_K,
) -> float | None:
    """Self-consistent steady-state winding temperature including hot copper resistance R(T).

    Solves T_w - T_amb = R_th * I^2 * R_25 * (1 + alpha_Cu * (T_w - 25)).
    Returns None if thermal runaway occurs (denominator <= 0).
    """
    p_cold = (current_a**2) * r_25_ohm
    dt_cold = p_cold * r_th_total_k_per_w
    denom = 1.0 - alpha_cu * dt_cold
    if denom <= 1e-6:
        return None
    # Include ambient offset relative to 25 °C reference if t_amb_c != 25 °C
    numer = dt_cold * (1.0 + alpha_cu * (t_amb_c - 25.0))
    return t_amb_c + numer / denom


def run_dc_motor_audit(
    spec: DcMotorSpec,
    document: ParsedDocument,
    extractor_name: str,
) -> AuditReport:
    """Execute deterministic physics consistency checks on normalized SI motor parameters."""
    si, norm_params, warnings = normalize_dc_motor(spec)
    checks: list[AuditCheck] = []

    # CHK-01: Positivity & physical bounds of core and optional state-space parameters
    core_vals = {"U_N": si.U_n, "R": si.R, "L": si.L, "k_t": si.k_t, "k_e": si.k_e, "J": si.J}
    non_pos_core = [k for k, v in core_vals.items() if v <= 0 or not math.isfinite(v)]
    opt_pos_vals = {
        "omega_0": si.omega_0,
        "omega_N": si.omega_n,
        "M_N": si.M_n,
        "I_N": si.I_n,
        "M_stall": si.M_stall,
        "I_stall": si.I_stall,
        "tau_m": si.tau_m,
        "dn/dM": si.dn_dM,
        "R_th1": si.R_th1,
        "R_th2": si.R_th2,
    }
    bad_opt = [k for k, v in opt_pos_vals.items() if v is not None and (v <= 0 or not math.isfinite(v))]
    if si.I_0 is not None and (si.I_0 < 0 or not math.isfinite(si.I_0)):
        bad_opt.append("I_0")
    if si.eta_max is not None and (si.eta_max <= 0 or si.eta_max > 1.0 or not math.isfinite(si.eta_max)):
        bad_opt.append("eta_max")
    if si.T_max_c is not None and (not math.isfinite(si.T_max_c) or si.T_max_c < -50.0 or si.T_max_c > 500.0):
        bad_opt.append("T_max")

    all_bad = non_pos_core + bad_opt
    checked_total = len(core_vals) + sum(1 for v in opt_pos_vals.values() if v is not None) + sum(
        1 for v in (si.I_0, si.eta_max, si.T_max_c) if v is not None
    )
    checks.append(
        AuditCheck(
            check_id="CHK-01",
            name="Parameter positivity & physical bounds",
            formula="U_N, R, L, k_t, k_e, J > 0",
            datasheet_value=float(checked_total - len(all_bad)),
            computed_value=float(checked_total),
            unit="params",
            relative_error_pct=0.0 if not all_bad else round(len(all_bad) / max(checked_total, 1) * 100.0, 2),
            warn_threshold_pct=0.0,
            fail_threshold_pct=0.0,
            status=AuditStatus.PASS if not all_bad else AuditStatus.FAIL,
            notes=(
                f"All {checked_total} checked electromechanical and thermal parameters satisfy physical sign bounds."
                if not all_bad
                else f"Invalid out-of-bounds/non-positive parameter(s): {', '.join(all_bad)}."
            ),
        )
    )

    if non_pos_core:
        warnings.append(
            f"Aborted downstream electromechanical checks because core parameter(s) {', '.join(non_pos_core)} are <= 0 or non-finite."
        )
        return AuditReport(
            component_type="dc_motor",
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

    # CHK-02: Energy conservation identity k_t == k_e in SI units (N*m/A == V*s/rad)
    checks.append(
        _evaluate_relative_check(
            check_id="CHK-02",
            name="Electromechanical identity (k_t = k_e)",
            formula="k_t [N*m/A] = k_e [V*s/rad] = 60 / (2*pi*k_n)",
            datasheet_val=si.k_t * 1000.0,
            computed_val=si.k_e * 1000.0,
            unit="mNm/A",
            warn_pct=3.0,
            fail_pct=8.0,
            note_ok="Energy conservation identity holds cleanly in SI units",
        )
    )

    # CHK-03: Stall current I_stall = U_N / R
    i_stall_calc = si.U_n / si.R
    if si.I_stall is not None:
        checks.append(
            _evaluate_relative_check(
                check_id="CHK-03",
                name="Stall current (Ohm's law)",
                formula="I_stall = U_N / R",
                datasheet_val=si.I_stall,
                computed_val=i_stall_calc,
                unit="A",
                warn_pct=5.0,
                fail_pct=15.0,
                note_ok="Stall current matches U_N / R",
            )
        )

    # CHK-04: Stall torque M_stall = k_t * (U_N / R)
    m_stall_calc = si.k_t * i_stall_calc
    if si.M_stall is not None:
        checks.append(
            _evaluate_relative_check(
                check_id="CHK-04",
                name="Stall torque consistency",
                formula="M_stall = k_t * (U_N / R)",
                datasheet_val=si.M_stall * 1000.0,
                computed_val=m_stall_calc * 1000.0,
                unit="mNm",
                warn_pct=5.0,
                fail_pct=15.0,
                note_ok="Stall torque agrees with electromagnetic model",
            )
        )

    # CHK-05: Mechanical time constant tau_m = (R * J) / (k_t * k_e)
    tau_m_calc = (si.R * si.J) / (si.k_t * si.k_e)
    if si.tau_m is not None:
        checks.append(
            _evaluate_relative_check(
                check_id="CHK-05",
                name="Mechanical time constant",
                formula="tau_m = (R * J) / (k_t * k_e)",
                datasheet_val=si.tau_m * 1000.0,
                computed_val=tau_m_calc * 1000.0,
                unit="ms",
                warn_pct=6.0,
                fail_pct=15.0,
                note_ok="Mechanical time constant matches R, J, k_t, k_e",
            )
        )

    # CHK-06: No-load speed n_0 = (U_N - R * I_0) / k_e
    if si.omega_0 is not None:
        i0_eff = si.I_0 or 0.0
        omega_0_calc = (si.U_n - si.R * i0_eff) / si.k_e
        n0_ds_rpm = si.omega_0 * 60.0 / (2.0 * math.pi)
        n0_calc_rpm = omega_0_calc * 60.0 / (2.0 * math.pi)
        checks.append(
            _evaluate_relative_check(
                check_id="CHK-06",
                name="No-load speed equilibrium",
                formula="n_0 = ((U_N - R * I_0) / k_e) * 60/(2*pi)",
                datasheet_val=n0_ds_rpm,
                computed_val=n0_calc_rpm,
                unit="rpm",
                warn_pct=5.0,
                fail_pct=12.0,
                note_ok="No-load speed matches back-EMF voltage balance",
            )
        )

    # CHK-07: Speed/torque gradient dn/dM = (R / (k_t * k_e)) * 60/(2*pi)
    if si.dn_dM is not None:
        grad_calc_si = si.R / (si.k_t * si.k_e)
        # Convert to rpm/mNm for human-readable engineering reporting
        factor = (60.0 / (2.0 * math.pi)) * 1e-3
        checks.append(
            _evaluate_relative_check(
                check_id="CHK-07",
                name="Speed/torque gradient",
                formula="dn/dM = (R / (k_t * k_e)) * 60/(2*pi)",
                datasheet_val=si.dn_dM * factor,
                computed_val=grad_calc_si * factor,
                unit="rpm/mNm",
                warn_pct=6.0,
                fail_pct=15.0,
                note_ok="Speed/torque slope matches electromechanical impedance",
            )
        )

    # CHK-08: Nominal operating point current balance I_N = I_0 + M_N / k_t
    if si.I_n is not None and si.M_n is not None:
        i_n_calc = (si.I_0 or 0.0) + si.M_n / si.k_t
        checks.append(
            _evaluate_relative_check(
                check_id="CHK-08",
                name="Nominal current-torque balance",
                formula="I_N = I_0 + M_N / k_t",
                datasheet_val=si.I_n,
                computed_val=i_n_calc,
                unit="A",
                warn_pct=8.0,
                fail_pct=18.0,
                note_ok="Nominal current agrees with torque constant and no-load losses",
            )
        )

    # CHK-09: Maximum theoretical efficiency eta_max = (1 - sqrt(I_0 / I_stall))^2
    if si.eta_max is not None and si.I_0 is not None and si.I_0 > 0:
        ratio = min(si.I_0 / i_stall_calc, 0.9999)
        eta_calc_pct = ((1.0 - math.sqrt(ratio)) ** 2) * 100.0
        checks.append(
            _evaluate_relative_check(
                check_id="CHK-09",
                name="Theoretical peak efficiency",
                formula="eta_max = (1 - sqrt(I_0 / I_stall))^2",
                datasheet_val=si.eta_max * 100.0,
                computed_val=eta_calc_pct,
                unit="%",
                warn_pct=5.0,
                fail_pct=12.0,
                note_ok="Datasheet peak efficiency is consistent with I_0 / I_stall",
            )
        )

    # CHK-10: Electro-thermal steady-state check using self-consistent hot copper resistance R(T)
    if (
        si.T_max_c is not None
        and si.I_n is not None
        and si.I_n > 0
        and si.R_th1 is not None
        and si.R_th1 > 0
        and si.R_th2 is not None
        and si.R_th2 > 0
    ):
        r_th_free = si.R_th1 + si.R_th2
        r_th_flange = si.R_th1 + 0.5 * si.R_th2
        t_hot_free = estimate_hot_winding_temp_c(si.I_n, si.R, r_th_free, t_amb_c=25.0)
        t_hot_flange = estimate_hot_winding_temp_c(si.I_n, si.R, r_th_flange, t_amb_c=25.0)

        if t_hot_flange is None or t_hot_flange > si.T_max_c:
            calc_disp = None if t_hot_free is None else round(t_hot_free, 2)
            rel_pct = (
                None
                if t_hot_free is None
                else round(max(0.0, (t_hot_free - si.T_max_c) / max(abs(si.T_max_c), 1.0) * 100.0), 3)
            )
            flange_txt = "thermal runaway" if t_hot_flange is None else f"{t_hot_flange:.1f} °C"
            checks.append(
                AuditCheck(
                    check_id="CHK-10",
                    name="Thermal steady-state limit (hot R(T))",
                    formula="T_w = 25 + R_th*I_N^2*R_25 / (1 - alpha_Cu*R_th*I_N^2*R_25) <= T_max",
                    datasheet_value=round(si.T_max_c, 2),
                    computed_value=calc_disp,
                    unit="°C",
                    relative_error_pct=rel_pct,
                    warn_threshold_pct=0.0,
                    fail_threshold_pct=0.0,
                    status=AuditStatus.FAIL,
                    notes=(
                        f"Thermal limit violated even with standard 50% flange derating ({flange_txt} > T_max {si.T_max_c:.1f} °C). "
                        "Verify R, I_N, R_th, or T_max units."
                    ),
                )
            )
        elif t_hot_free is None or t_hot_free > si.T_max_c:
            calc_disp = None if t_hot_free is None else round(t_hot_free, 2)
            rel_pct = (
                None
                if t_hot_free is None
                else round(max(0.0, (t_hot_free - si.T_max_c) / max(abs(si.T_max_c), 1.0) * 100.0), 3)
            )
            free_txt = "runaway" if t_hot_free is None else f"{t_hot_free:.1f} °C"
            checks.append(
                AuditCheck(
                    check_id="CHK-10",
                    name="Thermal steady-state limit (hot R(T))",
                    formula="T_w = 25 + R_th*I_N^2*R_25 / (1 - alpha_Cu*R_th*I_N^2*R_25) <= T_max",
                    datasheet_value=round(si.T_max_c, 2),
                    computed_value=calc_disp,
                    unit="°C",
                    relative_error_pct=rel_pct,
                    warn_threshold_pct=0.0,
                    fail_threshold_pct=0.0,
                    status=AuditStatus.WARN,
                    notes=(
                        f"Unmounted free-air hot-R(T) estimate ({free_txt}) exceeds T_max ({si.T_max_c:.1f} °C), "
                        f"but standard flange mounting (0.5*R_th2) yields {t_hot_flange:.1f} °C <= T_max."
                    ),
                )
            )
        else:
            checks.append(
                AuditCheck(
                    check_id="CHK-10",
                    name="Thermal steady-state limit (hot R(T))",
                    formula="T_w = 25 + R_th*I_N^2*R_25 / (1 - alpha_Cu*R_th*I_N^2*R_25) <= T_max",
                    datasheet_value=round(si.T_max_c, 2),
                    computed_value=round(t_hot_free, 2),
                    unit="°C",
                    relative_error_pct=0.0,
                    warn_threshold_pct=0.0,
                    fail_threshold_pct=0.0,
                    status=AuditStatus.PASS,
                    notes=(
                        f"Free-air hot-R(T) steady-state winding temp ({t_hot_free:.1f} °C) stays within "
                        f"T_max ({si.T_max_c:.1f} °C)."
                    ),
                )
            )

    # Overall status aggregation
    if any(c.status == AuditStatus.FAIL for c in checks):
        overall = AuditStatus.FAIL
    elif any(c.status == AuditStatus.WARN for c in checks):
        overall = AuditStatus.WARN
    else:
        overall = AuditStatus.PASS

    return AuditReport(
        component_type="dc_motor",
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


def _export_matlab_script(spec: DcMotorSpec, si: DcMotorSiParams, script_path: Path, t_end: float, t_load: float, m_load: float) -> None:
    """Generate a self-contained MATLAB (.m) Control System Toolbox state-space verification script."""
    name_comment = _matlab_comment(spec.component_name)
    name_str = _matlab_str(spec.component_name)
    content = f"""%% Auto-generated by datasheet-to-sim (d2s)
% Component: {name_comment}
% Verified SI Parameters (Permanent-Magnet DC Motor)

clear; clc;

%% 1. Verified SI Parameters
U_n   = {si.U_n:.6g};      % Nominal voltage [V]
R     = {si.R:.6g};      % Terminal resistance [Ohm]
L     = {si.L:.6e};   % Terminal inductance [H]
k_t   = {si.k_t:.6g};     % Torque constant [N*m/A]
k_e   = {si.k_e:.6g};     % Back-EMF constant [V*s/rad]
J     = {si.J:.6e};   % Rotor inertia [kg*m^2]
b     = {si.b:.6e};   % Viscous friction [N*m*s/rad]
M_load = {m_load:.6g};     % Rated step load torque [N*m]

%% 2. Coupled State-Space Model: x = [i; omega], u = [U; T_L]
A = [-R/L,   -k_e/L;
      k_t/J, -b/J];
B = [ 1/L,    0;
      0,     -1/J];
C = [ 1,      0;
      0,      60/(2*pi)];  % Outputs: [Current (A); Speed (rpm)]
D = zeros(2, 2);

sys = ss(A, B, C, D);
sys.StateName  = {{'ArmatureCurrent_A', 'AngularVelocity_rad_s'}};
sys.InputName  = {{'SupplyVoltage_V', 'LoadTorque_Nm'}};
sys.OutputName = {{'Current_A', 'Speed_rpm'}};

%% 3. Step Voltage + Load Disturbance Simulation
t = linspace(0, {t_end:.6g}, 2000)';
u_vec = [U_n * ones(size(t)), M_load * (t >= {t_load:.6g})];
[y, t_out] = lsim(sys, u_vec, t);

figure('Name', '{name_str} Step & Load Response');
subplot(2,1,1);
plot(t_out*1e3, y(:,2), 'LineWidth', 1.6); grid on;
ylabel('Speed [rpm]'); title('{name_str} — Step Voltage & Load Disturbance');
subplot(2,1,2);
plot(t_out*1e3, y(:,1), 'LineWidth', 1.6); grid on;
xlabel('Time [ms]'); ylabel('Armature Current [A]');
"""
    script_path.write_text(content, encoding="utf-8")


def simulate_dc_motor(
    spec: DcMotorSpec,
    output_dir: Path,
    export_matlab: bool = False,
) -> SimulationResult:
    """Run coupled electromechanical ODE simulation (Radau), generate plots, CSV, and optional MATLAB script."""
    output_dir.mkdir(parents=True, exist_ok=True)
    si, _, warnings = normalize_dc_motor(spec)

    core_vals = {"U_N": si.U_n, "R": si.R, "L": si.L, "k_t": si.k_t, "k_e": si.k_e, "J": si.J}
    bad_core = [k for k, v in core_vals.items() if v <= 0 or not math.isfinite(v)]
    if bad_core:
        raise ValueError(
            f"Cannot simulate DC motor with non-positive or non-finite core parameter(s): {', '.join(bad_core)}."
        )

    tau_e = si.L / si.R
    tau_m_calc = (si.R * si.J) / (si.k_t * si.k_e)
    m_stall_calc = si.k_t * (si.U_n / si.R)
    m_load = si.M_n if si.M_n is not None else 0.10 * m_stall_calc

    # Choose simulation horizon based on mechanical time constant:
    # 10 * tau_m ensures even small no-load current (I_0 << I_stall) settles completely before load step
    t_load = max(10.0 * tau_m_calc, 0.020)
    t_end = 2.0 * t_load

    def ode_rhs(t: float, y: np.ndarray, load_torque: float) -> list[float]:
        i_arm, omega = float(y[0]), float(y[1])
        di_dt = (si.U_n - si.R * i_arm - si.k_e * omega) / si.L
        domega_dt = (si.k_t * i_arm - si.b * omega - load_torque) / si.J
        return [di_dt, domega_dt]

    # Integrate startup in two timescales (fast electrical inrush + mechanical settling) so i_peak_inrush
    # is never undersampled even when tau_e << tau_m (e.g., stiff ratio > 500:1).
    t_elec = min(t_load * 0.5, max(12.0 * tau_e, 1e-6))
    t_eval_1a = np.linspace(0.0, t_elec, 400)
    sol_1a = solve_ivp(
        lambda t, y: ode_rhs(t, y, 0.0),
        (0.0, t_elec),
        [0.0, 0.0],
        method="Radau",
        t_eval=t_eval_1a,
        max_step=max(tau_e / 5.0, 1e-8),
        rtol=1e-8,
        atol=1e-10,
    )
    if not sol_1a.success:
        raise RuntimeError(f"ODE solver failed during electrical startup segment: {sol_1a.message}")

    t_eval_1b = np.linspace(t_elec, t_load, 700)
    sol_1b = solve_ivp(
        lambda t, y: ode_rhs(t, y, 0.0),
        (t_elec, t_load),
        [float(sol_1a.y[0, -1]), float(sol_1a.y[1, -1])],
        method="Radau",
        t_eval=t_eval_1b,
        rtol=1e-8,
        atol=1e-10,
    )
    if not sol_1b.success:
        raise RuntimeError(f"ODE solver failed during mechanical startup segment: {sol_1b.message}")

    t_1 = np.concatenate([sol_1a.t, sol_1b.t[1:]])
    i_1 = np.concatenate([sol_1a.y[0], sol_1b.y[0, 1:]])
    omega_1 = np.concatenate([sol_1a.y[1], sol_1b.y[1, 1:]])

    t_eval_2 = np.linspace(t_load, t_end, 1000)
    sol_2 = solve_ivp(
        lambda t, y: ode_rhs(t, y, m_load),
        (t_load, t_end),
        [float(i_1[-1]), float(omega_1[-1])],
        method="Radau",
        t_eval=t_eval_2,
        rtol=1e-8,
        atol=1e-10,
    )
    if not sol_2.success:
        raise RuntimeError(f"ODE solver failed during load-step segment: {sol_2.message}")

    t_all = np.concatenate([t_1, sol_2.t[1:]])
    i_all = np.concatenate([i_1, sol_2.y[0, 1:]])
    omega_all = np.concatenate([omega_1, sol_2.y[1, 1:]])
    rpm_all = omega_all * (60.0 / (2.0 * math.pi))

    # Extract dynamic KPIs
    omega_ss_noload = float(omega_1[-1])
    rpm_ss_noload = omega_ss_noload * 60.0 / (2.0 * math.pi)
    i_ss_noload = float(i_1[-1])
    i_peak_inrush = float(np.max(i_1))

    # Rise time to 63.2% and 95% of unloaded steady-state speed
    idx_63 = int(np.argmax(omega_1 >= 0.6321 * omega_ss_noload))
    idx_95 = int(np.argmax(omega_1 >= 0.95 * omega_ss_noload))
    t_63_ms = float(t_1[idx_63] * 1e3)
    t_95_ms = float(t_1[idx_95] * 1e3)

    omega_ss_loaded = float(sol_2.y[1, -1])
    rpm_ss_loaded = omega_ss_loaded * 60.0 / (2.0 * math.pi)
    i_ss_loaded = float(sol_2.y[0, -1])
    p_mech_loaded = m_load * omega_ss_loaded
    p_el_loaded = si.U_n * i_ss_loaded
    eta_loaded_pct = (p_mech_loaded / p_el_loaded * 100.0) if p_el_loaded > 0 else 0.0

    # Steady-state torque-speed & efficiency curves
    torque_grid_nm = np.linspace(0.0, m_stall_calc * 0.999, 400)
    # Exact steady-state solution of: U_n = R*I + k_e*omega, k_t*I = b*omega + M_L
    denom = si.R * si.b + si.k_t * si.k_e
    omega_curve = np.maximum((si.k_t * si.U_n - si.R * torque_grid_nm) / denom, 0.0)
    i_curve = (si.b * si.U_n + si.k_e * torque_grid_nm) / denom
    rpm_curve = omega_curve * (60.0 / (2.0 * math.pi))
    p_mech_curve = torque_grid_nm * omega_curve
    p_el_curve = si.U_n * i_curve
    eta_curve_pct = np.where(p_el_curve > 1e-9, (p_mech_curve / p_el_curve) * 100.0, 0.0)
    peak_eta_sim_pct = float(np.max(eta_curve_pct))
    peak_power_w = float(np.max(p_mech_curve))

    # Thermal steady-state winding temperature estimate at simulated loaded current I_sim using hot R(T)
    winding_temp_est_c: float | None = None
    thermal_runaway = False
    if si.R_th1 is not None and si.R_th1 > 0 and si.R_th2 is not None and si.R_th2 > 0:
        r_th_free = si.R_th1 + si.R_th2
        winding_temp_est_c = estimate_hot_winding_temp_c(i_ss_loaded, si.R, r_th_free, t_amb_c=25.0)
        if winding_temp_est_c is None:
            thermal_runaway = True
            warnings.append(
                "Hot-resistance thermal model predicts thermal runaway at simulated loaded current I_sim under free-air R_th."
            )
        elif si.T_max_c is not None and winding_temp_est_c > si.T_max_c:
            t_flange = estimate_hot_winding_temp_c(i_ss_loaded, si.R, si.R_th1 + 0.5 * si.R_th2, t_amb_c=25.0)
            flange_note = (
                f"flange-mounted (0.5·R_th2) estimate is {t_flange:.1f} °C"
                if t_flange is not None
                else "even flange-mounted estimate reaches thermal runaway"
            )
            in_note = f" (vs. datasheet I_N = {si.I_n:.2f} A in CHK-10)" if si.I_n is not None else ""
            warnings.append(
                f"At simulated steady load current I_sim = {i_ss_loaded:.3f} A{in_note}, free-air hot-R(T) reaches "
                f"{winding_temp_est_c:.1f} °C (> T_max = {si.T_max_c:.1f} °C); {flange_note}."
            )

    artifacts: list[SimulationArtifact] = []

    # Save time-series CSV
    csv_path = output_dir / "step_response.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["time_ms", "speed_rpm", "omega_rad_s", "current_A", "load_torque_mNm"])
        for t_s, rpm_v, om_v, i_v in zip(t_all, rpm_all, omega_all, i_all, strict=True):
            load_mnm = (m_load * 1e3) if t_s >= t_load else 0.0
            writer.writerow([f"{t_s*1e3:.4f}", f"{rpm_v:.3f}", f"{om_v:.4f}", f"{i_v:.5f}", f"{load_mnm:.3f}"])
    artifacts.append(SimulationArtifact(kind="csv", title="Step & Load Response CSV", path=csv_path))

    # Plot 1: Step Voltage Startup + Load Torque Disturbance
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.edgecolor": "#94a3b8",
            "axes.linewidth": 0.8,
            "grid.color": "#e2e8f0",
            "grid.linewidth": 0.7,
        }
    )
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.6, 4.6), sharex=True, dpi=240)
    t_ms = t_all * 1e3
    t_load_ms = t_load * 1e3

    ax1.plot(t_ms, rpm_all, color="#0f4c81", linewidth=2.0, label="Simulated speed $n(t)$")
    ax1.axvline(t_load_ms, color="#dc2626", linestyle="--", linewidth=1.1, label=f"Load step $M_L = {m_load*1e3:.1f}$ mN·m")
    if si.omega_n is not None:
        ax1.axhline(
            si.omega_n * 60.0 / (2.0 * math.pi),
            color="#059669",
            linestyle=":",
            linewidth=1.2,
            label=f"Datasheet $n_N = {si.omega_n*60/(2*math.pi):.0f}$ rpm",
        )
    ax1.set_ylabel("Speed [rpm]", fontsize=9.5, fontweight="bold")
    ax1.set_title(
        f"{spec.component_name} — Step ($U_N={si.U_n:.1f}$ V) & Load Disturbance",
        fontsize=9.4,
        fontweight="bold",
        color="#0f2b46",
    )
    ax1.grid(True)
    ax1.legend(loc="lower right", fontsize=8, frameon=True, facecolor="white", framealpha=0.92)

    ax2.plot(t_ms, i_all, color="#d97706", linewidth=2.0, label="Armature current $i(t)$")
    ax2.axvline(t_load_ms, color="#dc2626", linestyle="--", linewidth=1.1)
    if si.I_n is not None:
        ax2.axhline(si.I_n, color="#059669", linestyle=":", linewidth=1.2, label=f"Datasheet $I_N = {si.I_n:.2f}$ A")
    ax2.set_xlabel("Time [ms]", fontsize=9.5, fontweight="bold")
    ax2.set_ylabel("Current [A]", fontsize=9.5, fontweight="bold")
    ax2.grid(True)
    ax2.legend(loc="upper right", fontsize=8, frameon=True, facecolor="white", framealpha=0.92)

    fig.tight_layout()
    plot1_path = output_dir / "step_and_load_response.png"
    fig.savefig(plot1_path, dpi=240)
    plt.close(fig)
    artifacts.append(SimulationArtifact(kind="plot", title="Step & Load Response", path=plot1_path))

    # Plot 2: Steady-State Speed-Torque, Efficiency & Power Characteristic
    fig, ax1 = plt.subplots(figsize=(7.6, 4.0), dpi=240)
    torque_mnm = torque_grid_nm * 1e3

    l1 = ax1.plot(torque_mnm, rpm_curve, color="#0f4c81", linewidth=2.0, label="Speed $n(M)$ [rpm]")
    ax1.set_xlabel("Load Torque $M_L$ [mN·m]", fontsize=9.5, fontweight="bold")
    ax1.set_ylabel("Speed [rpm]", fontsize=9.5, fontweight="bold", color="#0f4c81")
    ax1.tick_params(axis="y", labelcolor="#0f4c81")
    ax1.grid(True)

    ax2 = ax1.twinx()
    l2 = ax2.plot(torque_mnm, eta_curve_pct, color="#059669", linewidth=1.9, label="Efficiency $\\eta(M)$ [%]")
    l3 = ax2.plot(torque_mnm, p_mech_curve, color="#7c3aed", linewidth=1.6, linestyle="--", label=r"Mech. Power $P_{\mathrm{mech}}$ [W]")
    ax2.set_ylabel("Efficiency [%] / Mech. Power [W]", fontsize=9.5, fontweight="bold", color="#059669")
    ax2.set_ylim(0, max(105.0, peak_power_w * 1.12))

    # Highlight rated operating point
    l4 = [ax1.axvline(m_load * 1e3, color="#dc2626", linestyle=":", linewidth=1.3, label=f"Nominal load $M_N = {m_load*1e3:.1f}$ mN·m")]
    ax1.scatter([m_load * 1e3], [rpm_ss_loaded], color="#dc2626", zorder=5, s=36)
    ax2.scatter([m_load * 1e3], [eta_loaded_pct], color="#059669", zorder=5, s=36)

    # Place legend cleanly ABOVE the axes so it NEVER collides with the power or speed curves
    lines = l1 + l2 + l3 + l4
    labels = [ln.get_label() for ln in lines]
    fig.suptitle(
        f"{spec.component_name} — Speed, Efficiency & Power Curves",
        fontsize=9.4,
        fontweight="bold",
        color="#0f2b46",
        y=0.985,
    )
    fig.legend(
        lines,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.935),
        ncol=2,
        fontsize=8,
        frameon=True,
        facecolor="white",
        framealpha=0.96,
        edgecolor="#cbd5e1",
    )

    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.83))
    plot2_path = output_dir / "torque_speed_characteristic.png"
    fig.savefig(plot2_path, dpi=240)
    plt.close(fig)
    artifacts.append(SimulationArtifact(kind="plot", title="Speed-Torque & Efficiency Curve", path=plot2_path))

    if export_matlab:
        matlab_path = output_dir / "simulate_dc_motor.m"
        _export_matlab_script(spec, si, matlab_path, t_end=t_end, t_load=t_load, m_load=m_load)
        artifacts.append(SimulationArtifact(kind="matlab", title="MATLAB State-Space Script", path=matlab_path))

    kpis: dict[str, Any] = {
        "electrical_time_constant_ms": round(tau_e * 1e3, 4),
        "mechanical_time_constant_ms": round(tau_m_calc * 1e3, 3),
        "timescale_ratio_tau_m_over_tau_e": round(tau_m_calc / max(tau_e, 1e-12), 2),
        "inrush_peak_current_A": round(i_peak_inrush, 3),
        "rise_time_63pct_ms": round(t_63_ms, 3),
        "settling_time_95pct_ms": round(t_95_ms, 3),
        "noload_steady_speed_rpm": round(rpm_ss_noload, 1),
        "noload_steady_current_mA": round(i_ss_noload * 1e3, 2),
        "load_step_torque_mNm": round(m_load * 1e3, 2),
        "loaded_steady_speed_rpm": round(rpm_ss_loaded, 1),
        "loaded_steady_current_A": round(i_ss_loaded, 3),
        "loaded_mech_power_W": round(p_mech_loaded, 2),
        "loaded_elec_power_W": round(p_el_loaded, 2),
        "loaded_efficiency_pct": round(eta_loaded_pct, 2),
        "simulated_peak_efficiency_pct": round(peak_eta_sim_pct, 2),
        "simulated_peak_mech_power_W": round(peak_power_w, 2),
        "inferred_viscous_friction_Nms_rad": float(f"{si.b:.4e}"),
    }
    if winding_temp_est_c is not None:
        kpis["est_steady_winding_temp_hot_R_C"] = round(winding_temp_est_c, 1)
        if si.T_max_c is not None:
            kpis["thermal_margin_vs_Tmax_K"] = round(si.T_max_c - winding_temp_est_c, 1)
    elif thermal_runaway:
        kpis["est_steady_winding_temp_hot_R_C"] = "THERMAL_RUNAWAY"

    return SimulationResult(
        component_type="dc_motor",
        component_name=spec.component_name,
        kpis=kpis,
        artifacts=artifacts,
        notes=warnings,
    )


class DcMotorPlugin:
    """ComponentPlugin implementation for Permanent-Magnet Brushed DC Motors."""

    component_type: str = "dc_motor"
    display_name: str = "Permanent-Magnet DC Motor"
    description: str = (
        "Coupled 2nd-order electromechanical state-space model with up to 10-point physics & thermal audit, "
        "dual-timescale step/load transient simulation, speed-torque curves, and optional MATLAB export."
    )
    spec_model: type[BaseModel] = DcMotorSpec

    def extract_deterministic(
        self, document: ParsedDocument, variant: str | None = None
    ) -> DcMotorSpec:
        """Deterministically parse single- and multi-variant DC motor PDFs with full provenance."""
        found: dict[str, MeasuredValue] = {}
        component_name = Path(document.file_name).stem
        manufacturer: str | None = None
        part_number: str | None = None

        variant_codes, aliases_per_col, voltages = _detect_catalog_variants(document)
        is_multi_variant = len(variant_codes) > 1
        col_idx = (
            _select_variant_index(variant_codes, aliases_per_col, voltages, requested=variant)
            if is_multi_variant
            else 0
        )
        expected_cols = len(variant_codes) if is_multi_variant else None

        # Detect manufacturer, series/model designation, and part number from page 1
        if document.pages:
            p1_text = document.pages[0].text
            first_lines = [ln.strip() for ln in p1_text.splitlines() if ln.strip()]
            if re.search(r"faulhaber", p1_text, re.I):
                manufacturer = "FAULHABER"
            elif re.search(r"maxon", p1_text, re.I):
                manufacturer = "maxon"

            series_m = re.search(r"Series\s+([A-Za-z0-9 ._/-]+)", p1_text)
            re_m = re.search(r"\b(RE\s*\d+|A-max\s*\d+|DCX\s*\d+|EC-max\s*\d+)\b", p1_text)
            if series_m:
                component_name = f"{manufacturer + ' ' if manufacturer else ''}{series_m.group(1).strip()}"
            elif re_m:
                component_name = f"{manufacturer + ' ' if manufacturer else ''}{re_m.group(1).strip()}"
            elif first_lines:
                header_m = re.match(
                    r"^([A-Za-z0-9][A-Za-z0-9\-_. ]{2,40}?)(?:\s+[—–|]|\s+Ø|\s*$)", first_lines[0]
                )
                if header_m:
                    component_name = header_m.group(1).strip()

            pn_m = re.search(r"Part\s*No\.?\s*[:#]?\s*([A-Za-z0-9\-_.]+)", p1_text, re.I)
            if pn_m:
                part_number = pn_m.group(1).strip()

        if is_multi_variant:
            chosen_code = variant_codes[col_idx]
            part_number = chosen_code
            v_suffix = f", {voltages[col_idx]:g} V" if col_idx < len(voltages) else ""
            component_name = f"{component_name} [{chosen_code}{v_suffix}]"

        # Pass 1: Structured single-variant PDF tables (skip on multi-variant catalogs where text rows align cleaner)
        if not is_multi_variant:
            for page in document.pages:
                for table in page.tables:
                    for row in table.rows:
                        if not row:
                            continue
                        label_cell = row[0]
                        for field_name, pattern in _LABEL_PATTERNS:
                            if field_name in found:
                                continue
                            if pattern.search(label_cell):
                                parsed = _extract_value_unit_from_row(row)
                                if parsed is not None:
                                    val, unit = parsed
                                    found[field_name] = MeasuredValue(
                                        value=val,
                                        unit=unit,
                                        source_page=page.page_number,
                                        source_quote=" | ".join(c for c in row if c),
                                    )

        # Pass 2: Line-by-line extraction supporting single-variant AND multi-variant catalog tables
        for page in document.pages:
            for raw_line in page.text.splitlines():
                line = raw_line.strip()
                if not line:
                    continue
                for field_name, pattern in _LABEL_PATTERNS:
                    if field_name in found:
                        continue
                    match = pattern.search(line)
                    if not match:
                        continue
                    parsed_multi = _parse_tail_values_and_unit(
                        line[match.end() :], expected_count=expected_cols
                    )
                    if parsed_multi is None:
                        continue
                    vals, unit = parsed_multi
                    if is_multi_variant:
                        if len(vals) == len(variant_codes):
                            chosen_val = vals[col_idx]
                        elif len(vals) == 1:
                            # Shared series-wide spec (e.g. thermal resistance, max winding temp)
                            chosen_val = vals[0]
                        else:
                            continue
                    else:
                        chosen_val = vals[0]

                    found[field_name] = MeasuredValue(
                        value=chosen_val,
                        unit=unit,
                        source_page=page.page_number,
                        source_quote=line,
                    )

        required = [
            "nominal_voltage",
            "terminal_resistance",
            "terminal_inductance",
            "torque_constant",
            "speed_constant",
            "rotor_inertia",
        ]
        missing = [k for k in required if k not in found]
        if missing:
            raise ValueError(
                f"Deterministic extractor could not find required DC motor parameters in "
                f"'{document.file_name}': {', '.join(missing)}. "
                "Consider using an LLM extractor (--extractor gemini|openai|ollama) for non-standard layouts."
            )

        if not is_multi_variant and variant is not None and variant.strip():
            req_norm = re.sub(r"\s+", "", variant.strip()).lower()
            haystack = re.sub(r"\s+", "", f"{component_name} {part_number or ''}").lower()
            v_nom = found["nominal_voltage"]
            m_v = re.fullmatch(r"(\d+(?:\.\d+)?)v", req_norm)
            v_match = bool(m_v and abs(float(m_v.group(1)) - v_nom.value) < 1e-6)
            if req_norm not in haystack and not v_match:
                raise ValueError(
                    f"Requested variant {variant!r} did not match single-variant DC motor datasheet "
                    f"'{component_name}' (part_number={part_number!r}, nominal_voltage={v_nom.value:g} {v_nom.unit}). "
                    "Omit --variant or use an LLM extractor for non-standard multi-column layouts."
                )

        return DcMotorSpec(
            component_name=component_name,
            manufacturer=manufacturer,
            part_number=part_number,
            **found,
        )

    def extraction_prompt_guidance(self) -> str:
        return (
            "Extract DC permanent-magnet motor specifications from the datasheet tables. "
            "Pay special attention to units such as mNm/A, rpm/V, g·cm², mH, Ohm, ms, and mA. "
            "Do NOT convert rpm/V into V*s/rad or mNm into Nm — record the exact datasheet number and unit."
        )

    def audit(
        self,
        spec: BaseModel,
        document: ParsedDocument,
        extractor_name: str,
    ) -> AuditReport:
        motor_spec = DcMotorSpec.model_validate(spec)
        return run_dc_motor_audit(motor_spec, document=document, extractor_name=extractor_name)

    def simulate(
        self,
        spec: BaseModel,
        output_dir: Path,
        export_matlab: bool = False,
    ) -> SimulationResult:
        motor_spec = DcMotorSpec.model_validate(spec)
        return simulate_dc_motor(motor_spec, output_dir=output_dir, export_matlab=export_matlab)

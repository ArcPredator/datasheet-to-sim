"""Engineering unit parsing and strict case-sensitive SI normalization powered by Pint."""

from __future__ import annotations

import math
import re

import pint

ureg = pint.UnitRegistry()
ureg.define("krpm = 1000 * rpm")
Q_ = ureg.Quantity


class UnitValidationError(ValueError):
    """Raised when a datasheet unit is unknown or dimensionally incompatible."""


# Strictly CASE-SENSITIVE canonical replacements from European/ISO datasheet notation to Pint expressions.
# IMPORTANT: Never `.lower()` before lookup — SI prefixes are case-sensitive (`M` = mega vs `m` = milli,
# `Nm` = newton-meter vs `nm` = nanometer, `°C` = Celsius vs `C` = coulomb).
_EXACT_UNIT_MAP: dict[str, str] = {
    # Voltage
    "V": "volt",
    "Volt": "volt",
    "volt": "volt",
    "uV": "microvolt",
    "mV": "millivolt",
    "kV": "kilovolt",
    "MV": "megavolt",
    # Current
    "A": "ampere",
    "Ampere": "ampere",
    "ampere": "ampere",
    "uA": "microampere",
    "mA": "milliampere",
    "kA": "kiloampere",
    "MA": "megaampere",
    # Resistance (note: `Ohm`/`ohm` after `Ω` -> `Ohm` preserves prefix case M vs m!)
    "Ohm": "ohm",
    "ohm": "ohm",
    "uOhm": "microohm",
    "uohm": "microohm",
    "mOhm": "milliohm",
    "mohm": "milliohm",
    "kOhm": "kiloohm",
    "kohm": "kiloohm",
    "MOhm": "megaohm",
    "Mohm": "megaohm",
    "GOhm": "gigaohm",
    "Gohm": "gigaohm",
    # Inductance
    "H": "henry",
    "mH": "millihenry",
    "uH": "microhenry",
    "nH": "nanohenry",
    # Capacitance
    "F": "farad",
    "mF": "millifarad",
    "uF": "microfarad",
    "nF": "nanofarad",
    "pF": "picofarad",
    # Time
    "s": "second",
    "ms": "millisecond",
    "us": "microsecond",
    "ns": "nanosecond",
    "min": "minute",
    # Power
    "W": "watt",
    "mW": "milliwatt",
    "kW": "kilowatt",
    "MW": "megawatt",
    "GW": "gigawatt",
    # Frequency
    "Hz": "hertz",
    "mHz": "millihertz",
    "kHz": "kilohertz",
    "MHz": "megahertz",
    "GHz": "gigahertz",
    # Torque & electromechanical constants (lowercase `nm` intentionally NOT mapped -> Pint nanometer!)
    "Nm": "newton * meter",
    "N*m": "newton * meter",
    "mNm": "millinewton * meter",
    "mN*m": "millinewton * meter",
    "cNm": "centinewton * meter",
    "cN*m": "centinewton * meter",
    "Nm/A": "newton * meter / ampere",
    "N*m/A": "newton * meter / ampere",
    "mNm/A": "millinewton * meter / ampere",
    "mN*m/A": "millinewton * meter / ampere",
    # Speed & speed constants
    "rpm": "rpm",
    "RPM": "rpm",
    "1/min": "rpm",
    "min^-1": "rpm",
    "min-1": "rpm",
    "rad/s": "radian / second",
    "rpm/V": "rpm / volt",
    "RPM/V": "rpm / volt",
    "min^-1/V": "rpm / volt",
    "min-1/V": "rpm / volt",
    "1/(min*V)": "rpm / volt",
    "V/(rad/s)": "volt * second / radian",
    "V*s/rad": "volt * second / radian",
    "mV/rpm": "millivolt / rpm",
    "mV/RPM": "millivolt / rpm",
    "V/krpm": "volt / krpm",
    "V/kRPM": "volt / krpm",
    # Rotor inertia
    "g*cm^2": "gram * centimeter**2",
    "gcm^2": "gram * centimeter**2",
    "g*cm2": "gram * centimeter**2",
    "gcm2": "gram * centimeter**2",
    "kg*m^2": "kilogram * meter**2",
    "kgm^2": "kilogram * meter**2",
    "kg*cm^2": "kilogram * centimeter**2",
    "kgcm^2": "kilogram * centimeter**2",
    # Speed/torque gradient
    "rpm/mNm": "rpm / (millinewton * meter)",
    "rpm/(mN*m)": "rpm / (millinewton * meter)",
    "min^-1/mNm": "rpm / (millinewton * meter)",
    "min-1/mNm": "rpm / (millinewton * meter)",
    "min^-1/(mN*m)": "rpm / (millinewton * meter)",
    "min-1/(mN*m)": "rpm / (millinewton * meter)",
    "1/min/mNm": "rpm / (millinewton * meter)",
    "1/min/(mN*m)": "rpm / (millinewton * meter)",
    "rpm/Nm": "rpm / (newton * meter)",
    "rpm/(N*m)": "rpm / (newton * meter)",
    "min^-1/Nm": "rpm / (newton * meter)",
    "min-1/Nm": "rpm / (newton * meter)",
    "min^-1/(N*m)": "rpm / (newton * meter)",
    "min-1/(N*m)": "rpm / (newton * meter)",
    "1/min/Nm": "rpm / (newton * meter)",
    "1/min/(N*m)": "rpm / (newton * meter)",
    "1/min/V": "rpm / volt",
    "mV/min^-1": "millivolt / rpm",
    "mV/min-1": "millivolt / rpm",
    "V/min^-1": "volt / rpm",
    "V/min-1": "volt / rpm",
    # Efficiency & thermal
    "%": "percent",
    "K/W": "kelvin / watt",
    "°C/W": "kelvin / watt",
    "degC/W": "kelvin / watt",
    "°C": "degC",
    "degC": "degC",
    "°F": "degF",
    "degF": "degF",
    "K": "kelvin",
    "Kelvin": "kelvin",
    "kelvin": "kelvin",
}

_ROTATIONAL_TOKEN_RE = re.compile(r"\b(?:rpm|krpm|rad|radian|rev|revolution|turn|deg|degree)\b", re.IGNORECASE)


_FORBIDDEN_UNIT_CHARS = frozenset("#\r\n;[]`\\{}\"'")


def _normalize_typography(raw_unit: str) -> str:
    if any(ch in _FORBIDDEN_UNIT_CHARS for ch in raw_unit):
        raise UnitValidationError(
            f"Unit string {raw_unit!r} contains forbidden control or comment character(s)."
        )
    u = raw_unit.strip()
    if not u:
        raise UnitValidationError("Empty unit string.")
    u = (
        u.replace("·", "*")
        .replace("⋅", "*")
        .replace("•", "*")
        .replace("×", "*")
        .replace("²", "^2")
        .replace("³", "^3")
        .replace("⁻¹", "^-1")
        .replace("−", "-")
        .replace("Ω", "Ohm")
        .replace("Ω", "Ohm")
        .replace("µ", "u")
        .replace("μ", "u")
    )
    return re.sub(r"\s+", "", u)


def sanitize_unit_string(raw_unit: str) -> str:
    """Normalize typography (middle dots, superscripts, Ohm/micro symbols) while preserving SI prefix case."""
    u = _normalize_typography(raw_unit)
    if u in _EXACT_UNIT_MAP:
        return _EXACT_UNIT_MAP[u]
    # Preserve SI prefix case when passing compound expressions directly to Pint
    expr = re.sub(r"Ohm\b", "ohm", u)
    return expr.replace("^", "**")


def _sanitize_rotational_unit(raw_unit: str) -> str:
    """Normalize rotational datasheet units (mapping European min^-1 / 1/min to rpm) and block silent 2*pi errors."""
    u = _normalize_typography(raw_unit)
    if u in _EXACT_UNIT_MAP:
        expr = _EXACT_UNIT_MAP[u]
    else:
        # Map European rotational-speed compound shorthands BEFORE Pint interprets min**-1 as 1/minute (missing 2*pi!)
        expr = re.sub(r"min\^-1|min-1", "rpm", u)
        expr = re.sub(r"(?<![A-Za-z0-9])1/min(?![A-Za-z])", "rpm", expr)
        expr = re.sub(r"\b1/\(min\*([^()]+)\)", r"rpm/(\1)", expr)
        expr = expr.replace("mN*m", "(millinewton*meter)")
        expr = expr.replace("mNm", "(millinewton*meter)")
        expr = re.sub(r"(?<![a-zA-Z])N\*m(?![a-zA-Z])", "(newton*meter)", expr)
        expr = re.sub(r"(?<![a-zA-Z])Nm(?![a-zA-Z])", "(newton*meter)", expr)
        expr = re.sub(r"Ohm\b", "ohm", expr)
        expr = expr.replace("^", "**")

    if not _ROTATIONAL_TOKEN_RE.search(expr):
        raise UnitValidationError(
            f"Ambiguous non-rotational frequency unit '{raw_unit}' (missing explicit rpm, min^-1, or rad): "
            "rejected to prevent silent 2*pi scaling error."
        )
    return expr


def parse_quantity(value: float, raw_unit: str) -> pint.Quantity:
    """Parse a scalar value and unit string into a Pint Quantity."""
    if not math.isfinite(value):
        raise UnitValidationError(f"Non-finite numeric value: {value}")
    expr = sanitize_unit_string(raw_unit)
    try:
        return Q_(value, expr)
    except Exception as exc:
        raise UnitValidationError(
            f"Unrecognized or invalid unit '{raw_unit}' (normalized: '{expr}'): {exc}"
        ) from exc


def convert_to_target(value: float, raw_unit: str, target_unit: str) -> float:
    """Convert (value, raw_unit) strictly to target_unit, enforcing dimensional compatibility."""
    qty = parse_quantity(value, raw_unit)
    try:
        converted = qty.to(target_unit)
    except pint.DimensionalityError as exc:
        raise UnitValidationError(
            f"Dimensionality mismatch: cannot convert '{value} {raw_unit}' to '{target_unit}'."
        ) from exc
    return float(converted.magnitude)


def convert_dimensionless_fraction(value: float, raw_unit: str) -> float:
    """Convert a dimensionless scalar or percentage strictly via Pint to a unitless ratio (e.g. 85 % -> 0.85)."""
    if not math.isfinite(value):
        raise UnitValidationError(f"Non-finite numeric value: {value}")
    u = raw_unit.strip()
    if u in ("", "-", "1", "dimensionless"):
        return float(value)
    return convert_to_target(value, raw_unit, "dimensionless")


def convert_percentage(value: float, raw_unit: str) -> float:
    """Convert a percentage ('%') or dimensionless ratio (''/'-'/'1') strictly via Pint to percent."""
    if not math.isfinite(value):
        raise UnitValidationError(f"Non-finite numeric value: {value}")
    u = raw_unit.strip()
    if u in ("", "-", "1", "dimensionless"):
        return float(value) * 100.0
    return convert_to_target(value, raw_unit, "percent")


def convert_temperature_to_celsius(value: float, raw_unit: str) -> float:
    """Convert an absolute temperature (°C, K, °F) strictly via Pint to °C (rejects Coulomb 'C' or non-temperature)."""
    qty = parse_quantity(value, raw_unit)
    try:
        converted = qty.to("degC")
    except pint.DimensionalityError as exc:
        raise UnitValidationError(
            f"Dimensionality mismatch: cannot interpret '{value} {raw_unit}' as temperature (use °C, K, or °F)."
        ) from exc
    return float(converted.magnitude)


def convert_angular_speed_to_rad_s(value: float, raw_unit: str) -> float:
    """Convert rotational speed (rpm, min^-1, rad/s) to rad/s (rejects ambiguous Hz / 1/s)."""
    if not math.isfinite(value):
        raise UnitValidationError(f"Non-finite numeric value: {value}")
    expr = _sanitize_rotational_unit(raw_unit)
    try:
        return float(Q_(value, expr).to("radian / second").magnitude)
    except Exception as exc:
        raise UnitValidationError(
            f"Cannot interpret '{value} {raw_unit}' as angular speed (expected rpm, min^-1, or rad/s)."
        ) from exc


def convert_speed_constant_to_ke_si(value: float, raw_unit: str) -> float:
    """Convert speed constant k_n (e.g. rpm/V, 1/min/V) OR back-EMF constant k_e (V*s/rad, mV/rpm) to V*s/rad."""
    if value <= 0 or not math.isfinite(value):
        raise UnitValidationError(f"Speed/back-EMF constant must be positive, got {value}")

    expr = _sanitize_rotational_unit(raw_unit)
    try:
        qty = Q_(value, expr)
    except Exception as exc:
        raise UnitValidationError(
            f"Unrecognized speed/back-EMF constant unit '{raw_unit}' (normalized: '{expr}'): {exc}"
        ) from exc

    # Case 1: Speed constant k_n = omega / U  (e.g. rpm/V or rad/(s*V)) -> k_e = 1 / k_n
    try:
        omega_per_volt = qty.to("radian / (second * volt)").magnitude
        return float(1.0 / omega_per_volt)
    except pint.DimensionalityError:
        pass

    # Case 2: Direct back-EMF constant k_e = U / omega (e.g. V*s/rad, mV/rpm, V/krpm)
    try:
        ke_si = qty.to("volt * second / radian").magnitude
        return float(ke_si)
    except pint.DimensionalityError as exc:
        raise UnitValidationError(
            f"Cannot interpret '{value} {raw_unit}' (normalized: '{expr}') as speed constant "
            "(rpm/V) or back-EMF constant (V*s/rad, mV/rpm, V/krpm)."
        ) from exc


def convert_speed_torque_gradient_to_rad_s_per_nm(value: float, raw_unit: str) -> float:
    """Convert speed/torque gradient (e.g. rpm/mNm, min^-1/(mN*m)) to (rad/s) / (N*m)."""
    if not math.isfinite(value):
        raise UnitValidationError(f"Non-finite numeric value: {value}")
    expr = _sanitize_rotational_unit(raw_unit)
    try:
        return float(Q_(value, expr).to("radian / (second * newton * meter)").magnitude)
    except Exception as exc:
        raise UnitValidationError(
            f"Cannot interpret '{value} {raw_unit}' as speed/torque gradient (e.g. rpm/mNm, min^-1/(mN*m))."
        ) from exc

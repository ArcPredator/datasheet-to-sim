"""Unit tests for Pint-backed case-sensitive engineering unit parsing and strict dimensional checks."""

from __future__ import annotations

import math

import pytest

from datasheet_to_sim.core.units import (
    UnitValidationError,
    convert_angular_speed_to_rad_s,
    convert_dimensionless_fraction,
    convert_percentage,
    convert_speed_constant_to_ke_si,
    convert_speed_torque_gradient_to_rad_s_per_nm,
    convert_temperature_to_celsius,
    convert_to_target,
)


def test_standard_motor_unit_conversions() -> None:
    assert convert_to_target(95.0, "mNm", "newton * meter") == pytest.approx(0.095, rel=1e-6)
    assert convert_to_target(32.5, "mNm/A", "newton * meter / ampere") == pytest.approx(0.0325, rel=1e-6)
    assert convert_to_target(65.6, "g·cm²", "kilogram * meter**2") == pytest.approx(6.56e-6, rel=1e-6)
    assert convert_to_target(0.119, "mH", "henry") == pytest.approx(1.19e-4, rel=1e-6)
    assert convert_to_target(0.611, "Ω", "ohm") == pytest.approx(0.611, rel=1e-6)
    assert convert_to_target(137.0, "mA", "ampere") == pytest.approx(0.137, rel=1e-6)
    assert convert_to_target(3.80, "ms", "second") == pytest.approx(0.0038, rel=1e-6)


def test_si_prefix_case_sensitivity_never_corrupts_orders_of_magnitude() -> None:
    """P0 regression: M (mega) vs m (milli), Nm vs nm (nanometer), °C vs C (coulomb)."""
    # Resistance: MOhm / MΩ = 10^6 Ohm vs mOhm / mΩ = 10^-3 Ohm (10^9 ratio!)
    assert convert_to_target(2.5, "MOhm", "ohm") == pytest.approx(2.5e6, rel=1e-9)
    assert convert_to_target(2.5, "MΩ", "ohm") == pytest.approx(2.5e6, rel=1e-9)
    assert convert_to_target(2.5, "mOhm", "ohm") == pytest.approx(2.5e-3, rel=1e-9)
    assert convert_to_target(2.5, "mΩ", "ohm") == pytest.approx(2.5e-3, rel=1e-9)

    # Power & Voltage & Frequency: mega vs milli
    assert convert_to_target(1.2, "MW", "watt") == pytest.approx(1.2e6, rel=1e-9)
    assert convert_to_target(1.2, "mW", "watt") == pytest.approx(1.2e-3, rel=1e-9)
    assert convert_to_target(3.0, "MV", "volt") == pytest.approx(3.0e6, rel=1e-9)
    assert convert_to_target(3.0, "mV", "volt") == pytest.approx(3.0e-3, rel=1e-9)
    assert convert_to_target(5.0, "MHz", "hertz") == pytest.approx(5.0e6, rel=1e-9)
    assert convert_to_target(5.0, "mHz", "hertz") == pytest.approx(5.0e-3, rel=1e-9)

    # Torque (Nm) vs Length (nm = nanometer)
    assert convert_to_target(4.0, "Nm", "newton * meter") == pytest.approx(4.0, rel=1e-9)
    assert convert_to_target(500.0, "nm", "meter") == pytest.approx(500e-9, rel=1e-9)
    with pytest.raises(UnitValidationError):
        convert_to_target(4.0, "nm", "newton * meter")

    # Temperature (°C / K / °F) vs Electric Charge (C = Coulomb)
    assert convert_temperature_to_celsius(125.0, "°C") == pytest.approx(125.0, abs=1e-6)
    assert convert_temperature_to_celsius(398.15, "K") == pytest.approx(125.0, abs=1e-3)
    assert convert_temperature_to_celsius(257.0, "°F") == pytest.approx(125.0, abs=1e-3)
    with pytest.raises(UnitValidationError):
        convert_temperature_to_celsius(125.0, "C")


def test_speed_and_speed_constant_conversions() -> None:
    assert convert_angular_speed_to_rad_s(7030.0, "rpm") == pytest.approx(
        7030.0 * 2.0 * math.pi / 60.0, rel=1e-6
    )
    expected_ke = 60.0 / (2.0 * math.pi * 294.0)
    assert convert_speed_constant_to_ke_si(294.0, "rpm/V") == pytest.approx(expected_ke, rel=1e-5)
    assert convert_speed_constant_to_ke_si(294.0, "min⁻¹/V") == pytest.approx(expected_ke, rel=1e-5)
    assert convert_speed_constant_to_ke_si(0.0325, "V*s/rad") == pytest.approx(0.0325, rel=1e-6)
    v_per_krpm = 0.0325 * (1000.0 * 2.0 * math.pi / 60.0)
    assert convert_speed_constant_to_ke_si(v_per_krpm, "V/krpm") == pytest.approx(0.0325, rel=1e-5)


def test_speed_torque_gradient_conversion() -> None:
    grad_si = convert_speed_torque_gradient_to_rad_s_per_nm(5.51, "rpm/mNm")
    expected = 5.51 * (2.0 * math.pi / 60.0) * 1000.0
    assert grad_si == pytest.approx(expected, rel=1e-5)


def test_dimensional_mismatch_and_unknown_unit_fail_hard() -> None:
    with pytest.raises(UnitValidationError):
        convert_to_target(10.0, "mH", "newton * meter")
    with pytest.raises(UnitValidationError):
        convert_to_target(10.0, "blargh_unit", "ohm")
    with pytest.raises(UnitValidationError):
        convert_speed_constant_to_ke_si(10.0, "Ohm")
    with pytest.raises(UnitValidationError):
        convert_speed_constant_to_ke_si(-5.0, "rpm/V")


def test_european_min_inv_rotational_units_preserve_exact_2pi_factor() -> None:
    """Round-2 P0 regression: min^-1 / 1/min rotational compounds must convert as rpm (2*pi/60), not 1/60."""
    expected_grad = 5.51 * (2.0 * math.pi / 60.0) * 1000.0
    for unit_str in ("min⁻¹/(mN·m)", "min-1/(mNm)", "1/min/mNm", "min^-1 / mN*m"):
        assert convert_speed_torque_gradient_to_rad_s_per_nm(5.51, unit_str) == pytest.approx(
            expected_grad, rel=1e-5
        )

    expected_ke = 60.0 / (2.0 * math.pi * 294.0)
    for unit_str in ("1/min/V", "min-1/V", "min^-1/V"):
        assert convert_speed_constant_to_ke_si(294.0, unit_str) == pytest.approx(expected_ke, rel=1e-5)

    # Back-EMF form mV/min⁻¹ -> V·s/rad
    mv_per_rpm = 3.40136  # mV/rpm = 0.00340136 * 60 / (2*pi) = 0.03248 V*s/rad
    assert convert_speed_constant_to_ke_si(mv_per_rpm, "mV/min⁻¹") == pytest.approx(
        (mv_per_rpm * 1e-3) * 60.0 / (2.0 * math.pi), rel=1e-5
    )

    # Angular speed min^-1 / 1/min
    assert convert_angular_speed_to_rad_s(3000.0, "min^-1") == pytest.approx(
        3000.0 * 2.0 * math.pi / 60.0, rel=1e-6
    )
    assert convert_angular_speed_to_rad_s(3000.0, "1/min") == pytest.approx(
        3000.0 * 2.0 * math.pi / 60.0, rel=1e-6
    )

    # Non-rotational frequency units must be rejected (no silent 2*pi ambiguity!)
    for bad_unit in ("Hz", "1/s", "1/minute"):
        with pytest.raises(UnitValidationError):
            convert_angular_speed_to_rad_s(50.0, bad_unit)
    for bad_ke in ("Hz/V", "1/s/V"):
        with pytest.raises(UnitValidationError):
            convert_speed_constant_to_ke_si(50.0, bad_ke)
    for bad_grad in ("Hz/mNm", "1/s/mNm"):
        with pytest.raises(UnitValidationError):
            convert_speed_torque_gradient_to_rad_s_per_nm(5.5, bad_grad)


def test_dimensionless_and_percentage_pint_validation() -> None:
    """Round-2 P0 regression: dimensionless ratios & percentages must go through Pint and reject physical units."""
    assert convert_dimensionless_fraction(85.0, "%") == pytest.approx(0.85, rel=1e-9)
    assert convert_dimensionless_fraction(0.85, "-") == pytest.approx(0.85, rel=1e-9)
    assert convert_dimensionless_fraction(0.85, "") == pytest.approx(0.85, rel=1e-9)
    assert convert_dimensionless_fraction(0.85, "1") == pytest.approx(0.85, rel=1e-9)
    assert convert_percentage(25.0, "%") == pytest.approx(25.0, rel=1e-9)
    assert convert_percentage(0.25, "-") == pytest.approx(25.0, rel=1e-9)
    assert convert_percentage(0.25, "") == pytest.approx(25.0, rel=1e-9)

    for bad_unit in ("Ohm", "V", "Hz", "nm"):
        with pytest.raises(UnitValidationError):
            convert_dimensionless_fraction(0.85, bad_unit)
        with pytest.raises(UnitValidationError):
            convert_percentage(25.0, bad_unit)
    with pytest.raises(UnitValidationError):
        convert_dimensionless_fraction(float("nan"), "%")
    with pytest.raises(UnitValidationError):
        convert_percentage(float("inf"), "%")


def test_forbidden_comment_and_control_characters_blocked_before_pint() -> None:
    """Round-3 P0 regression: Pint's Python tokenizer ignores '#...' comments; units.py MUST reject them."""
    for malicious in (
        "V #panic()",
        "Ohm # comment",
        "rpm #eval",
        "V\n#panic()",
        "V;drop",
        "V [x]",
        "V `cmd`",
    ):
        with pytest.raises(UnitValidationError):
            convert_to_target(24.0, malicious, "volt")
    with pytest.raises(UnitValidationError):
        convert_angular_speed_to_rad_s(1000.0, "rpm #panic()")

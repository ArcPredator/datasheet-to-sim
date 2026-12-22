"""Generates and compiles auditable 2-page Typst PDF engineering verification & simulation reports."""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

from datasheet_to_sim.core.types import AuditReport, AuditStatus, SimulationResult

# Canonical engineering parameter symbols -> crisp Typst math markup
_SYMBOL_TYPST: dict[str, str] = {
    "U_N": "$U_N$",
    "U_in": "$U_\"in\"$",
    "R": "$R$",
    "L": "$L$",
    "C": "$C$",
    "k_t": "$k_t$",
    "k_e": "$k_e$",
    "J": "$J$",
    "b": "$b$",
    "omega_0": "$omega_0$",
    "omega_N": "$omega_N$",
    "n_0": "$n_0$",
    "n_N": "$n_N$",
    "I_0": "$I_0$",
    "I_N": "$I_N$",
    "M_N": "$M_N$",
    "M_stall": "$M_\"stall\"$",
    "I_stall": "$I_\"stall\"$",
    "tau_m": "$tau_m$",
    "tau_e": "$tau_e$",
    "dn/dM": r"$Delta n \/ Delta M$",
    "eta_max": "$eta_max$",
    "R_th1": "$R_\"th1\"$",
    "R_th2": "$R_\"th2\"$",
    "T_max": "$T_max$",
    "f_0": "$f_0$",
    "Z_0": "$Z_0$",
    "zeta": "$zeta$",
    "Q": "$Q$",
    "df": "$Delta f$",
    "M_p": "$M_p$",
}

# Canonical physical check formulas -> clean Typst math equations
_FORMULA_TYPST: dict[str, str] = {
    "U_N, R, L, k_t, k_e, J > 0": "$U_N, R, L, k_t, k_e, J > 0$",
    "k_t [N*m/A] = k_e [V*s/rad] = 60 / (2*pi*k_n)": r'$k_t ["N·m/A"] = k_e ["V·s/rad"] = 60 \/ (2 pi k_n)$',
    "I_stall = U_N / R": r'$I_"stall" = U_N \/ R$',
    "M_stall = k_t * (U_N / R)": r'$M_"stall" = k_t dot (U_N \/ R)$',
    "tau_m = (R * J) / (k_t * k_e)": r"$tau_m = (R dot J) \/ (k_t dot k_e)$",
    "n_0 = ((U_N - R * I_0) / k_e) * 60/(2*pi)": r"$n_0 = ((U_N - R dot I_0) \/ k_e) dot 60\/(2 pi)$",
    "dn/dM = (R / (k_t * k_e)) * 60/(2*pi)": r"$Delta n \/ Delta M = (R \/ (k_t dot k_e)) dot 60\/(2 pi)$",
    "I_N = I_0 + M_N / k_t": r"$I_N = I_0 + M_N \/ k_t$",
    "eta_max = (1 - sqrt(I_0 / I_stall))^2": r'$eta_max = (1 - sqrt(I_0 \/ I_"stall"))^2$',
    "T_w = 25 + R_th*I_N^2*R_25 / (1 - alpha_Cu*R_th*I_N^2*R_25) <= T_max": (
        r'$T_w = 25 + (R_"th" I_N^2 R_(25)) \/ (1 - alpha_"Cu" R_"th" I_N^2 R_(25)) <= T_max$'
    ),
    "R, L, C, U_in > 0": r'$R, L, C, U_"in" > 0$',
    "f_0 = 1 / (2*pi*sqrt(L*C))": r"$f_0 = 1 \/ (2 pi sqrt(L C))$",
    "Z_0 = sqrt(L / C)": r"$Z_0 = sqrt(L \/ C)$",
    "zeta = (R / 2) * sqrt(C / L)": r"$zeta = (R \/ 2) sqrt(C \/ L)$",
    "Q = (1 / R) * sqrt(L / C)": r"$Q = (1 \/ R) sqrt(L \/ C)$",
    "df_res = R / (2*pi*L) = f_0 / Q": r'$Delta f_"res" = R \/ (2 pi L) = f_0 \/ Q$',
    "M_p = 100 * exp(-pi*zeta / sqrt(1 - zeta^2))": r"$M_p = 100 dot exp(-pi zeta \/ sqrt(1 - zeta^2))$",
}


def _typst_escape(text: str) -> str:
    """Escape special Typst markup characters (including `/` comments and newlines)."""
    out = re.sub(r"[\r\n]+", " ", text).replace("\\", "\\\\")
    for ch in ("#", "$", "@", "<", ">", "*", "_", "`", "[", "]", "/"):
        out = out.replace(ch, f"\\{ch}")
    return out


def _typst_raw(text: str) -> str:
    """Safely render literal monospace text via Typst `raw(...)` without visible backslashes."""
    escaped = text.replace("\\", "\\\\").replace('"', '\\"')
    return f'#raw("{escaped}")'


def _symbol_typst(symbol: str) -> str:
    """Format an engineering symbol in crisp Typst math notation."""
    if symbol in _SYMBOL_TYPST:
        return _SYMBOL_TYPST[symbol]
    return _typst_raw(symbol)


def _formula_typst(formula: str) -> str:
    """Format a physical audit equation in crisp Typst math notation."""
    if formula in _FORMULA_TYPST:
        return _FORMULA_TYPST[formula]
    return _typst_raw(formula)


def _check_name_typst(name: str) -> str:
    """Render audit check names cleanly, upgrading embedded math snippets (k_t = k_e, Q, R(T))."""
    s = _typst_escape(name)
    s = s.replace(r"(k\_t = k\_e)", "($k_t = k_e$)")
    s = s.replace(r"(Q = 1\/(2\*zeta))", r"($Q = 1 \/ (2 zeta)$)")
    s = s.replace("(hot R(T))", "(hot $R(T)$)")
    return s


def _note_typst(text: str) -> str:
    """Format simulation/audit note prose with crisp Typst math symbols and non-breaking units."""
    s = _typst_escape(text)
    replacements = [
        (r"I\_sim", '$I_"sim"$'),
        (r"I\_N", "$I_N$"),
        (r"T\_max", "$T_max$"),
        (r"R\_th2", '$R_"th2"$'),
        (r"R\_th1", '$R_"th1"$'),
        (r"R\_th", '$R_"th"$'),
        ("hot-R(T)", "hot-$R(T)$"),
        (" = ", "\u00a0=\u00a0"),
        (" °C", "\u00a0°C"),
    ]
    for old, new in replacements:
        s = s.replace(old, new)
    return s


def _unit_typst(unit: str) -> str:
    """Format physical units cleanly with Unicode Greek/middle dots and true Typst superscripts."""
    u = unit.strip()
    if not u or u in ("-", "1"):
        return "—"
    exact = {
        "degC": "°C",
        "degF": "°F",
        "Volt": "V",
        "Ohm": "Ω",
        "mOhm": "mΩ",
        "kOhm": "kΩ",
        "MOhm": "MΩ",
        "uF": "µF",
        "uH": "µH",
        "uA": "µA",
        "us": "µs",
        "gcm2": "g·cm#super[2]",
        "g*cm^2": "g·cm#super[2]",
        "g·cm²": "g·cm#super[2]",
        "kg*m^2": "kg·m#super[2]",
        "kg·m²": "kg·m#super[2]",
        "N*m": "N·m",
        "N*m/A": "N·m/A",
        "mNm": "mN·m",
        "mNm/A": "mN·m/A",
        "V*s/rad": "V·s/rad",
        "rpm/mNm": "rpm/mN·m",
        "(rad/s)/(N*m)": "(rad/s)/(N·m)",
        "min-1": "min#super[−1]",
        "min^-1": "min#super[−1]",
        "min⁻¹": "min#super[−1]",
        "min-1/V": "min#super[−1]/V",
        "min⁻¹/V": "min#super[−1]/V",
        "min-1/mNm": "min#super[−1]/mN·m",
        "min⁻¹/mNm": "min#super[−1]/mN·m",
    }
    if u in exact:
        return exact[u]
    # Substitute typographic symbols & sentinel-protect superscripts, escape ALL Typst specials, then expand superscripts
    out = u.replace("Ohm", "Ω").replace("degC", "°C").replace("mNm", "mN·m").replace("*", "·")
    out = out.replace("²", "\x00SUP2\x00").replace("^2", "\x00SUP2\x00")
    out = out.replace("³", "\x00SUP3\x00").replace("^3", "\x00SUP3\x00")
    out = out.replace("⁻¹", "\x00SUPM1\x00").replace("^-1", "\x00SUPM1\x00")
    out = _typst_escape(out)
    out = out.replace("\x00SUP2\x00", "#super[2]").replace("\x00SUP3\x00", "#super[3]").replace("\x00SUPM1\x00", "#super[−1]")
    return out


def _fmt_num(val: float | None, digits: int = 3) -> str:
    if val is None:
        return "—"
    if val == 0:
        return "0"
    abs_v = abs(val)
    if abs_v < 1e-3 or abs_v >= 1e5:
        mant, exp_str = f"{val:.3e}".split("e")
        exp_i = int(exp_str)
        exp_disp = f"−{abs(exp_i)}" if exp_i < 0 else str(exp_i)
        return f"{mant} × 10#super[{exp_disp}]"
    return f"{val:.{digits}g}"


def _join_val_unit(val_str: str, unit_disp: str) -> str:
    if not unit_disp or unit_disp == "—":
        return val_str
    if unit_disp == "%":
        return f"{val_str}%"
    return f"{val_str} {unit_disp}"


def _status_badge_typst(status: AuditStatus) -> str:
    palette = {
        AuditStatus.PASS: ('rgb("#dcfce7")', 'rgb("#166534")', "PASS"),
        AuditStatus.WARN: ('rgb("#fef3c7")', 'rgb("#92400e")', "WARN"),
        AuditStatus.FAIL: ('rgb("#fee2e2")', 'rgb("#991b1b")', "FAIL"),
        AuditStatus.SKIPPED: ('rgb("#e2e8f0")', 'rgb("#475569")', "SKIP"),
    }
    bg, fg, label = palette[status]
    return (
        f'#box(fill: {bg}, inset: (x: 5pt, y: 2pt), radius: 2pt)'
        f'[#text(fill: {fg}, weight: "bold", size: 7.5pt)[{label}]]'
    )


def _humanize_kpi_key_typst(key: str) -> tuple[str, str]:
    """Return `(typst_label_markup, typst_unit_markup)` for clean Page-2 KPI typography."""
    labels: dict[str, tuple[str, str]] = {
        "electrical_time_constant_ms": ("Electrical time constant $tau_e$", "ms"),
        "mechanical_time_constant_ms": ("Mechanical time constant $tau_m$", "ms"),
        "timescale_ratio_tau_m_over_tau_e": (r"Time-scale ratio $tau_m \/ tau_e$", ""),
        "inrush_peak_current_A": ("Peak inrush current $i_\"peak\"$", "A"),
        "rise_time_63pct_ms": ("63.2% speed rise time $t_(63)$", "ms"),
        "settling_time_95pct_ms": ("95% speed settling time $t_(95)$", "ms"),
        "noload_steady_speed_rpm": ("No-load steady speed $n_0$", "rpm"),
        "noload_steady_current_mA": ("No-load steady current $I_0$", "mA"),
        "load_step_torque_mNm": ("Applied load step $M_L$", "mN·m"),
        "loaded_steady_speed_rpm": ('Loaded steady speed $n_"sim"$', "rpm"),
        "loaded_steady_current_A": ('Loaded steady current $I_"sim"$', "A"),
        "loaded_mech_power_W": ("Mechanical output power $P_\"mech\"$", "W"),
        "loaded_elec_power_W": ("Electrical input power $P_\"el\"$", "W"),
        "loaded_efficiency_pct": ('Efficiency at $M_L$ $eta_"sim"$', "%"),
        "simulated_peak_efficiency_pct": ("Simulated peak efficiency $eta_max$", "%"),
        "simulated_peak_mech_power_W": ("Peak mechanical power $P_max$", "W"),
        "inferred_viscous_friction_Nms_rad": ("Inferred viscous friction $b$", "N·m·s/rad"),
        "est_steady_winding_temp_hot_R_C": ('Free-air temp @ $I_"sim"$ ($R(T)$)', "°C"),
        "thermal_margin_vs_Tmax_K": ('Free-air margin vs. $T_max$ (@ $I_"sim"$)', "K"),
        "damping_regime": ("Damping regime", ""),
        "natural_frequency_Hz": ("Natural resonant freq. $f_0$", "Hz"),
        "characteristic_impedance_Ohm": ("Characteristic impedance $Z_0$", "Ω"),
        "damping_ratio_zeta": ("Damping ratio $zeta$", ""),
        "quality_factor_Q": ("Quality factor $Q$", ""),
        "series_resonant_bandpass_bw_Hz": ("Series-resonant bandpass BW $Delta f$", "Hz"),
        "bode_peak_gain_dB": ("Bode resonance peak", "dB"),
        "bode_peak_freq_Hz": ("Bode peak frequency $f_\"peak\"$", "Hz"),
        "lowpass_cutoff_minus3dB_Hz": ('Bode grid −3 dB cutoff $f_(c,"grid")$', "Hz"),
        "lowpass_cutoff_analytical_Hz": ("Analytical LP −3 dB cutoff $f_c$", "Hz"),
        "step_peak_voltage_V": ("Step peak voltage $v_(C,\"peak\")$", "V"),
        "step_overshoot_pct": ("Simulated step overshoot $M_p$", "%"),
        "settling_time_2pct_ms": ("±2% settling time $t_s$", "ms"),
        "peak_inductor_current_A": ("Peak inductor current $i_(L,\"peak\")$", "A"),
        "dc_steady_voltage_V": ("Steady-state voltage $v_(C,\"ss\")$", "V"),
    }
    if key in labels:
        return labels[key]
    return (_typst_escape(key.replace("_", " ")), "")


def render_typst_source(
    audit: AuditReport,
    sim: SimulationResult | None,
    output_dir: Path,
) -> str:
    """Build complete Typst markup for a 2-page Engineering Verification & Simulation Report."""
    status_colors = {
        AuditStatus.PASS: ('rgb("#15803d")', "VERIFIED — PASS"),
        AuditStatus.WARN: ('rgb("#b45309")', "REVIEW — WARNING"),
        AuditStatus.FAIL: ('rgb("#b91c1c")', "REJECTED — PHYSICS FAIL"),
        AuditStatus.SKIPPED: ('rgb("#475569")', "SKIPPED"),
    }
    badge_bg, badge_label = status_colors[audit.overall_status]

    # Build Parameter Provenance rows with true Typst math symbols & SI typography
    param_rows: list[str] = []
    for p in audit.parameters:
        raw_u = _unit_typst(p.raw_unit)
        raw_str = _join_val_unit(_fmt_num(p.raw_value, 4), raw_u)
        si_u = _unit_typst(p.si_unit)
        si_str = _join_val_unit(_fmt_num(p.si_value, 4), si_u)
        pg_str = f"p. {p.source_page}" if p.source_page else "—"
        param_rows.append(
            f"  [{_typst_escape(p.label)}], "
            f"[{_symbol_typst(p.symbol)}], "
            f"[{raw_str}], "
            f"[{si_str}], "
            f"[{pg_str}],"
        )
    param_rows_typ = "\n".join(param_rows)

    # Build Physics Audit Check rows with rendered Typst math equations
    check_rows: list[str] = []
    for chk in audit.checks:
        unit_disp = _unit_typst(chk.unit)
        ds_str = _join_val_unit(_fmt_num(chk.datasheet_value, 4), unit_disp) if chk.datasheet_value is not None else "—"
        if chk.computed_value is not None:
            calc_str = _join_val_unit(_fmt_num(chk.computed_value, 4), unit_disp)
        elif chk.check_id == "CHK-10":
            calc_str = "Runaway"
        else:
            calc_str = "—"
        err_str = f"{chk.relative_error_pct:.2f}%" if chk.relative_error_pct is not None else "—"
        check_rows.append(
            f"  [*{_typst_raw(chk.check_id)}*], "
            f'[{_check_name_typst(chk.name)} \\ #text(size: 7.2pt, fill: rgb("#475569"))[{_formula_typst(chk.formula)}]], '
            f"[{ds_str}], "
            f"[{calc_str}], "
            f"[{err_str}], "
            f"[{_status_badge_typst(chk.status)}],"
        )
    check_rows_typ = "\n".join(check_rows)

    warnings_block = ""
    if audit.warnings:
        items = "\n".join(f"  - {_typst_escape(w)}" for w in audit.warnings)
        warnings_block = f"""
#v(4pt)
#rect(width: 100%, fill: rgb("#fffbeb"), stroke: 0.6pt + rgb("#f59e0b"), inset: 7pt, radius: 3pt)[
  #text(weight: "bold", size: 8pt, fill: rgb("#92400e"))[Audit Notes & Modeling Assumptions]
{items}
]
"""

    # Page 2: Simulation Results & Plots
    page2_typ = ""
    if sim is not None:
        kpi_items: list[tuple[str, str]] = []
        for k, v in sim.kpis.items():
            label_typ, unit_typ = _humanize_kpi_key_typst(k)
            if isinstance(v, (int, float)):
                val_disp = _join_val_unit(_fmt_num(float(v), 4), unit_typ)
            else:
                # Never append a physical unit (e.g. `°C` or `Hz`) to string labels like "THERMAL_RUNAWAY" or "none (monotone)"!
                val_disp = _typst_escape(str(v))
            kpi_items.append((label_typ, val_disp))

        half = (len(kpi_items) + 1) // 2
        kpi_rows: list[str] = []
        for idx in range(half):
            left_l, left_v = kpi_items[idx]
            if idx + half < len(kpi_items):
                right_l, right_v = kpi_items[idx + half]
            else:
                right_l, right_v = "", ""
            right_val_cell = f"[*{right_v}*]" if right_v else "[]"
            kpi_rows.append(
                f"  [{left_l}], [*{left_v}*], "
                f"[{right_l}], {right_val_cell},"
            )
        kpi_rows_typ = "\n".join(kpi_rows)

        sim_notes_typ = ""
        if sim.notes:
            note_items = "\n".join(f"  - {_note_typst(n)}" for n in sim.notes)
            sim_notes_typ = f"""
#v(3pt)
#rect(width: 100%, fill: rgb("#fffbeb"), stroke: 0.55pt + rgb("#f59e0b"), inset: 5.5pt, radius: 3pt)[
  #text(weight: "bold", size: 7.6pt, fill: rgb("#92400e"))[Simulation & Thermal Operating Notes]
{note_items}
]
"""

        plot_blocks: list[str] = []
        for art in sim.artifacts:
            if art.kind == "plot" and art.path.is_file():
                rel = art.path.relative_to(output_dir).as_posix()
                cap_typ = _typst_escape(art.title).replace(r"(v\_C & i\_L)", "($v_C$ & $i_L$)")
                plot_blocks.append(
                    f'#figure(image("{rel}", width: 79%), gap: 3.5pt, caption: [#text(size: 7.4pt, fill: rgb("#334155"))[{cap_typ}]])'
                )
        plots_typ = "\n#v(3pt)\n".join(plot_blocks)

        if sim.component_type == "rlc_circuit":
            solver_sub = "Solver: SciPy Radau | Transient ODE & Frequency-Domain Bode"
            kpi_heading = "Key Performance Indicators (Step Response & Frequency-Domain Bode Analysis)"
        else:
            solver_sub = "Solver: SciPy Radau (stiff-safe) | State-Space ODE"
            kpi_heading = "Key Performance Indicators (Dynamic Startup, Load Step & Steady-State)"

        page2_typ = f"""
#pagebreak()

#rect(width: 100%, fill: navy, inset: (x: 11pt, y: 6.5pt), radius: 3pt)[
  #grid(
    columns: (1fr, auto),
    align: (left + horizon, right + horizon),
    [#text(fill: white, size: 10.2pt, weight: "bold")[2. Executable Simulation Results — {_typst_escape(sim.component_name)}]],
    [#text(fill: rgb("#cbd5e1"), size: 7.8pt)[{solver_sub}]]
  )
]

#v(5pt)
#text(weight: "bold", size: 8.8pt, fill: navy)[{kpi_heading}]
#v(2pt)
#table(
  columns: (30%, 20%, 29%, 21%),
  stroke: (x: none, y: 0.35pt + border),
  fill: (_, y) => if calc.odd(y) {{ tint }} else {{ white }},
  inset: (x: 5pt, y: 2.3pt),
  align: (left, right, left, right),
{kpi_rows_typ}
)
{sim_notes_typ}
#v(4pt)
{plots_typ}
"""

    sha_short = f"{audit.source_sha256[:16]}...{audit.source_sha256[-16:]}"
    return f"""#set page(
  paper: "a4",
  margin: (x: 13mm, y: 11.5mm),
  footer: context [
    #line(length: 100%, stroke: 0.4pt + rgb("#cbd5e1"))
    #v(2pt)
    #grid(
      columns: (1fr, auto),
      [#text(size: 7pt, fill: rgb("#64748b"))[Generated by datasheet-to-sim (d2s) | Source SHA-256: {_typst_raw(sha_short)}]],
      [#text(size: 7pt, fill: rgb("#64748b"))[Page #counter(page).display("1 / 1", both: true)]]
    )
  ]
)
#set text(font: ("Segoe UI", "DejaVu Sans", "Liberation Sans"), size: 8pt, fill: rgb("#0f172a"))

#let navy = rgb("#0f2b46")
#let accent = rgb("#1b6ca8")
#let tint = rgb("#f8fafc")
#let border = rgb("#cbd5e1")

// Header Banner
#rect(width: 100%, fill: navy, inset: (x: 12pt, y: 9pt), radius: 3pt)[
  #grid(
    columns: (1fr, auto),
    align: (left + horizon, right + horizon),
    [
      #text(fill: white, size: 13pt, weight: "bold")[Datasheet-to-Simulation Verification Report] \\
      #text(fill: rgb("#cbd5e1"), size: 8.5pt)[Component: {_typst_escape(audit.component_name)} ({_typst_escape(audit.component_type)})]
    ],
    [
      #box(fill: {badge_bg}, inset: (x: 8pt, y: 4pt), radius: 3pt)[
        #text(fill: white, size: 8.5pt, weight: "bold")[{badge_label}]
      ]
    ]
  )
]

#v(5pt)

// Audit Provenance Metadata Box
#rect(width: 100%, fill: tint, stroke: 0.5pt + border, inset: (x: 9pt, y: 6pt), radius: 3pt)[
  #grid(
    columns: (1fr, 1fr),
    row-gutter: 3pt,
    [*Source Datasheet:* {_typst_raw(audit.source_file)}],
    [*Timestamp (UTC):* {_typst_raw(audit.created_at_utc)}],
    [*PDF Parser:* {_typst_raw(audit.parser_name)}],
    [*Extractor:* {_typst_raw(audit.extractor_name)}],
    grid.cell(colspan: 2)[*SHA-256 Audit Digest:* {_typst_raw(audit.source_sha256)}],
  )
]

#v(6pt)
#text(weight: "bold", size: 9.2pt, fill: navy)[1.1 Deterministic Physics Consistency Audit ({audit.passed_count} PASS / {audit.warn_count} WARN / {audit.fail_count} FAIL)]
#v(2pt)
#table(
  columns: (9%, 41%, 15%, 15%, 10%, 10%),
  stroke: (x: none, y: 0.35pt + border),
  fill: (_, y) => if y == 0 {{ accent }} else if calc.odd(y) {{ white }} else {{ tint }},
  inset: (x: 5pt, y: 3.1pt),
  align: (left, left, right, right, right, center),
  [#text(fill: white, weight: "bold")[ID]],
  [#text(fill: white, weight: "bold")[Check & Physical Law]],
  [#text(fill: white, weight: "bold")[Datasheet]],
  [#text(fill: white, weight: "bold")[Computed]],
  [#text(fill: white, weight: "bold")[Delta]],
  [#text(fill: white, weight: "bold")[Status]],
{check_rows_typ}
)
{warnings_block}

#v(6pt)
#text(weight: "bold", size: 9.2pt, fill: navy)[1.2 Extracted & SI-Normalized Parameter Provenance (Pint-Validated)]
#v(2pt)
#table(
  columns: (34%, 13%, 22%, 23%, 8%),
  stroke: (x: none, y: 0.35pt + border),
  fill: (_, y) => if y == 0 {{ navy }} else if calc.odd(y) {{ white }} else {{ tint }},
  inset: (x: 5pt, y: 2.8pt),
  align: (left, center, right, right, center),
  [#text(fill: white, weight: "bold")[Parameter]],
  [#text(fill: white, weight: "bold")[Symbol]],
  [#text(fill: white, weight: "bold")[Datasheet Value]],
  [#text(fill: white, weight: "bold")[Normalized SI]],
  [#text(fill: white, weight: "bold")[Ref.]],
{param_rows_typ}
)
{page2_typ}
"""


def compile_typst_report(
    audit: AuditReport,
    sim: SimulationResult | None,
    output_dir: Path,
    typst_bin: str | None = None,
) -> tuple[Path, Path]:
    """Write `report.typ` and compile it to `report.pdf` via the local Typst CLI."""
    output_dir.mkdir(parents=True, exist_ok=True)
    typ_path = output_dir / "report.typ"
    pdf_path = output_dir / "report.pdf"

    typ_source = render_typst_source(audit=audit, sim=sim, output_dir=output_dir)
    typ_path.write_text(typ_source, encoding="utf-8")

    exe = typst_bin or shutil.which("typst")
    if not exe:
        raise RuntimeError(
            "Typst CLI (`typst`) not found on PATH. Install Typst or run with --no-report."
        )

    proc = subprocess.run(
        [exe, "compile", str(typ_path), str(pdf_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Typst compilation failed (exit {proc.returncode}):\n{proc.stderr or proc.stdout}"
        )
    return typ_path, pdf_path

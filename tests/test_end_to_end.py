"""End-to-end pipeline and CLI tests including Typst PDF report compilation and --strict safety gates."""

from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

from datasheet_to_sim.cli import app
from datasheet_to_sim.core.types import AuditStatus
from datasheet_to_sim.pipeline import run_pipeline

SAMPLES_DIR = Path(__file__).resolve().parent.parent / "samples"
runner = CliRunner()


def test_full_pipeline_pass_generates_typst_pdf_and_matlab(tmp_path: Path) -> None:
    out_dir = tmp_path / "dc3590"
    res = run_pipeline(
        pdf_path=SAMPLES_DIR / "dc3590_24v_datasheet.pdf",
        output_dir=out_dir,
        extractor_provider="deterministic",
        export_matlab=True,
        generate_report=True,
    )
    assert res.audit.overall_status == AuditStatus.PASS
    assert res.simulation is not None
    assert res.report_pdf is not None and res.report_pdf.is_file()
    assert res.report_pdf.stat().st_size > 10_000
    assert (out_dir / "extracted_spec.json").is_file()
    assert (out_dir / "audit_report.json").is_file()
    assert (out_dir / "simulation_kpis.json").is_file()
    assert (out_dir / "simulate_dc_motor.m").is_file()


def test_full_pipeline_fail_skips_simulation_and_strict_cli_exits_2(tmp_path: Path) -> None:
    out_dir = tmp_path / "faulty"
    cli_res = runner.invoke(
        app,
        [
            "run",
            str(SAMPLES_DIR / "faulty_dc_motor_datasheet.pdf"),
            "--extractor",
            "deterministic",
            "--out",
            str(out_dir),
            "--strict",
        ],
    )
    assert cli_res.exit_code == 2
    assert (out_dir / "audit_report.json").is_file()
    assert (out_dir / "report.pdf").is_file()
    # Simulation must NOT execute when physics audit returns FAIL
    assert not (out_dir / "simulation_kpis.json").exists()


def test_typst_escape_neutralizes_comment_delimiters_and_uses_model_specific_heading(tmp_path: Path) -> None:
    """Round-2 P1 regression: '/' in component names cannot break Typst, and RLC report uses Bode heading."""
    from datasheet_to_sim.ingestion.base import load_parser
    from datasheet_to_sim.models.rlc_circuit import RlcCircuitPlugin
    from datasheet_to_sim.reporting.typst_report import compile_typst_report

    plugin = RlcCircuitPlugin()
    doc = load_parser("pdfplumber").parse(SAMPLES_DIR / "rlc_emi_filter_datasheet.pdf")
    spec = plugin.extract_deterministic(doc)
    spec.component_name = "EMI-Filter // 24V /* Class-B */"
    spec.part_number = "FIL//100/*A*/"

    audit = plugin.audit(spec, document=doc, extractor_name="deterministic")
    sim = plugin.simulate(spec, output_dir=tmp_path)
    typ_path, pdf_path = compile_typst_report(audit=audit, sim=sim, output_dir=tmp_path)

    assert pdf_path.is_file()
    assert pdf_path.stat().st_size > 10_000
    typ_src = typ_path.read_text(encoding="utf-8")
    assert r"\/" in typ_src
    assert "Bode Analysis" in typ_src
    assert "Load Step" not in typ_src


def test_round3_security_matlab_typst_unit_escape_high_q_rlc_and_llm_malformed_msg(tmp_path: Path, monkeypatch) -> None:
    """Round-3 P0/P1/P2 regressions:
    1. MATLAB script generation escapes single quotes and strips newlines (CWE-94) for DC motor & RLC.
    2. _unit_typst() escapes '#' / '[' / ']' / '`' / '/' in fallback units and compiles cleanly in Typst.
    3. High-Q (Q=50) and heavily overdamped (zeta=1000) RLC circuits remain accurate without aliasing/cancellation.
    4. OpenAICompatibleExtractor._call_api handles `message: null` with clean RuntimeError (not AttributeError).
    """
    import math
    from types import SimpleNamespace

    import httpx
    import pytest

    from datasheet_to_sim.core.types import (
        AuditReport,
        AuditStatus,
        MeasuredValue,
        NormalizedParameter,
    )
    from datasheet_to_sim.extraction.llm import OpenAICompatibleExtractor
    from datasheet_to_sim.ingestion.base import load_parser
    from datasheet_to_sim.models.dc_motor import DcMotorPlugin
    from datasheet_to_sim.models.rlc_circuit import RlcCircuitPlugin, RlcCircuitSpec
    from datasheet_to_sim.reporting.typst_report import _unit_typst, compile_typst_report

    # 1. MATLAB injection defense on DC motor & RLC exports
    payload = "Motor'); system('calc'); %\n evil_call()"
    dc_plugin = DcMotorPlugin()
    dc_doc = load_parser("pdfplumber").parse(SAMPLES_DIR / "dc3590_24v_datasheet.pdf")
    dc_spec = dc_plugin.extract_deterministic(dc_doc)
    dc_spec.component_name = payload
    dc_plugin.simulate(dc_spec, output_dir=tmp_path / "dc_mat", export_matlab=True)
    dc_m = (tmp_path / "dc_mat" / "simulate_dc_motor.m").read_text(encoding="utf-8")
    assert "Motor''); system(''calc''); % evil_call()" in dc_m
    assert not any(ln.lstrip().startswith("evil_call") for ln in dc_m.splitlines())

    rlc_plugin = RlcCircuitPlugin()
    rlc_doc = load_parser("pdfplumber").parse(SAMPLES_DIR / "rlc_emi_filter_datasheet.pdf")
    rlc_spec = rlc_plugin.extract_deterministic(rlc_doc)
    rlc_spec.component_name = payload
    rlc_plugin.simulate(rlc_spec, output_dir=tmp_path / "rlc_mat", export_matlab=True)
    rlc_m = (tmp_path / "rlc_mat" / "simulate_rlc_circuit.m").read_text(encoding="utf-8")
    assert "Motor''); system(''calc''); % evil_call()" in rlc_m
    assert not any(ln.lstrip().startswith("evil_call") for ln in rlc_m.splitlines())

    # 2. _unit_typst full escaping & live Typst compilation with adversarial raw_unit
    escaped_u = _unit_typst("V #panic() [x] /*c*/\n= Heading")
    assert r"\#panic()" in escaped_u
    assert r"\[x\]" in escaped_u
    assert "\n" not in escaped_u
    adv_audit = AuditReport(
        component_type="dc_motor",
        component_name="Unit\nEscape #test",
        source_file="adv.pdf",
        source_sha256="0" * 64,
        extractor_name="test",
        parser_name="test",
        overall_status=AuditStatus.PASS,
        checks=[],
        parameters=[
            NormalizedParameter(
                key="nominal_voltage",
                symbol="U_N",
                label="Nominal voltage",
                raw_value=24.0,
                raw_unit="V #panic() [x]",
                si_value=24.0,
                si_unit="V",
            )
        ],
    )
    _, adv_pdf = compile_typst_report(audit=adv_audit, sim=None, output_dir=tmp_path / "typ_adv")
    assert adv_pdf.is_file() and adv_pdf.stat().st_size > 5_000

    # 3a. High-Q underdamped RLC (Q = 50 -> zeta = 0.01): analytical overshoot = 100*exp(-pi*zeta/sqrt(1-zeta^2))
    high_q = RlcCircuitSpec(
        component_name="High-Q Tank",
        resistance=MeasuredValue(value=0.02, unit="Ohm"),
        inductance=MeasuredValue(value=1.0, unit="mH"),
        capacitance=MeasuredValue(value=1.0, unit="mF"),
        step_voltage=MeasuredValue(value=10.0, unit="V"),
    )
    sim_hq = rlc_plugin.simulate(high_q, output_dir=tmp_path / "high_q")
    zeta_hq = 0.01
    expected_os = 100.0 * math.exp(-math.pi * zeta_hq / math.sqrt(1.0 - zeta_hq**2))
    assert abs(float(sim_hq.kpis["step_overshoot_pct"]) - expected_os) < 0.5

    # 3b. Heavily overdamped RLC (zeta = 1000): rationalized cutoff avoids catastrophic cancellation!
    over_rlc = RlcCircuitSpec(
        component_name="Heavily Overdamped RLC",
        resistance=MeasuredValue(value=2000.0, unit="Ohm"),
        inductance=MeasuredValue(value=1.0, unit="mH"),
        capacitance=MeasuredValue(value=1.0, unit="mF"),
        step_voltage=MeasuredValue(value=10.0, unit="V"),
    )
    sim_od = rlc_plugin.simulate(over_rlc, output_dir=tmp_path / "over_rlc")
    # For zeta >> 1, exact -3 dB cutoff is ~ 1 / (2*pi*R*C) = 1 / (2*pi*2.0) ≈ 0.07958 Hz
    expected_fc = 1.0 / (2.0 * math.pi * 2000.0 * 1e-3)
    assert float(sim_od.kpis["lowpass_cutoff_analytical_Hz"]) == pytest.approx(expected_fc, rel=0.01)
    assert float(sim_od.kpis["lowpass_cutoff_minus3dB_Hz"]) == pytest.approx(expected_fc, rel=0.03)

    # 4. OpenAI-compatible extractor handles `message: None` cleanly
    class _DummyClient:
        def __init__(self, *a, **kw) -> None:
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def post(self, *a, **kw):
            return SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"choices": [{"message": None}]})

    monkeypatch.setattr(httpx, "Client", _DummyClient)
    ext = OpenAICompatibleExtractor(provider_label="test", api_key="k", base_url="http://localhost", model="m")
    with pytest.raises(RuntimeError, match="malformed message"):
        ext._call_api([{"role": "user", "content": "hi"}])


def test_round4_stale_artifact_cleanup_variant_fail_closed_and_gemini_malformed(tmp_path: Path, monkeypatch) -> None:
    """Round-4 P1/P2 regressions:
    1. FAIL re-run into an existing PASS output_dir removes stale simulation_kpis.json / simulate_*.m / plots.
    2. Explicit --variant fails closed on single-variant DC motor & RLC datasheets when unmatched.
    3. GeminiExtractor._call_api rejects non-dict content or non-list parts with clean RuntimeError.
    """
    from types import SimpleNamespace

    import httpx
    import pytest

    from datasheet_to_sim.extraction.llm import GeminiExtractor
    from datasheet_to_sim.ingestion.base import load_parser
    from datasheet_to_sim.models.dc_motor import DcMotorPlugin
    from datasheet_to_sim.models.rlc_circuit import RlcCircuitPlugin

    # 1. Stale artifact cleanup on PASS -> FAIL re-run in same directory
    shared_dir = tmp_path / "reused_out"
    res_pass = run_pipeline(
        pdf_path=SAMPLES_DIR / "dc3590_24v_datasheet.pdf",
        output_dir=shared_dir,
        extractor_provider="deterministic",
        export_matlab=True,
        generate_report=False,
    )
    assert res_pass.audit.overall_status == AuditStatus.PASS
    assert (shared_dir / "simulation_kpis.json").is_file()
    assert (shared_dir / "simulate_dc_motor.m").is_file()
    assert (shared_dir / "step_and_load_response.png").is_file()
    assert (shared_dir / "torque_speed_characteristic.png").is_file()
    assert (shared_dir / "step_response.csv").is_file()

    res_fail = run_pipeline(
        pdf_path=SAMPLES_DIR / "faulty_dc_motor_datasheet.pdf",
        output_dir=shared_dir,
        extractor_provider="deterministic",
        export_matlab=True,
        generate_report=False,
    )
    assert res_fail.audit.overall_status == AuditStatus.FAIL
    assert not (shared_dir / "simulation_kpis.json").exists()
    assert not (shared_dir / "simulate_dc_motor.m").exists()
    assert not (shared_dir / "step_and_load_response.png").exists()
    assert not (shared_dir / "torque_speed_characteristic.png").exists()
    assert not (shared_dir / "step_response.csv").exists()

    # 2. Explicit --variant fails closed on single-variant DC motor & RLC datasheets
    dc_doc = load_parser("pdfplumber").parse(SAMPLES_DIR / "dc3590_24v_datasheet.pdf")
    dc_plugin = DcMotorPlugin()
    assert dc_plugin.extract_deterministic(dc_doc, variant="24V").nominal_voltage.value == 24.0
    with pytest.raises(ValueError, match="did not match single-variant"):
        dc_plugin.extract_deterministic(dc_doc, variant="48V")

    rlc_doc = load_parser("pdfplumber").parse(SAMPLES_DIR / "rlc_emi_filter_datasheet.pdf")
    rlc_plugin = RlcCircuitPlugin()
    with pytest.raises(ValueError, match="did not match single-variant"):
        rlc_plugin.extract_deterministic(rlc_doc, variant="NONEXISTENT-999")

    # 3. GeminiExtractor malformed content/parts raise RuntimeError (never AttributeError)
    for bad_payload in (
        {"candidates": [{"content": "not-a-dict"}]},
        {"candidates": [{"content": {"parts": "not-a-list"}}]},
    ):
        class _DummyGeminiClient:
            def __init__(self, *a, **kw) -> None:
                pass

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def post(self, *a, _p=bad_payload, **kw):
                return SimpleNamespace(raise_for_status=lambda: None, json=lambda: _p)

        monkeypatch.setattr(httpx, "Client", _DummyGeminiClient)
        g_ext = GeminiExtractor(api_key="k", model="gemini-2.5-flash")
        with pytest.raises(RuntimeError, match="malformed candidate"):
            g_ext._call_api([{"role": "user", "parts": [{"text": "hi"}]}])

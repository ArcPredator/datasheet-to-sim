"""End-to-end orchestration pipeline: PDF -> Extraction -> Audit -> Simulation -> Typst Report."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from datasheet_to_sim.core.registry import build_default_registry
from datasheet_to_sim.core.types import AuditReport, AuditStatus, SimulationResult
from datasheet_to_sim.extraction.base import load_extractor
from datasheet_to_sim.ingestion.base import ParsedDocument, load_parser
from datasheet_to_sim.reporting.typst_report import compile_typst_report


class PipelineOutput(BaseModel):
    """Complete result bundle returned by `run_pipeline`."""

    document: ParsedDocument
    spec: dict[str, Any]
    audit: AuditReport
    simulation: SimulationResult | None = None
    report_typ: Path | None = None
    report_pdf: Path | None = None
    output_dir: Path


_STALE_SIM_ARTIFACTS = (
    "simulation_kpis.json",
    "simulate_dc_motor.m",
    "simulate_rlc_circuit.m",
    "step_response.csv",
    "rlc_step_response.csv",
    "step_and_load_response.png",
    "torque_speed_characteristic.png",
    "rlc_step_response.png",
    "rlc_bode_diagram.png",
)


def run_pipeline(
    pdf_path: Path,
    output_dir: Path,
    model_type: str = "dc_motor",
    variant: str | None = None,
    parser_backend: str = "auto",
    extractor_provider: str = "auto",
    llm_model: str | None = None,
    llm_base_url: str | None = None,
    run_simulation: bool = True,
    simulate_on_fail: bool = False,
    export_matlab: bool = False,
    generate_report: bool = True,
) -> PipelineOutput:
    """Execute the full auditable datasheet-to-simulation pipeline."""
    output_dir.mkdir(parents=True, exist_ok=True)
    registry = build_default_registry()
    plugin = registry.get(model_type)

    # 1. Ingest & hash PDF
    parser = load_parser(parser_backend)
    document = parser.parse(pdf_path)

    # 2. Extract structured parameters with provenance
    extractor = load_extractor(extractor_provider, model=llm_model, base_url=llm_base_url)
    spec_obj = extractor.extract(document, plugin, variant=variant)
    spec_dict = spec_obj.model_dump(mode="json")
    (output_dir / "extracted_spec.json").write_text(
        json.dumps(spec_dict, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # 3. Normalize units & run deterministic physics consistency audit
    audit = plugin.audit(spec_obj, document=document, extractor_name=extractor.name)
    (output_dir / "audit_report.json").write_text(
        audit.model_dump_json(indent=2), encoding="utf-8"
    )

    # 4. Run executable simulation (skipped on FAIL unless explicitly forced)
    sim_result: SimulationResult | None = None
    if run_simulation and (audit.overall_status != AuditStatus.FAIL or simulate_on_fail):
        if not export_matlab:
            for m_name in ("simulate_dc_motor.m", "simulate_rlc_circuit.m"):
                (output_dir / m_name).unlink(missing_ok=True)
        sim_result = plugin.simulate(spec_obj, output_dir=output_dir, export_matlab=export_matlab)
        (output_dir / "simulation_kpis.json").write_text(
            json.dumps(sim_result.kpis, indent=2), encoding="utf-8"
        )
    else:
        # Remove stale simulation/MATLAB/plot artifacts from earlier PASS runs in the same output_dir!
        for stale_name in _STALE_SIM_ARTIFACTS:
            (output_dir / stale_name).unlink(missing_ok=True)

    # 5. Compile reproducible Typst PDF engineering report
    typ_path: Path | None = None
    pdf_out: Path | None = None
    if generate_report:
        typ_path, pdf_out = compile_typst_report(audit=audit, sim=sim_result, output_dir=output_dir)

    return PipelineOutput(
        document=document,
        spec=spec_dict,
        audit=audit,
        simulation=sim_result,
        report_typ=typ_path,
        report_pdf=pdf_out,
        output_dir=output_dir,
    )

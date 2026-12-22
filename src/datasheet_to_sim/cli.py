"""Command-line interface (`d2s`) built with Typer and Rich."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from datasheet_to_sim import __version__
from datasheet_to_sim.core.registry import build_default_registry
from datasheet_to_sim.core.types import AuditReport, AuditStatus
from datasheet_to_sim.pipeline import run_pipeline

app = typer.Typer(
    name="d2s",
    help="Verifiable PDF datasheet-to-simulation pipeline with physics audits & Typst reports.",
    no_args_is_help=True,
)
console = Console()


def _render_audit_table(audit: AuditReport) -> None:
    color = {
        AuditStatus.PASS: "bold green",
        AuditStatus.WARN: "bold yellow",
        AuditStatus.FAIL: "bold red",
        AuditStatus.SKIPPED: "dim",
    }[audit.overall_status]

    console.print(
        Panel.fit(
            f"[bold]{audit.component_name}[/bold] ({audit.component_type})\n"
            f"Source: [cyan]{audit.source_file}[/cyan] | SHA-256: [dim]{audit.source_sha256[:16]}...[/dim]\n"
            f"Parser: {audit.parser_name} | Extractor: {audit.extractor_name}\n"
            f"Overall Audit: [{color}]{audit.overall_status.value}[/{color}] "
            f"({audit.passed_count} PASS / {audit.warn_count} WARN / {audit.fail_count} FAIL)",
            title="datasheet-to-sim Audit Summary",
        )
    )

    table = Table(title="Deterministic Physics Consistency Checks", show_lines=False)
    table.add_column("ID", style="bold cyan", no_wrap=True)
    table.add_column("Check")
    table.add_column("Datasheet", justify="right")
    table.add_column("Computed", justify="right")
    table.add_column("Delta", justify="right")
    table.add_column("Status", justify="center")

    for chk in audit.checks:
        ds = f"{chk.datasheet_value:.4g} {chk.unit}" if chk.datasheet_value is not None else "-"
        calc = f"{chk.computed_value:.4g} {chk.unit}" if chk.computed_value is not None else "-"
        delta = f"{chk.relative_error_pct:.2f}%" if chk.relative_error_pct is not None else "-"
        st_color = {
            AuditStatus.PASS: "green",
            AuditStatus.WARN: "yellow",
            AuditStatus.FAIL: "bold red",
            AuditStatus.SKIPPED: "dim",
        }[chk.status]
        table.add_row(
            chk.check_id,
            chk.name,
            ds,
            calc,
            delta,
            f"[{st_color}]{chk.status.value}[/{st_color}]",
        )
    console.print(table)


@app.command()
def models() -> None:
    """List all registered physical component models."""
    registry = build_default_registry()
    table = Table(title="Registered Component Models")
    table.add_column("Slug", style="bold cyan")
    table.add_column("Display Name", style="bold")
    table.add_column("Description")
    for plugin in registry.list_plugins():
        table.add_row(plugin.component_type, plugin.display_name, plugin.description)
    console.print(table)


@app.command()
def audit(
    pdf: Annotated[Path, typer.Argument(exists=True, dir_okay=False, help="Path to datasheet PDF.")],
    model: Annotated[str, typer.Option("--model", "-m", help="Component model slug.")] = "dc_motor",
    variant: Annotated[
        str | None,
        typer.Option("--variant", "-v", help="Variant/order no. or voltage for multi-column catalog PDFs (e.g. '024 CR', '273755', '24V')."),
    ] = None,
    parser: Annotated[str, typer.Option("--parser", help="PDF parser: auto | pdfplumber | docling.")] = "auto",
    extractor: Annotated[
        str,
        typer.Option("--extractor", "-e", help="Extractor: auto | deterministic | gemini | openai | ollama."),
    ] = "auto",
    llm_model: Annotated[str | None, typer.Option("--llm-model", help="Override LLM model name.")] = None,
    out: Annotated[Path | None, typer.Option("--out", "-o", help="Output directory.")] = None,
    strict: Annotated[
        bool, typer.Option("--strict", help="Exit with code 2 if physics audit returns FAIL.")
    ] = True,
) -> None:
    """Run ingestion, extraction, Pint unit checks, and physics consistency audit only."""
    target_dir = out or (Path("out") / f"{pdf.stem}_audit")
    result = run_pipeline(
        pdf_path=pdf,
        output_dir=target_dir,
        model_type=model,
        variant=variant,
        parser_backend=parser,
        extractor_provider=extractor,
        llm_model=llm_model,
        run_simulation=False,
        generate_report=False,
    )
    _render_audit_table(result.audit)
    console.print(f"[dim]Artifacts saved to: {result.output_dir.resolve()}[/dim]")
    if strict and result.audit.overall_status == AuditStatus.FAIL:
        raise typer.Exit(code=2)


@app.command()
def run(
    pdf: Annotated[Path, typer.Argument(exists=True, dir_okay=False, help="Path to datasheet PDF.")],
    model: Annotated[str, typer.Option("--model", "-m", help="Component model slug.")] = "dc_motor",
    variant: Annotated[
        str | None,
        typer.Option("--variant", "-v", help="Variant/order no. or voltage for multi-column catalog PDFs (e.g. '024 CR', '273755', '24V')."),
    ] = None,
    parser: Annotated[str, typer.Option("--parser", help="PDF parser: auto | pdfplumber | docling.")] = "auto",
    extractor: Annotated[
        str,
        typer.Option("--extractor", "-e", help="Extractor: auto | deterministic | gemini | openai | ollama."),
    ] = "auto",
    llm_model: Annotated[str | None, typer.Option("--llm-model", help="Override LLM model name.")] = None,
    out: Annotated[Path | None, typer.Option("--out", "-o", help="Output directory.")] = None,
    export_matlab: Annotated[
        bool, typer.Option("--export-matlab", help="Also generate a MATLAB (.m) Control System Toolbox script.")
    ] = False,
    no_report: Annotated[
        bool, typer.Option("--no-report", help="Skip Typst PDF report compilation.")
    ] = False,
    simulate_on_fail: Annotated[
        bool, typer.Option("--simulate-on-fail", help="Run simulation even if physics audit fails.")
    ] = False,
    strict: Annotated[
        bool, typer.Option("--strict", help="Exit with code 2 if physics audit returns FAIL.")
    ] = False,
) -> None:
    """Run full pipeline: PDF -> Schema/Units -> Physics Audit -> Simulation -> Typst Report."""
    target_dir = out or (Path("out") / pdf.stem)
    result = run_pipeline(
        pdf_path=pdf,
        output_dir=target_dir,
        model_type=model,
        variant=variant,
        parser_backend=parser,
        extractor_provider=extractor,
        llm_model=llm_model,
        run_simulation=True,
        simulate_on_fail=simulate_on_fail,
        export_matlab=export_matlab,
        generate_report=not no_report,
    )
    _render_audit_table(result.audit)

    if result.simulation is not None:
        kpi_table = Table(title="Simulation KPIs")
        kpi_table.add_column("Metric", style="cyan")
        kpi_table.add_column("Value", justify="right", style="bold")
        for k, v in result.simulation.kpis.items():
            kpi_table.add_row(k, str(v))
        console.print(kpi_table)
    else:
        console.print(
            "[bold yellow]Simulation skipped because physics audit returned FAIL "
            "(use --simulate-on-fail to override).[/bold yellow]"
        )

    if result.report_pdf is not None:
        console.print(f"[bold green]Engineering PDF report compiled:[/bold green] {result.report_pdf.resolve()}")
    console.print(f"[dim]All outputs saved to: {result.output_dir.resolve()}[/dim]")

    if strict and result.audit.overall_status == AuditStatus.FAIL:
        raise typer.Exit(code=2)


@app.command()
def version() -> None:
    """Show installed datasheet-to-sim version."""
    console.print(f"datasheet-to-sim {__version__}")


if __name__ == "__main__":
    app()

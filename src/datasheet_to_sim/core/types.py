"""Core domain models shared across ingestion, extraction, auditing, simulation, and reporting."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


class AuditStatus(StrEnum):
    PASS = "PASS"
    WARN = "WARN"
    FAIL = "FAIL"
    SKIPPED = "SKIPPED"


class MeasuredValue(BaseModel):
    """A single physical quantity extracted from a datasheet with provenance."""

    value: float = Field(..., description="Numeric value exactly as reported in the datasheet.")
    unit: str = Field(..., min_length=1, description="Original unit string from the datasheet.")
    source_page: int | None = Field(
        default=None, ge=1, description="1-indexed PDF page where the value was found."
    )
    source_quote: str | None = Field(
        default=None, description="Verbatim table row or line snippet supporting the extracted value."
    )


class NormalizedParameter(BaseModel):
    """Parameter normalized to canonical SI units while preserving original datasheet provenance."""

    key: str
    label: str
    symbol: str
    raw_value: float
    raw_unit: str
    si_value: float
    si_unit: str
    source_page: int | None = None
    source_quote: str | None = None


class AuditCheck(BaseModel):
    """Result of a single deterministic physics consistency check."""

    check_id: str
    name: str
    formula: str
    datasheet_value: float | None = None
    computed_value: float | None = None
    unit: str
    relative_error_pct: float | None = None
    warn_threshold_pct: float = 5.0
    fail_threshold_pct: float = 15.0
    status: AuditStatus
    notes: str


class AuditReport(BaseModel):
    """Aggregated physics & unit audit report for an extracted component specification."""

    component_type: str
    component_name: str
    source_file: str
    source_sha256: str
    extractor_name: str
    parser_name: str
    created_at_utc: str = Field(
        default_factory=lambda: datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    )
    overall_status: AuditStatus
    checks: list[AuditCheck]
    parameters: list[NormalizedParameter]
    warnings: list[str] = Field(default_factory=list)

    @property
    def passed_count(self) -> int:
        return sum(1 for c in self.checks if c.status == AuditStatus.PASS)

    @property
    def warn_count(self) -> int:
        return sum(1 for c in self.checks if c.status == AuditStatus.WARN)

    @property
    def fail_count(self) -> int:
        return sum(1 for c in self.checks if c.status == AuditStatus.FAIL)


class SimulationArtifact(BaseModel):
    """Reference to a generated plot, data table, or script."""

    kind: str
    title: str
    path: Path


class SimulationResult(BaseModel):
    """Structured outcome of an executable physics simulation run."""

    component_type: str
    component_name: str
    kpis: dict[str, Any]
    artifacts: list[SimulationArtifact] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)

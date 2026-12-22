"""Extensible registry for physical component plugins (DC motor, Series RLC circuit, and future families)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol

from pydantic import BaseModel

from datasheet_to_sim.core.types import AuditReport, SimulationResult
from datasheet_to_sim.ingestion.base import ParsedDocument


class ComponentPlugin(Protocol):
    """Contract implemented by every supported physical component family."""

    component_type: str
    display_name: str
    description: str
    spec_model: type[BaseModel]

    def extract_deterministic(
        self, document: ParsedDocument, variant: str | None = None
    ) -> BaseModel:
        """Deterministically extract a component specification from parsed PDF tables/text."""
        ...

    def extraction_prompt_guidance(self) -> str:
        """Component-specific extraction instructions for LLM structured-output extraction."""
        ...

    def audit(
        self,
        spec: BaseModel,
        document: ParsedDocument,
        extractor_name: str,
    ) -> AuditReport:
        """Normalize units to SI and run deterministic physics consistency checks."""
        ...

    def simulate(
        self,
        spec: BaseModel,
        output_dir: Path,
        export_matlab: bool = False,
    ) -> SimulationResult:
        """Run executable physics simulation, generate plots, and optionally export MATLAB code."""
        ...


class ComponentRegistry:
    """Simple registry mapping component type slugs to plugin implementations."""

    def __init__(self) -> None:
        self._plugins: dict[str, ComponentPlugin] = {}

    def register(self, plugin: ComponentPlugin) -> None:
        self._plugins[plugin.component_type] = plugin

    def get(self, component_type: str) -> ComponentPlugin:
        if component_type not in self._plugins:
            available = ", ".join(sorted(self._plugins)) or "(none)"
            raise KeyError(
                f"Unknown component type '{component_type}'. Available models: {available}"
            )
        return self._plugins[component_type]

    def list_plugins(self) -> list[ComponentPlugin]:
        return [self._plugins[k] for k in sorted(self._plugins)]


def build_default_registry() -> ComponentRegistry:
    """Build registry populated with built-in component models."""
    from datasheet_to_sim.models.dc_motor import DcMotorPlugin
    from datasheet_to_sim.models.rlc_circuit import RlcCircuitPlugin

    registry = ComponentRegistry()
    registry.register(DcMotorPlugin())
    registry.register(RlcCircuitPlugin())
    return registry


def get_plugin(component_type: str) -> Any:
    return build_default_registry().get(component_type)

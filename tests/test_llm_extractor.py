"""Unit tests for pluggable LLM extractors: header auth, schema/unit/physics-audit repair retries."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from datasheet_to_sim.extraction.llm import (
    GeminiExtractor,
    OpenAICompatibleExtractor,
    _check_spec_units_and_physics,
    _strip_json_fences,
    build_extraction_prompt,
)
from datasheet_to_sim.ingestion.base import load_parser
from datasheet_to_sim.models.dc_motor import DcMotorPlugin, DcMotorSpec

SAMPLES_DIR = Path(__file__).resolve().parent.parent / "samples"


def test_strip_json_fences() -> None:
    raw = '```json\n{"a": 1}\n```'
    assert json.loads(_strip_json_fences(raw)) == {"a": 1}


def test_openai_compatible_extractor_retries_on_schema_error(monkeypatch: Any) -> None:
    plugin = DcMotorPlugin()
    doc = load_parser("pdfplumber").parse(SAMPLES_DIR / "dc3590_24v_datasheet.pdf")
    valid_spec = plugin.extract_deterministic(doc)
    prompt = build_extraction_prompt(doc, plugin)
    assert "TARGET JSON SCHEMA" in prompt
    assert "DC-3590-24V" in prompt

    responses = [
        json.dumps({"component_name": "DC-3590-24V"}),
        f"```json\n{valid_spec.model_dump_json()}\n```",
    ]
    calls: list[list[dict[str, str]]] = []

    def fake_call_api(self: OpenAICompatibleExtractor, messages: list[dict[str, str]]) -> str:
        calls.append(list(messages))
        return responses[len(calls) - 1]

    monkeypatch.setattr(OpenAICompatibleExtractor, "_call_api", fake_call_api)
    extractor = OpenAICompatibleExtractor(
        provider_label="ollama",
        api_key="ollama",
        base_url="http://127.0.0.1:11434/v1",
        model="qwen2.5:7b",
        max_retries=2,
    )
    extracted = extractor.extract(doc, plugin)
    assert isinstance(extracted, DcMotorSpec)
    assert extracted.component_name == "DC-3590-24V"
    assert len(calls) == 2
    assert "strict Pydantic validation" in calls[1][-1]["content"]


def test_llm_extractor_retries_on_unit_error_and_physics_audit_fail(monkeypatch: Any) -> None:
    """P2 regression: retry loop feeds back Pint UnitValidationError and physics-audit FAIL diagnostics."""
    plugin = DcMotorPlugin()
    doc = load_parser("pdfplumber").parse(SAMPLES_DIR / "dc3590_24v_datasheet.pdf")
    valid_spec = plugin.extract_deterministic(doc)

    # Attempt 1: bad unit "nm" (nanometer instead of mNm/A) -> UnitValidationError
    bad_unit_dict = valid_spec.model_dump(mode="json")
    bad_unit_dict["torque_constant"]["unit"] = "nm"

    # Attempt 2: 10x decimal error on torque_constant -> Physics Audit FAIL (CHK-02/04/05)
    bad_phys_dict = valid_spec.model_dump(mode="json")
    bad_phys_dict["torque_constant"]["value"] = valid_spec.torque_constant.value * 0.1

    responses = [
        json.dumps(bad_unit_dict),
        json.dumps(bad_phys_dict),
        valid_spec.model_dump_json(),
    ]
    calls: list[list[dict[str, str]]] = []

    def fake_call_api(self: OpenAICompatibleExtractor, messages: list[dict[str, str]]) -> str:
        calls.append(list(messages))
        return responses[len(calls) - 1]

    monkeypatch.setattr(OpenAICompatibleExtractor, "_call_api", fake_call_api)
    extractor = OpenAICompatibleExtractor(
        provider_label="openai",
        api_key="test",
        base_url="https://api.openai.com/v1",
        model="gpt-4.1-mini",
        max_retries=2,
    )
    extracted = extractor.extract(doc, plugin)
    assert isinstance(extracted, DcMotorSpec)
    assert extracted.torque_constant.value == valid_spec.torque_constant.value
    assert len(calls) == 3
    assert "strict Pint unit validation" in calls[1][-1]["content"]
    assert "failed deterministic physics consistency checks" in calls[2][-1]["content"]


def test_gemini_extractor_sends_api_key_via_header_not_url(monkeypatch: Any) -> None:
    """P2 security regression: Gemini API key must be sent in x-goog-api-key header, never in URL query."""
    plugin = DcMotorPlugin()
    doc = load_parser("pdfplumber").parse(SAMPLES_DIR / "dc3590_24v_datasheet.pdf")
    valid_spec = plugin.extract_deterministic(doc)

    captured: dict[str, Any] = {}

    class DummyResponse:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, Any]:
            return {
                "candidates": [
                    {"content": {"parts": [{"text": valid_spec.model_dump_json()}]}}
                ]
            }

    def fake_post(self: httpx.Client, url: str, headers: dict[str, str] | None = None, json: Any = None) -> DummyResponse:
        captured["url"] = url
        captured["headers"] = headers or {}
        return DummyResponse()

    monkeypatch.setattr(httpx.Client, "post", fake_post)
    extractor = GeminiExtractor(api_key="super-secret-gemini-key", model="gemini-2.5-flash")
    spec = extractor.extract(doc, plugin)
    assert isinstance(spec, DcMotorSpec)
    assert "super-secret-gemini-key" not in captured["url"]
    assert "?key=" not in captured["url"]
    assert captured["headers"].get("x-goog-api-key") == "super-secret-gemini-key"


def test_gemini_extractor_retry_loop_recovers_from_unit_and_physics_errors(monkeypatch: Any) -> None:
    """Round-2 P1 regression: Gemini retry loop mirrors OpenAI unit & physics-audit feedback."""
    plugin = DcMotorPlugin()
    doc = load_parser("pdfplumber").parse(SAMPLES_DIR / "dc3590_24v_datasheet.pdf")
    valid_spec = plugin.extract_deterministic(doc)

    bad_unit_dict = valid_spec.model_dump(mode="json")
    bad_unit_dict["torque_constant"]["unit"] = "Hz"

    # Trigger thermal runaway (relative_error_pct is None) to verify None-safe formatting
    runaway_dict = valid_spec.model_dump(mode="json")
    runaway_dict["thermal_resistance_housing_ambient"]["value"] = 500.0

    responses = [
        json.dumps(bad_unit_dict),
        json.dumps(runaway_dict),
        valid_spec.model_dump_json(),
    ]
    calls: list[list[dict[str, Any]]] = []

    def fake_call_api(self: GeminiExtractor, contents: list[dict[str, Any]]) -> str:
        calls.append(list(contents))
        return responses[len(calls) - 1]

    monkeypatch.setattr(GeminiExtractor, "_call_api", fake_call_api)
    extractor = GeminiExtractor(api_key="test-key", model="gemini-2.5-flash", max_retries=2)
    extracted = extractor.extract(doc, plugin)
    assert isinstance(extracted, DcMotorSpec)
    assert len(calls) == 3
    assert "strict Pint unit validation" in calls[1][-1]["parts"][0]["text"]
    assert "failed deterministic physics consistency checks" in calls[2][-1]["parts"][0]["text"]

    # Direct check on _check_spec_units_and_physics when relative_error_pct is None
    runaway_spec = DcMotorSpec.model_validate(runaway_dict)
    feedback = _check_spec_units_and_physics(runaway_spec, doc, plugin, "test")
    assert feedback is not None
    assert "CHK-10" in feedback
    assert "(failed)" in feedback


def test_llm_extractors_raise_clean_runtime_error_on_empty_api_payload(monkeypatch: Any) -> None:
    """Round-2 P1 regression: malformed/empty LLM payloads raise clean RuntimeError, not KeyError/IndexError."""
    plugin = DcMotorPlugin()
    doc = load_parser("pdfplumber").parse(SAMPLES_DIR / "dc3590_24v_datasheet.pdf")

    class EmptyResponse:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, Any]:
            return {"choices": [], "candidates": []}

    monkeypatch.setattr(httpx.Client, "post", lambda *a, **kw: EmptyResponse())

    with pytest.raises(RuntimeError, match="empty or malformed"):
        OpenAICompatibleExtractor(
            provider_label="openai",
            api_key="test",
            base_url="https://api.openai.com/v1",
            model="gpt-4.1-mini",
            max_retries=0,
        ).extract(doc, plugin)

    with pytest.raises(RuntimeError, match="no candidates"):
        GeminiExtractor(api_key="test", model="gemini-2.5-flash", max_retries=0).extract(doc, plugin)

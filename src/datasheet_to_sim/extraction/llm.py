"""Pluggable LLM structured-output extractors with strict Pydantic, unit & physics-audit repair retry."""

from __future__ import annotations

import json
import re
from typing import Any

import httpx
from pydantic import BaseModel, ValidationError

from datasheet_to_sim.core.registry import ComponentPlugin
from datasheet_to_sim.core.types import AuditStatus
from datasheet_to_sim.core.units import UnitValidationError
from datasheet_to_sim.ingestion.base import ParsedDocument


def _strip_json_fences(raw_text: str) -> str:
    """Remove optional ```json ... ``` markdown fences around model output."""
    text = raw_text.strip()
    fence = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        return fence.group(1).strip()
    return text


def build_extraction_prompt(
    document: ParsedDocument,
    plugin: ComponentPlugin,
    variant: str | None = None,
) -> str:
    """Create a strict, schema-grounded extraction prompt with provenance instructions."""
    schema_json = json.dumps(plugin.spec_model.model_json_schema(), indent=2)
    context_md = document.to_markdown_context()
    variant_instruction = (
        f"\n5. MULTI-VARIANT DATASHEET SELECTION: Extract parameters ONLY for variant '{variant}'.\n"
        if variant
        else ""
    )
    return (
        "You are a precision engineering datasheet extraction engine.\n"
        "Extract ONLY parameters explicitly present in the datasheet below.\n"
        "RULES:\n"
        "1. Return ONLY a single valid JSON object matching the JSON Schema below.\n"
        "2. Preserve exact numeric values and original units verbatim — SI prefixes are case-sensitive "
        "(e.g. MOhm != mOhm, Nm != nm, uF != nF, °C != C).\n"
        "3. Populate `source_page` (1-indexed integer) and a brief `source_quote` for every extracted value.\n"
        "4. Use `null` for optional fields not present in the datasheet — NEVER guess or fabricate values."
        f"{variant_instruction}\n\n"
        f"COMPONENT GUIDANCE ({plugin.display_name}):\n{plugin.extraction_prompt_guidance()}\n\n"
        f"TARGET JSON SCHEMA:\n{schema_json}\n\n"
        f"DATASHEET CONTENT ({document.file_name}):\n{context_md}\n"
    )


def validate_json_against_model(raw_text: str, model_cls: type[BaseModel]) -> BaseModel:
    """Parse raw JSON text and strictly validate it against a Pydantic model."""
    cleaned = _strip_json_fences(raw_text)
    payload = json.loads(cleaned)
    return model_cls.model_validate(payload)


def _check_spec_units_and_physics(
    spec: BaseModel,
    document: ParsedDocument,
    plugin: ComponentPlugin,
    extractor_name: str,
) -> str | None:
    """Run unit normalization & physics audit; return concise diagnostic feedback on FAIL, else None.

    Raises `UnitValidationError` if unit parsing or dimensional conversion fails.
    """
    audit = plugin.audit(spec, document=document, extractor_name=extractor_name)
    if audit.overall_status != AuditStatus.FAIL:
        return None
    failed_lines = []
    for c in audit.checks:
        if c.status == AuditStatus.FAIL:
            err_txt = f"{c.relative_error_pct:.1f}% error" if c.relative_error_pct is not None else "failed"
            failed_lines.append(
                f"- {c.check_id} ({c.name}): datasheet={c.datasheet_value} {c.unit}, "
                f"computed={c.computed_value} {c.unit} ({err_txt}) — {c.notes}"
            )
    return "\n".join(failed_lines)


class OpenAICompatibleExtractor:
    """Structured-output extractor for OpenAI and local Ollama OpenAI-compatible endpoints."""

    def __init__(
        self,
        provider_label: str,
        api_key: str,
        base_url: str,
        model: str,
        timeout_s: float = 90.0,
        max_retries: int = 2,
    ) -> None:
        self.provider_label = provider_label
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.name = f"{provider_label}:{model}"

    def _call_api(self, messages: list[dict[str, str]]) -> str:
        url = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        body: dict[str, Any] = {
            "model": self.model,
            "temperature": 0.0,
            "response_format": {"type": "json_object"},
            "messages": messages,
        }
        with httpx.Client(timeout=self.timeout_s) as client:
            resp = client.post(url, headers=headers, json=body)
            resp.raise_for_status()
            data = resp.json()
        choices = data.get("choices") or []
        if not choices or not isinstance(choices[0], dict):
            raise RuntimeError(f"OpenAI-compatible endpoint ({self.name}) returned an empty or malformed response.")
        msg = choices[0].get("message")
        if not isinstance(msg, dict):
            raise RuntimeError(f"OpenAI-compatible endpoint ({self.name}) returned a malformed message object.")
        content = msg.get("content")
        if not content:
            raise RuntimeError(f"OpenAI-compatible endpoint ({self.name}) returned empty message content.")
        return str(content)

    def extract(
        self,
        document: ParsedDocument,
        plugin: ComponentPlugin,
        variant: str | None = None,
    ) -> BaseModel:
        prompt = build_extraction_prompt(document, plugin, variant=variant)
        messages = [
            {
                "role": "system",
                "content": "You output strictly valid JSON conforming to the provided schema.",
            },
            {"role": "user", "content": prompt},
        ]
        last_error: Exception | None = None
        last_valid_spec: BaseModel | None = None
        for attempt in range(self.max_retries + 1):
            raw_content = self._call_api(messages)
            try:
                spec = validate_json_against_model(raw_content, plugin.spec_model)
                audit_fail_msg = _check_spec_units_and_physics(spec, document, plugin, self.name)
                if audit_fail_msg is None:
                    return spec
                last_valid_spec = spec
                if attempt >= self.max_retries:
                    # Datasheet itself may contain an inconsistency; return parsed spec for deterministic FAIL report
                    return spec
                messages.append({"role": "assistant", "content": raw_content})
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "Your extracted parameters failed deterministic physics consistency checks:\n"
                            f"{audit_fail_msg}\n\n"
                            "Re-check the datasheet carefully for decimal, column, or unit-prefix misreads "
                            "(do NOT fabricate values — only correct extraction errors) and return the complete JSON."
                        ),
                    }
                )
            except (json.JSONDecodeError, ValidationError, UnitValidationError) as exc:
                last_error = exc
                if attempt >= self.max_retries:
                    break
                err_kind = (
                    "strict Pint unit validation"
                    if isinstance(exc, UnitValidationError)
                    else "strict Pydantic validation"
                )
                messages.append({"role": "assistant", "content": raw_content})
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"Your JSON failed {err_kind} with the following error:\n"
                            f"{exc}\n\n"
                            "Fix ONLY the schema/unit/JSON issues and return the complete corrected JSON object."
                        ),
                    }
                )
        if last_valid_spec is not None:
            return last_valid_spec
        raise RuntimeError(
            f"LLM extraction ({self.name}) failed strict validation: {last_error}"
        ) from last_error


class GeminiExtractor:
    """Structured-output extractor for Google Gemini REST API (`generateContent`)."""

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-2.5-flash",
        timeout_s: float = 90.0,
        max_retries: int = 2,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.name = f"gemini:{model}"

    def _call_api(self, contents: list[dict[str, Any]]) -> str:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model}:generateContent"
        )
        headers = {
            "x-goog-api-key": self.api_key,
            "Content-Type": "application/json",
        }
        body = {
            "contents": contents,
            "generationConfig": {
                "temperature": 0.0,
                "responseMimeType": "application/json",
            },
        }
        with httpx.Client(timeout=self.timeout_s) as client:
            resp = client.post(url, headers=headers, json=body)
            resp.raise_for_status()
            data = resp.json()
        candidates = data.get("candidates") or []
        if not candidates or not isinstance(candidates[0], dict):
            raise RuntimeError(f"Gemini API ({self.name}) returned no candidates (possibly safety-blocked).")
        content_obj = candidates[0].get("content")
        if not isinstance(content_obj, dict):
            raise RuntimeError(f"Gemini API ({self.name}) returned a malformed candidate content object.")
        parts = content_obj.get("parts")
        if not isinstance(parts, list):
            raise RuntimeError(f"Gemini API ({self.name}) returned a malformed candidate parts list.")
        text = "".join(str(p.get("text", "")) for p in parts if isinstance(p, dict))
        if not text.strip():
            raise RuntimeError(f"Gemini API ({self.name}) returned empty candidate content.")
        return text

    def extract(
        self,
        document: ParsedDocument,
        plugin: ComponentPlugin,
        variant: str | None = None,
    ) -> BaseModel:
        prompt = build_extraction_prompt(document, plugin, variant=variant)
        contents: list[dict[str, Any]] = [{"role": "user", "parts": [{"text": prompt}]}]
        last_error: Exception | None = None
        last_valid_spec: BaseModel | None = None
        for attempt in range(self.max_retries + 1):
            raw_content = self._call_api(contents)
            try:
                spec = validate_json_against_model(raw_content, plugin.spec_model)
                audit_fail_msg = _check_spec_units_and_physics(spec, document, plugin, self.name)
                if audit_fail_msg is None:
                    return spec
                last_valid_spec = spec
                if attempt >= self.max_retries:
                    return spec
                contents.append({"role": "model", "parts": [{"text": raw_content}]})
                contents.append(
                    {
                        "role": "user",
                        "parts": [
                            {
                                "text": (
                                    "Your extracted parameters failed deterministic physics consistency checks:\n"
                                    f"{audit_fail_msg}\n\n"
                                    "Re-check the datasheet for decimal, column, or unit-prefix misreads "
                                    "(never fabricate values) and return the complete JSON object only."
                                )
                            }
                        ],
                    }
                )
            except (json.JSONDecodeError, ValidationError, UnitValidationError) as exc:
                last_error = exc
                if attempt >= self.max_retries:
                    break
                err_kind = (
                    "strict Pint unit validation"
                    if isinstance(exc, UnitValidationError)
                    else "strict Pydantic validation"
                )
                contents.append({"role": "model", "parts": [{"text": raw_content}]})
                contents.append(
                    {
                        "role": "user",
                        "parts": [
                            {
                                "text": (
                                    f"Your JSON failed {err_kind}:\n"
                                    f"{exc}\n\n"
                                    "Return the complete corrected JSON object only."
                                )
                            }
                        ],
                    }
                )
        if last_valid_spec is not None:
            return last_valid_spec
        raise RuntimeError(
            f"Gemini extraction ({self.name}) failed strict validation: {last_error}"
        ) from last_error

"""Extractor protocol, .env loader, and provider factory (deterministic | gemini | openai | ollama)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Protocol

from pydantic import BaseModel

from datasheet_to_sim.core.registry import ComponentPlugin
from datasheet_to_sim.ingestion.base import ParsedDocument


class ParameterExtractor(Protocol):
    """Contract implemented by deterministic and LLM-backed parameter extractors."""

    name: str

    def extract(
        self,
        document: ParsedDocument,
        plugin: ComponentPlugin,
        variant: str | None = None,
    ) -> BaseModel:
        ...


class DeterministicExtractor:
    """Delegates to the component plugin's deterministic table/text extractor (zero API key)."""

    name: str = "deterministic"

    def extract(
        self,
        document: ParsedDocument,
        plugin: ComponentPlugin,
        variant: str | None = None,
    ) -> BaseModel:
        return plugin.extract_deterministic(document, variant=variant)


def load_dotenv_file(env_path: Path | None = None) -> None:
    """Load simple KEY=VALUE pairs from a local .env file without overriding existing env vars."""
    candidate = env_path or (Path.cwd() / ".env")
    if not candidate.is_file():
        return
    for raw_line in candidate.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ and value:
            os.environ[key] = value


def load_extractor(
    provider: str = "auto",
    model: str | None = None,
    base_url: str | None = None,
) -> ParameterExtractor:
    """Instantiate an extractor backend (`auto`, `deterministic`, `gemini`, `openai`, `ollama`)."""
    from datasheet_to_sim.extraction.llm import GeminiExtractor, OpenAICompatibleExtractor

    load_dotenv_file()
    normalized = provider.strip().lower()

    if normalized == "deterministic":
        return DeterministicExtractor()

    if normalized == "gemini":
        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError(
                "GEMINI_API_KEY is not set. Set it in your environment/.env or use --extractor deterministic."
            )
        chosen_model = model or os.getenv("D2S_GEMINI_MODEL", "gemini-2.5-flash")
        return GeminiExtractor(api_key=api_key, model=chosen_model)

    if normalized == "openai":
        api_key = os.getenv("OPENAI_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError(
                "OPENAI_API_KEY is not set. Set it in your environment/.env or use --extractor deterministic."
            )
        chosen_model = model or os.getenv("D2S_OPENAI_MODEL", "gpt-4.1-mini")
        chosen_url = base_url or os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
        return OpenAICompatibleExtractor(
            provider_label="openai",
            api_key=api_key,
            base_url=chosen_url,
            model=chosen_model,
        )

    if normalized == "ollama":
        chosen_model = model or os.getenv("D2S_OLLAMA_MODEL", "qwen2.5:7b")
        chosen_url = base_url or os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434/v1")
        return OpenAICompatibleExtractor(
            provider_label="ollama",
            api_key="ollama",
            base_url=chosen_url,
            model=chosen_model,
        )

    if normalized == "auto":
        if os.getenv("GEMINI_API_KEY", "").strip():
            return load_extractor("gemini", model=model, base_url=base_url)
        if os.getenv("OPENAI_API_KEY", "").strip():
            return load_extractor("openai", model=model, base_url=base_url)
        return DeterministicExtractor()

    raise ValueError(
        f"Unsupported extractor '{provider}'. Choose: auto, deterministic, gemini, openai, ollama."
    )

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from .models import RunConfig


class LLMConfigurationError(RuntimeError):
    pass


class LLMResponseError(RuntimeError):
    pass


@dataclass(slots=True)
class LLMSettings:
    model: str
    api_key: str
    base_url: str = ""
    temperature: float = 0.2
    timeout_seconds: int = 120


@dataclass(slots=True)
class LLMCompletion:
    text: str
    raw: Any


def load_project_env(project_root: str | Path) -> Path | None:
    env_path = Path(project_root) / ".env"
    if env_path.exists():
        load_dotenv(env_path, override=False)
        return env_path
    return None


def build_llm_client(project_root: str | Path, config: RunConfig) -> "LLMClient | None":
    if not config.enable_llm:
        return None
    load_project_env(project_root)
    settings = _settings_from_env(config)
    if settings is None:
        return None
    return LLMClient(settings)


def _settings_from_env(config: RunConfig) -> LLMSettings | None:
    api_key = (
        os.getenv("OPENAI_API_KEY")
        or os.getenv("DEEPSEEK_API_KEY")
        or os.getenv("LLM_API_KEY")
        or ""
    ).strip()
    if not api_key:
        return None
    base_url = (
        os.getenv("OPENAI_BASE_URL")
        or os.getenv("DEEPSEEK_BASE_URL")
        or os.getenv("LLM_BASE_URL")
        or ""
    ).strip()
    model = (
        os.getenv("OPENAI_MODEL")
        or os.getenv("LLM_MODEL")
        or os.getenv("MODEL_NAME")
        or ""
    ).strip()
    if not model:
        model = "gpt-4.1-mini"
    if model.lower() == "deepseek":
        model = os.getenv("DEEPSEEK_MODEL", "deepseek-chat").strip() or "deepseek-chat"
    return LLMSettings(
        model=model,
        api_key=api_key,
        base_url=base_url,
        temperature=config.llm_temperature,
        timeout_seconds=config.llm_timeout_seconds,
    )


class LLMClient:
    """Thin wrapper around an OpenAI-compatible chat completion API."""

    def __init__(self, settings: LLMSettings) -> None:
        self.settings = settings
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise LLMConfigurationError("The openai package is required for LLM-driven execution.") from exc
        self.client = OpenAI(
            api_key=settings.api_key,
            base_url=settings.base_url or None,
            timeout=settings.timeout_seconds,
        )

    @property
    def model(self) -> str:
        return self.settings.model

    def complete_text(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float | None = None,
    ) -> LLMCompletion:
        response = self.client.chat.completions.create(
            model=self.settings.model,
            temperature=self.settings.temperature if temperature is None else temperature,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        message = response.choices[0].message.content or ""
        return LLMCompletion(text=message, raw=response)

    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float | None = None,
    ) -> tuple[dict[str, Any], LLMCompletion]:
        last_error: Exception | None = None
        try:
            response = self.client.chat.completions.create(
                model=self.settings.model,
                temperature=self.settings.temperature if temperature is None else temperature,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            )
            message = response.choices[0].message.content or "{}"
            parsed = _parse_json_object(message)
            return parsed, LLMCompletion(text=message, raw=response)
        except Exception as exc:
            last_error = exc
        fallback_prompt = (
            f"{user_prompt}\n\n"
            "Return one JSON object only. Do not use markdown fences. "
            "Do not add any explanation outside JSON."
        )
        try:
            completion = self.complete_text(system_prompt, fallback_prompt, temperature=temperature)
            return _parse_json_object(completion.text), completion
        except Exception as exc:
            raise LLMResponseError(str(last_error or exc)) from exc


def _parse_json_object(text: str) -> dict[str, Any]:
    cleaned = _strip_fences(text)
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        parsed = json.loads(_extract_json_object(cleaned))
    if not isinstance(parsed, dict):
        raise LLMResponseError("LLM response was not a JSON object.")
    return parsed


def _strip_fences(text: str) -> str:
    stripped = text.strip()
    stripped = re.sub(r"^```(?:json)?\s*", "", stripped)
    stripped = re.sub(r"\s*```$", "", stripped)
    return stripped.strip()


def _extract_json_object(text: str) -> str:
    start = text.find("{")
    if start < 0:
        raise LLMResponseError("No JSON object found in LLM response.")
    depth = 0
    in_string = False
    escaped = False
    for index in range(start, len(text)):
        char = text[index]
        if escaped:
            escaped = False
            continue
        if char == "\\":
            escaped = True
            continue
        if char == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[start : index + 1]
    raise LLMResponseError("Unbalanced JSON object in LLM response.")

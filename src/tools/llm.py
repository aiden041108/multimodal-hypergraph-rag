"""LLM call helpers with retry, JSON recovery, and diagnostics."""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from src.tools.config import local_llm_enabled

DEFAULT_MAX_RETRIES = 3
DEFAULT_RETRY_SECONDS = 2.0
CONTENT_PREVIEW_CHARS = 600


# ---------------------------------------------------------------------------
# Error
# ---------------------------------------------------------------------------


@dataclass
class LLMCallError(Exception):
    stage: str
    context: Dict[str, Any]
    attempts: List[Dict[str, Any]] = field(default_factory=list)
    message: str = "LLM call failed."

    def __str__(self) -> str:
        item = self.context.get("item_id") or self.context.get("source_id") or "unknown"
        detail = ""
        if self.attempts:
            error_type = self.attempts[-1].get("error_type")
            if error_type:
                detail = f" last_error_type={error_type}"
            error = str(self.attempts[-1].get("error", ""))
            if error.startswith("LOCAL_LLM=FALSE requires LiteLLM configuration"):
                detail = f"{detail} last_error={error}"
        return f"{self.message} stage={self.stage} item={item}{detail}"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "stage": self.stage,
            "context": self.context,
            "message": self.message,
            "attempts": self.attempts,
        }


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def call_llm_text(
    request: Dict[str, Any],
    *,
    stage: str,
    context: Optional[Dict[str, Any]] = None,
    max_retries: int = DEFAULT_MAX_RETRIES,
    retry_seconds: float = DEFAULT_RETRY_SECONDS,
) -> str:
    """Call LLM and return raw text content (with retries)."""
    content = _call_llm(
        request=request,
        stage=stage,
        context=context or {},
        max_retries=max_retries,
        retry_seconds=retry_seconds,
    )
    if isinstance(content, str):
        return content.strip()
    return json.dumps(content, ensure_ascii=False)


def call_llm_json(
    request: Dict[str, Any],
    *,
    stage: str,
    context: Optional[Dict[str, Any]] = None,
    max_retries: int = DEFAULT_MAX_RETRIES,
    retry_seconds: float = DEFAULT_RETRY_SECONDS,
) -> Dict[str, Any]:
    """Call LLM and parse response as JSON dict (with retries + recovery)."""
    attempts: List[Dict[str, Any]] = []
    runtime_context = context or {}
    for attempt_number in range(1, max_retries + 1):
        try:
            content, elapsed = _completion_content(dict(request))
            parsed = _parse_json_content(content)
            if not isinstance(parsed, dict):
                raise ValueError(f"Expected JSON object, got {type(parsed).__name__}.")
            attempts.append(
                {
                    "attempt": attempt_number,
                    "ok": True,
                    "seconds": round(elapsed, 3),
                    "content_preview": _preview(content),
                }
            )
            return parsed
        except Exception as error:
            attempts.append(
                _attempt_error(
                    attempt_number=attempt_number,
                    error=error,
                    content=_content_preview_from_error(error),
                )
            )
            if attempt_number < max_retries:
                time.sleep(retry_seconds * attempt_number)

    raise LLMCallError(
        stage=stage,
        context=runtime_context,
        attempts=attempts,
        message="LLM JSON call failed after retries.",
    )


# ---------------------------------------------------------------------------
# Temperature helper
# ---------------------------------------------------------------------------


def supports_temperature_zero(model: str) -> bool:
    """Some models (o3, gpt-5, etc.) ignore temperature=0; skip it for those."""
    normalized = model.lower().removeprefix("openai/")
    fixed_temperature_prefixes = (
        "gpt-5",
        "o3",
        "o4",
        "deepseek.r1",
    )
    return not normalized.startswith(fixed_temperature_prefixes)


# ---------------------------------------------------------------------------
# OpenAI completion
# ---------------------------------------------------------------------------


def _completion_content(request: Dict[str, Any]) -> tuple[Any, float]:
    """Call OpenAI chat completions and return (content, elapsed_seconds)."""
    from openai import OpenAI

    api_key, base_url = _client_settings(
        api_key=request.pop("api_key", None),
        base_url=request.pop("base_url", None),
    )
    model = _openai_model_name(request.pop("model"), base_url=base_url)

    client_kwargs: Dict[str, Any] = {}
    if api_key:
        client_kwargs["api_key"] = api_key
    client_kwargs["base_url"] = base_url
    client = OpenAI(**client_kwargs)

    started_at = time.monotonic()
    response = client.chat.completions.create(model=model, **request)
    elapsed = time.monotonic() - started_at
    content = response.choices[0].message.content
    if content is None or (isinstance(content, str) and not content.strip()):
        raise ValueError("LLM returned empty content.")
    return content, elapsed


def _client_settings(
    *,
    api_key: Any = None,
    base_url: Any = None,
) -> tuple[str | None, str]:
    """Return OpenAI-compatible client settings for the selected provider."""
    if local_llm_enabled():
        # TODO(publish): keep only this direct OpenAI branch.
        return (
            str(api_key) if api_key else _env("OPENAI_API_KEY"),
            str(base_url)
            if base_url
            else _env("OPENAI_BASE_URL") or "https://api.openai.com/v1",
        )

    litellm_api_key = str(api_key) if api_key else _env("LITELLM_API_KEY")
    litellm_base_url = str(base_url) if base_url else _env("LITELLM_BASE_URL")
    missing = []
    if not litellm_api_key:
        missing.append("LITELLM_API_KEY")
    if not litellm_base_url:
        missing.append("LITELLM_BASE_URL")
    if missing:
        joined = ", ".join(missing)
        raise RuntimeError(
            f"LOCAL_LLM=FALSE requires LiteLLM configuration: {joined}."
        )
    return litellm_api_key, litellm_base_url


def _env(name: str) -> str | None:
    value = os.environ.get(name)
    if value is None or not value.strip():
        return None
    return value.strip()


def _openai_model_name(model: Any, *, base_url: str | None = None) -> str:
    """Normalize direct OpenAI model names while preserving proxy route names."""
    value = str(model or "").strip()
    if not value:
        raise ValueError("OpenAI model is required.")
    if value.startswith("openai/") and _uses_direct_openai(base_url):
        return value.split("/", 1)[1]
    return value


def _uses_direct_openai(base_url: str | None) -> bool:
    if not base_url:
        return True
    return "api.openai.com" in base_url


# ---------------------------------------------------------------------------
# Internal retry loop
# ---------------------------------------------------------------------------


def _call_llm(
    *,
    request: Dict[str, Any],
    stage: str,
    context: Dict[str, Any],
    max_retries: int,
    retry_seconds: float,
) -> Any:
    """Retry wrapper for text calls (non-JSON)."""
    attempts: List[Dict[str, Any]] = []
    for attempt_number in range(1, max_retries + 1):
        try:
            content, elapsed = _completion_content(dict(request))
            if content is None or (isinstance(content, str) and not content.strip()):
                raise ValueError("LLM returned empty content.")
            attempts.append(
                {
                    "attempt": attempt_number,
                    "ok": True,
                    "seconds": round(elapsed, 3),
                    "content_preview": _preview(content),
                }
            )
            return content
        except Exception as error:
            attempts.append(
                _attempt_error(
                    attempt_number=attempt_number,
                    error=error,
                    content=_content_preview_from_error(error),
                )
            )
            if attempt_number < max_retries:
                time.sleep(retry_seconds * attempt_number)

    raise LLMCallError(
        stage=stage,
        context=context,
        attempts=attempts,
        message="LLM text call failed after retries.",
    )


# ---------------------------------------------------------------------------
# JSON parsing / recovery
# ---------------------------------------------------------------------------


def _parse_json_content(content: Any) -> Any:
    """Parse JSON from LLM response, recovering from markdown fences."""
    if isinstance(content, (dict, list)):
        return content
    if not isinstance(content, str):
        raise ValueError(f"Unsupported response content type: {type(content).__name__}.")

    text = content.strip()
    if not text:
        raise ValueError("LLM returned empty JSON content.")

    try:
        return json.loads(text)
    except json.JSONDecodeError as original_error:
        recovered = _recover_json_text(text)
        if recovered == text:
            raise original_error
        return json.loads(recovered)


def _recover_json_text(text: str) -> str:
    """Try to extract JSON from markdown fences or brace/bracket boundaries."""
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        return fenced.group(1).strip()

    first_object = text.find("{")
    last_object = text.rfind("}")
    if 0 <= first_object < last_object:
        return text[first_object : last_object + 1].strip()

    first_array = text.find("[")
    last_array = text.rfind("]")
    if 0 <= first_array < last_array:
        return text[first_array : last_array + 1].strip()

    return text


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------


def _attempt_error(
    *,
    attempt_number: int,
    error: Exception,
    content: str = "",
) -> Dict[str, Any]:
    return {
        "attempt": attempt_number,
        "ok": False,
        "error_type": type(error).__name__,
        "error": str(error),
        "content_preview": content,
    }


def _content_preview_from_error(error: Exception) -> str:
    if isinstance(error, json.JSONDecodeError):
        return _preview(error.doc)
    return ""


def _preview(content: Any) -> str:
    if content is None:
        return ""
    if not isinstance(content, str):
        content = json.dumps(content, ensure_ascii=False)
    content = " ".join(content.split())
    if len(content) > CONTENT_PREVIEW_CHARS:
        return content[: CONTENT_PREVIEW_CHARS - 3] + "..."
    return content

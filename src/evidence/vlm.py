"""LiteLLM-backed VLM descriptions for visual Evidence Blocks."""

from __future__ import annotations

import base64
import mimetypes
import os
from pathlib import Path
from typing import Any, Dict, Optional

from litellm import completion


SYSTEM_PROMPT = """You describe visual evidence blocks for a document RAG system.

Return a concise, grounded description of only what is visible. Do not infer
hidden meaning. Mention visible labels, components, diagrams, arrows, layout,
and relationships when they are visually apparent.
"""


def describe_visual_evidence(
    *,
    crop_path: str | Path,
    page_image_path: str | Path,
    bbox: Optional[Dict[str, float]],
    page_size: Optional[Dict[str, float]],
    source_ref: str,
    model: str,
) -> str:
    content = [
        {
            "type": "text",
            "text": _build_prompt(
                bbox=bbox,
                page_size=page_size,
                source_ref=source_ref,
            ),
        },
        {
            "type": "image_url",
            "image_url": {"url": _image_data_url(Path(crop_path))},
        },
        {
            "type": "image_url",
            "image_url": {"url": _image_data_url(Path(page_image_path))},
        },
    ]

    request: Dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": content},
        ],
    }
    if _supports_temperature_zero(model):
        request["temperature"] = 0

    api_base = _first_env("LITELLM_BASE_URL", "LITELLM_API_BASE", "OPENAI_API_BASE")
    api_key = _first_env("LITELLM_API_KEY", "OPENAI_API_KEY")
    if api_base:
        request["model"] = _openai_compatible_proxy_model(model)
        request["api_base"] = api_base.rstrip("/")
    if api_key:
        request["api_key"] = api_key

    response = completion(**request)
    content_text = response.choices[0].message.content
    if not content_text or not content_text.strip():
        return ""
    cleaned = _clean_text(content_text)
    if cleaned.upper() == "NO_USEFUL_EVIDENCE":
        return ""
    return cleaned


def _build_prompt(
    *,
    bbox: Optional[Dict[str, float]],
    page_size: Optional[Dict[str, float]],
    source_ref: str,
) -> str:
    return f"""Describe the visual evidence in the first image crop.

The second image is the full page. Use it only to understand local document
context such as nearby captions, section headings, callouts, or table references.
Focus the description on the first image crop.

Source ref: {source_ref}
BBox on page: {bbox}
Page size: {page_size}

Return concise text with these fields:
Visual content: what is visibly present in the crop.
Local meaning: what this crop appears to explain within this page context.
Search cues: key terms useful for matching this evidence to semantic hyperedges.
Limitations: only visibility or readability limits.

Do not infer beyond the crop and page. Preserve visible text labels when
readable. If the crop is decorative, blank, or unreadable, return exactly:
NO_USEFUL_EVIDENCE
"""


def _image_data_url(path: Path) -> str:
    mime_type = mimetypes.guess_type(path.name)[0] or "image/png"
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime_type};base64,{encoded}"


def _first_env(*names: str) -> str | None:
    for name in names:
        value = os.environ.get(name)
        if value:
            return value
    return None


def _supports_temperature_zero(model: str) -> bool:
    normalized = model.lower()
    fixed_temperature_prefixes = (
        "openai/gpt-5",
        "gpt-5",
        "openai/o",
        "o3",
        "o4",
        "deepseek.r1",
    )
    return not normalized.startswith(fixed_temperature_prefixes)


def _openai_compatible_proxy_model(model: str) -> str:
    if model.startswith("openai/openai/"):
        return model
    return f"openai/{model}"


def _clean_text(value: str) -> str:
    return " ".join(value.split())

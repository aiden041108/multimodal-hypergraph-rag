"""VLM(Vision-Language Model)으로 figure crop을 설명하는 모듈.

이 모듈은 Evidence Block 구축 중 figure 유형의 crop에 대해
LLM의 vision 기능을 사용하여 이미지 설명을 생성합니다.

데이터 흐름:
    crop 이미지 (figure)   ──┐
    전체 페이지 이미지      ──┼→ LLM (vision) → 텍스트 설명 → evidence block의 vlm_text
    bbox/page_size/source  ──┘

LLM에게 전달하는 정보:
    1. crop 이미지: 설명할 대상 (figure/diagram)
    2. 전체 페이지 이미지: 주변 문맥 (캡션, 제목 등) 참고용
    3. bbox/page_size: crop 위치 정보
    4. source_ref: DLA 구조 내 위치

LLM 응답 형식:
    - Visual content: crop에 보이는 것
    - Local meaning: 페이지 문맥에서의 의미
    - Search cues: 검색에 유용한 키워드
    - Limitations: 읽기 어려운 부분
    - "NO_USEFUL_EVIDENCE": 의미 없는 crop (장식, 빈 공간 등)
"""

from __future__ import annotations

import base64
import mimetypes
from pathlib import Path
from typing import Any, Dict, Optional

from src.tools.llm import call_llm_text, supports_temperature_zero


# VLM 시스템 프롬프트: LLM이 "시각적 증거 설명자" 역할을 하도록 지시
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
    """VLM으로 figure crop의 텍스트 설명을 생성합니다.

    crop 이미지와 전체 페이지 이미지를 함께 LLM에 전달하여,
    crop의 시각적 내용과 페이지 문맥을 함께 고려한 설명을 생성합니다.

    Args:
        crop_path:        figure crop 이미지 경로
        page_image_path:  전체 페이지 이미지 경로 (문맥 참고용)
        bbox:             crop의 PDF 좌표 {"x0", "y0", "x1", "y1"}
        page_size:        페이지 크기 {"width", "height"}
        source_ref:       DLA 구조 내 위치 (예: "dla.pictures[0].prov[0]")
        model:            LLM 모델명

    Returns:
        str — 생성된 설명 텍스트. 의미 없는 crop이면 빈 문자열.
    """
    # LLM 메시지 구성: 텍스트 프롬프트 + crop 이미지 + 전체 페이지 이미지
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
            # 첫 번째 이미지: 설명할 crop
            "type": "image_url",
            "image_url": {"url": _image_data_url(Path(crop_path))},
        },
        {
            # 두 번째 이미지: 전체 페이지 (문맥 참고용)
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
    if supports_temperature_zero(model):
        request["temperature"] = 0

    # LLM 호출 (텍스트 응답)
    content_text = call_llm_text(
        request,
        stage="evidence_vlm",
        context={
            "item_id": str(crop_path),
            "crop_path": str(crop_path),
            "page_image_path": str(page_image_path),
            "source_ref": source_ref,
            "model": model,
        },
    )
    if not content_text:
        return ""

    cleaned = _clean_text(content_text)
    # LLM이 의미 없는 crop으로 판단하면 빈 문자열 반환
    if cleaned.upper() == "NO_USEFUL_EVIDENCE":
        return ""
    return cleaned


def _build_prompt(
    *,
    bbox: Optional[Dict[str, float]],
    page_size: Optional[Dict[str, float]],
    source_ref: str,
) -> str:
    """VLM 프롬프트를 생성합니다.

    LLM에게 4가지 필드로 구조화된 응답을 요청합니다:
    - Visual content: 보이는 것
    - Local meaning: 페이지 문맥에서의 의미
    - Search cues: 검색 키워드
    - Limitations: 읽기 어려운 부분
    """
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
    """이미지 파일을 data URL (base64)로 변환합니다.

    OpenAI Vision API는 이미지를 base64 data URL로 받을 수 있습니다.
    예: "data:image/png;base64,iVBORw0KGgo..."
    """
    mime_type = mimetypes.guess_type(path.name)[0] or "image/png"
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime_type};base64,{encoded}"


def _clean_text(value: str) -> str:
    """연속 공백을 단일 공백으로 정규화합니다."""
    return " ".join(value.split())

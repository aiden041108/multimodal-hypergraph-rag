"""LLM을 호출하여 텍스트에서 하이퍼그래프 fragment를 추출하는 모듈.

이 모듈은 prompts.py가 만든 프롬프트를 LLM에 보내고,
structured output (JSON Schema)으로 결과를 받아옵니다.

데이터 흐름:
    페이지 텍스트
      → build_extraction_prompt() (prompts.py)    ← 프롬프트 생성
      → extract_hypergraph_fragment() (이 모듈)    ← LLM 호출
      → JSON {"hyperedges": [...]}                 ← LLM 응답
      → builder.py에서 그래프에 통합               ← 다음 단계

LLM 응답 JSON 구조 (OpenAI Structured Output):
    {
        "hyperedges": [
            {
                "type": "definition",
                "description": "GNN은 그래프 구조 데이터에서 동작하는 신경망이다",
                "score": 0.95,
                "nodes": [
                    {
                        "name": "GNN",
                        "aliases": ["Graph Neural Network"],
                        "description": "...",
                        "reuse_node_id": "n_001",   ← 기존 노드 재사용 (빈 문자열이면 새 노드)
                        "score": 0.90
                    },
                    ...  (최소 2개)
                ]
            },
            ...
        ]
    }
"""

from __future__ import annotations

from typing import Any, Dict

from src.tools.llm import call_llm_json, supports_temperature_zero

from .models import HYPEREDGE_TYPES
from .prompts import SYSTEM_PROMPT, build_extraction_prompt


def extract_hypergraph_fragment(
    text: str,
    page_number: int,
    source_id: str,
    model: str,
    retrieval_context: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """LLM을 호출하여 한 페이지의 텍스트에서 하이퍼그래프 fragment를 추출합니다.

    OpenAI의 Structured Output(json_schema)을 사용하여
    LLM이 정확한 JSON 스키마에 맞는 응답만 생성하도록 강제합니다.

    page_number와 source_id는 LLM 프롬프트에 포함되지 않습니다.
    (추출 품질에 무관한 메타데이터 — 그래프 업데이트 시 별도로 저장)
    로깅/디버깅용 context에만 사용됩니다.

    Args:
        text:              페이지 텍스트
        page_number:       1-based 페이지 번호 (로깅용)
        source_id:         문서 ID (로깅용)
        model:             LLM 모델명 (예: "openai/gpt-5.4")
        retrieval_context: 이전 페이지에서 추출된 노드/엣지 후보
                           (VDB 검색 결과. 첫 페이지에서는 None)

    Returns:
        dict — LLM 응답 JSON:
            {"hyperedges": [{"type": ..., "description": ..., "nodes": [...]}]}
    """
    # LLM 요청 구성
    request: Dict[str, Any] = {
        "model": model,
        # Structured Output: LLM이 이 JSON 스키마에 맞는 응답만 생성하도록 강제
        "response_format": _hypergraph_response_format(),
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": build_extraction_prompt(
                    text=text,
                    retrieval_context=retrieval_context,
                ),
            },
        ],
    }
    # 일부 모델(o1 등)은 temperature=0을 지원하지 않으므로 확인 후 설정
    if supports_temperature_zero(model):
        request["temperature"] = 0

    # LLM 호출 (재시도, JSON 파싱, 에러 처리 포함)
    return call_llm_json(
        request,
        stage="hypergraph_extraction",
        context={
            "item_id": source_id,
            "source_id": source_id,
            "page_number": page_number,
            "model": model,
        },
    )


def _hypergraph_response_format() -> Dict[str, Any]:
    """OpenAI Structured Output에 사용할 JSON 스키마를 반환합니다.

    이 스키마는 LLM의 응답을 다음 구조로 강제합니다:
    - 최상위: {"hyperedges": [...]}
    - 각 hyperedge: type(enum), description(str), score(0~1), nodes(배열, 최소 2개)
    - 각 node: name, aliases, description, reuse_node_id, score

    strict=True이므로 LLM은 이 스키마에 100% 맞는 JSON만 생성합니다.
    (hallucination이나 잘못된 키를 방지)

    Returns:
        dict — OpenAI response_format 파라미터에 전달할 JSON 스키마
    """
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "semantic_hypergraph_fragment",
            "strict": True,
            "schema": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "hyperedges": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "properties": {
                                "type": {
                                    "type": "string",
                                    "enum": sorted(HYPEREDGE_TYPES),
                                },
                                "description": {"type": "string"},
                                "score": {
                                    "type": "number",
                                    "minimum": 0.0,
                                    "maximum": 1.0,
                                },
                                "nodes": {
                                    "type": "array",
                                    "minItems": 2,  # 하이퍼엣지는 최소 2개 노드 연결
                                    "items": {
                                        "type": "object",
                                        "additionalProperties": False,
                                        "properties": {
                                            "name": {"type": "string"},
                                            "aliases": {
                                                "type": "array",
                                                "items": {"type": "string"},
                                            },
                                            "description": {"type": "string"},
                                            # reuse_node_id: 기존 노드 ID 또는 "" (새 노드)
                                            "reuse_node_id": {"type": "string"},
                                            "score": {
                                                "type": "number",
                                                "minimum": 0.0,
                                                "maximum": 1.0,
                                            },
                                        },
                                        "required": [
                                            "name",
                                            "aliases",
                                            "description",
                                            "reuse_node_id",
                                            "score",
                                        ],
                                    },
                                },
                            },
                            "required": [
                                "type",
                                "description",
                                "score",
                                "nodes",
                            ],
                        },
                    }
                },
                "required": ["hyperedges"],
            },
        },
    }

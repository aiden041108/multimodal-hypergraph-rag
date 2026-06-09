"""Evidence → HyperGraph enrichment를 위한 LLM 호출 모듈.

이 모듈은 Enrichment 단계에서 LLM을 호출하여
evidence block과 그래프 context를 분석하고 그래프 개선점을 추출합니다.

함수 구조:
    ┌─ enrich_evidence_graph_batch()  ← 메인 (단일 단계)
    │    evidence + graph context → local_nodes + SUPPORT/REINFORCE/DISCOVER
    │
    ├─ extract_evidence_fragment_batch()  ← 레거시 (2단계 중 1단계)
    ├─ compare_fragment_to_graph_batch()  ← 레거시 (2단계 중 2단계)
    └─ link_evidence_batch()              ← 레거시 (link 중심)

현재 파이프라인은 enrich_evidence_graph_batch()만 사용합니다.
레거시 함수들은 이전 노트북/ablation 실험 호환을 위해 유지합니다.

LLM 응답 구조 (enrich_evidence_graph_batch):
    {
        "items": [
            {
                "evidence_block_id": "eb_000001",
                "useful": true,
                "local_nodes": [             ← evidence에서 추출된 개념
                    {
                        "local_id": "fn_0001",
                        "name": "GNN",
                        "aliases": [...],
                        "description": "...",
                        "matched_graph_node_id": "n_001"  ← 기존 노드 매칭 (없으면 "")
                    }
                ],
                "support": [                 ← 기존 엣지 확인
                    {"hyperedge_id": "h_042", "claim": "...", "confidence": 0.9}
                ],
                "reinforce": [               ← 기존 엣지 보강
                    {"hyperedge_id": "h_043", "added_claim": "...", ...}
                ],
                "discoveries": [             ← 새 엣지 발견
                    {
                        "type": "definition",
                        "description": "...",
                        "nodes": [{"fragment_node_id": "fn_0001", ...}],
                        "confidence": 0.8
                    }
                ]
            }
        ]
    }
"""

from __future__ import annotations

import json
from typing import Any, Dict, List

from src.construction.hypergraph.models import HYPEREDGE_TYPES
from src.tools.llm import call_llm_json, supports_temperature_zero

# ═══════════════════════════════════════════════════════════════════════════
# 시스템 프롬프트 — 단일 단계 enrichment
# LLM에게 "Evidence + Graph → 그래프 개선" 역할을 부여합니다.
# ═══════════════════════════════════════════════════════════════════════════

ENRICH_SYSTEM_PROMPT = """You are part of a dual-layer document understanding pipeline.

## Theoretical Context

This system separates shared semantic meaning from modality-native
representation. Documents encode knowledge across multiple representation
spaces (linguistic, visual-spatial, tabular-structural). The Semantic
HyperGraph was constructed from the linguistic representation space (text),
capturing meaning most directly encoded through sequential structure. Evidence
Blocks preserve content in its native representation space — original figures,
tables, and layout regions — with concept descriptions extracted via VLM.

Your task is bidirectional enrichment: connecting these two layers by
describing the semantic relationship between graph knowledge and grounded
evidence.

## What You Receive

For each evidence block, you receive:
- **evidence_text** — concept descriptions extracted from the evidence's native
  representation space (e.g., VLM-parsed figure content, structured table text).
  This is NEW information from the original document. (provenance: EVIDENCE)
- **candidate_node_ids** / **candidate_hyperedge_ids** — IDs of graph elements
  that the retrieval system found to be semantically related.
  These represent EXISTING knowledge in the shared semantic layer. (provenance: GRAPH)
- The full details of candidate nodes and hyperedges are provided separately.

## Your Task

For each evidence block:

1. **Decide usefulness**: Is this evidence valuable for enriching the graph?
   Mark useful=false if it is decorative, duplicated, boilerplate, unreadable,
   or has no graph value.

2. **Extract local nodes** from the EVIDENCE text (not from graph context).
   - These are short reusable concepts/entities found in the evidence.
   - Use local IDs like fn_0001, fn_0002 within each evidence block.
   - If a local node is clearly the SAME entity as a candidate graph node,
     set matched_graph_node_id to that candidate's ID.
   - Otherwise leave matched_graph_node_id as an empty string.

3. **Classify graph improvements** — describe how the evidence relates to
   existing graph knowledge:
   - **SUPPORT**: The evidence confirms an existing candidate hyperedge.
     The relationship: evidence provides grounded confirmation from its native
     representation space.
   - **REINFORCE**: The evidence adds grounded detail to an existing candidate
     hyperedge that the linguistic representation space alone could not express.
     The relationship: evidence enriches semantic understanding with
     modality-specific perspective.
   - **DISCOVER**: The evidence reveals a genuinely new relation connecting
     nodes that is NOT already captured by any candidate hyperedge. This
     typically occurs when the evidence's native representation space encodes
     relationships not expressible in the text from which the graph was built.
     For discovery nodes, reference local node IDs via fragment_node_id.
     Set reuse_node_id to a candidate node ID if clearly the same entity,
     otherwise leave it empty.

## Critical Rules

- Do NOT infer facts from general knowledge. Only use what the evidence states.
- Do NOT copy candidate hyperedge descriptions as new discoveries.
- Do NOT reuse node IDs for merely related (but different) concepts.
- Prefer NO action over weak or speculative graph changes.
- Every discovery must have at least 2 nodes.
"""

# ═══════════════════════════════════════════════════════════════════════════
# 레거시 프롬프트 (이전 노트북/ablation 호환용, 현재 파이프라인에서 미사용)
# ═══════════════════════════════════════════════════════════════════════════

FRAGMENT_SYSTEM_PROMPT = """Extract compact semantic knowledge from Evidence Blocks.

Evidence Blocks are grounded multimodal document regions. Build a small
Evidence Knowledge Fragment from only the provided evidence text and metadata.
Do not infer facts from general knowledge. If the evidence is decorative,
duplicated, boilerplate, unreadable, or has no graph value, mark useful=false.
"""

COMPARISON_SYSTEM_PROMPT = """Compare Evidence Knowledge Fragments to a Semantic HyperGraph.

Classify each fragment's graph value as SUPPORT, REINFORCE, or DISCOVER.
Use only candidate hyperedge IDs for support/reinforce actions. For discoveries,
reuse only candidate node IDs when the fragment node is clearly the same entity;
otherwise leave reuse_node_id empty so the caller can create a new node.
Do not create unsupported claims or reuse nodes for merely related concepts.
"""

LINK_ROLES = {"supports", "visualizes", "refines", "qualifies"}

LEGACY_LINK_SYSTEM_PROMPT = """You link grounded Evidence Blocks to a Semantic HyperGraph.

Use only the provided evidence, candidate hyperedges, and existing nodes.
Do not create new nodes. Prefer no link over weak or speculative links.
If evidence is decorative, duplicated, boilerplate, unreadable, OCR noise, or
not clearly related to any candidate hyperedge, return empty arrays for it.
"""


# ═══════════════════════════════════════════════════════════════════════════
# 메인 enrichment LLM 호출 (현재 파이프라인에서 사용)
# ═══════════════════════════════════════════════════════════════════════════


def enrich_evidence_graph_batch(
    *,
    enrich_items: List[Dict[str, Any]],
    candidate_nodes: List[Dict[str, Any]],
    candidate_hyperedges: List[Dict[str, Any]],
    model: str,
) -> Dict[str, Any]:
    """단일 LLM 호출: evidence에서 local node 추출 + 그래프 개선 분류.

    하나의 LLM 호출로 다음 3가지를 동시에 수행합니다:
    1. useful 여부 판단 (노이즈/장식/중복 → false)
    2. evidence에서 local node(개념) 추출
    3. 그래프 개선 분류: SUPPORT / REINFORCE / DISCOVER

    Args:
        enrich_items:          evidence block 배치 (evidence_text, candidate IDs 포함)
        candidate_nodes:       VDB에서 검색된 후보 노드 리스트
        candidate_hyperedges:  VDB에서 검색된 후보 하이퍼엣지 리스트
        model:                 LLM 모델명

    Returns:
        dict — LLM 응답 JSON {"items": [...]}
    """
    request: Dict[str, Any] = {
        "model": model,
        "response_format": _enrich_response_format(),
        "messages": [
            {"role": "system", "content": ENRICH_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": _build_enrich_prompt(
                    enrich_items=enrich_items,
                    candidate_nodes=candidate_nodes,
                    candidate_hyperedges=candidate_hyperedges,
                ),
            },
        ],
    }
    if supports_temperature_zero(model):
        request["temperature"] = 0

    return call_llm_json(
        request,
        stage="graph_enrichment",
        context={
            "item_id": ",".join(item["evidence_block_id"] for item in enrich_items),
            "evidence_count": len(enrich_items),
            "candidate_node_count": len(candidate_nodes),
            "candidate_hyperedge_count": len(candidate_hyperedges),
            "model": model,
        },
    )


# ═══════════════════════════════════════════════════════════════════════════
# 레거시 함수 (이전 노트북/ablation 호환용)
# ═══════════════════════════════════════════════════════════════════════════


def extract_evidence_fragment_batch(
    *,
    evidence_items: List[Dict[str, Any]],
    model: str,
) -> Dict[str, Any]:
    request: Dict[str, Any] = {
        "model": model,
        "response_format": _fragment_response_format(),
        "messages": [
            {"role": "system", "content": FRAGMENT_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": _build_fragment_prompt(evidence_items=evidence_items),
            },
        ],
    }
    if supports_temperature_zero(model):
        request["temperature"] = 0

    return call_llm_json(
        request,
        stage="evidence_fragment_extraction",
        context={
            "item_id": ",".join(item["id"] for item in evidence_items),
            "evidence_count": len(evidence_items),
            "model": model,
        },
    )


def compare_fragment_to_graph_batch(
    *,
    comparison_items: List[Dict[str, Any]],
    candidate_nodes: List[Dict[str, Any]],
    candidate_hyperedges: List[Dict[str, Any]],
    model: str,
) -> Dict[str, Any]:
    request: Dict[str, Any] = {
        "model": model,
        "response_format": _comparison_response_format(),
        "messages": [
            {"role": "system", "content": COMPARISON_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": _build_comparison_prompt(
                    comparison_items=comparison_items,
                    candidate_nodes=candidate_nodes,
                    candidate_hyperedges=candidate_hyperedges,
                ),
            },
        ],
    }
    if supports_temperature_zero(model):
        request["temperature"] = 0

    return call_llm_json(
        request,
        stage="semantic_comparison",
        context={
            "item_id": ",".join(item["evidence_block_id"] for item in comparison_items),
            "evidence_count": len(comparison_items),
            "candidate_node_count": len(candidate_nodes),
            "candidate_hyperedge_count": len(candidate_hyperedges),
            "model": model,
        },
    )


def link_evidence_batch(
    *,
    evidence_items: List[Dict[str, Any]],
    candidate_hyperedges: List[Dict[str, Any]],
    candidate_nodes: List[Dict[str, Any]],
    model: str,
) -> Dict[str, Any]:
    """Legacy link-centric call kept for older notebooks/scripts."""

    request: Dict[str, Any] = {
        "model": model,
        "response_format": _legacy_link_response_format(),
        "messages": [
            {"role": "system", "content": LEGACY_LINK_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": _build_legacy_link_prompt(
                    evidence_items=evidence_items,
                    candidate_hyperedges=candidate_hyperedges,
                    candidate_nodes=candidate_nodes,
                ),
            },
        ],
    }
    if supports_temperature_zero(model):
        request["temperature"] = 0

    return call_llm_json(
        request,
        stage="evidence_graph_linking",
        context={
            "item_id": ",".join(item["id"] for item in evidence_items),
            "evidence_count": len(evidence_items),
            "candidate_hyperedge_count": len(candidate_hyperedges),
            "model": model,
        },
    )


# ═══════════════════════════════════════════════════════════════════════════
# 프롬프트 생성 (LLM에 보낼 JSON 페이로드)
# ═══════════════════════════════════════════════════════════════════════════


def _build_enrich_prompt(
    *,
    enrich_items: List[Dict[str, Any]],
    candidate_nodes: List[Dict[str, Any]],
    candidate_hyperedges: List[Dict[str, Any]],
) -> str:
    payload = {
        "task": (
            "For each evidence block below, perform the full enrichment: "
            "(1) decide if useful, (2) extract local nodes from the evidence "
            "text, (3) classify graph improvements as SUPPORT/REINFORCE/DISCOVER. "
            "The candidate_nodes and candidate_hyperedges were retrieved via "
            "embedding search BEFORE this call — they are existing graph knowledge."
        ),
        "rules": [
            "local_nodes must be extracted from evidence_text only, not from graph context.",
            "matched_graph_node_id must reference a candidate_node_ids entry, or be empty.",
            "support/reinforce hyperedge_id must reference a candidate_hyperedge_ids entry.",
            "discovery nodes must reference local node IDs via fragment_node_id.",
            "reuse_node_id must reference a candidate_node_ids entry, or be empty if no match.",
            "Do not copy candidate hyperedge descriptions as discoveries.",
            "Prefer no action over weak or speculative changes.",
        ],
        "allowed_hyperedge_types": sorted(HYPEREDGE_TYPES),
        "enrich_items": enrich_items,
        "candidate_nodes": candidate_nodes,
        "candidate_hyperedges": candidate_hyperedges,
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def _build_fragment_prompt(*, evidence_items: List[Dict[str, Any]]) -> str:
    payload = {
        "task": (
            "For each Evidence Block, build an Evidence Knowledge Fragment: "
            "short reusable nodes and complete semantic facts grounded only in "
            "that evidence. Use local node IDs such as fn_0001 within each "
            "Evidence Block."
        ),
        "rules": [
            "Mark useful=false when the evidence is noise, decorative, duplicate, or too vague.",
            "Nodes must be short reusable concepts/entities, not whole claims.",
            "Facts must be complete natural-language statements grounded by the evidence.",
            "Every fact node_ids list must reference local node IDs from the same fragment.",
            "Prefer fewer high-quality facts over many tiny or speculative facts.",
        ],
        "allowed_hyperedge_types": sorted(HYPEREDGE_TYPES),
        "evidence_items": evidence_items,
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def _build_comparison_prompt(
    *,
    comparison_items: List[Dict[str, Any]],
    candidate_nodes: List[Dict[str, Any]],
    candidate_hyperedges: List[Dict[str, Any]],
) -> str:
    payload = {
        "task": (
            "For each Evidence Knowledge Fragment, decide how it improves the "
            "current graph. Use SUPPORT for evidence that confirms an existing "
            "hyperedge, REINFORCE for additional grounded detail that refines an "
            "existing hyperedge, and DISCOVER for genuinely new facts grounded "
            "by the evidence."
        ),
        "rules": [
            "Use only each item's candidate_hyperedge_ids for support/reinforce hyperedge_id.",
            "Use only each item's candidate_node_ids for reuse_node_id.",
            "If a discovered node is not clearly the same as a candidate node, set reuse_node_id to an empty string.",
            "Every discovery node must reference a fragment_node_id from the fragment.",
            "Do not rebuild the whole graph from evidence.",
            "Prefer no action over weak or speculative graph changes.",
        ],
        "allowed_hyperedge_types": sorted(HYPEREDGE_TYPES),
        "comparison_items": comparison_items,
        "candidate_nodes": candidate_nodes,
        "candidate_hyperedges": candidate_hyperedges,
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def _build_legacy_link_prompt(
    *,
    evidence_items: List[Dict[str, Any]],
    candidate_hyperedges: List[Dict[str, Any]],
    candidate_nodes: List[Dict[str, Any]],
) -> str:
    payload = {
        "task": (
            "For each Evidence Block, decide whether it should support/refine/"
            "visualize/qualify one of its candidate hyperedges. You may also "
            "create a new hyperedge only when the evidence clearly grounds a "
            "relation among existing candidate nodes and no candidate hyperedge "
            "already captures it."
        ),
        "rules": [
            "Use only provided candidate hyperedge IDs for links.",
            "Use only provided existing node IDs for new_hyperedges.",
            "Do not create new nodes or new concepts.",
            "Do not link noise, decorative regions, boilerplate, duplicated content, or weak matches.",
            "If evidence has no clear graph value, output empty links and new_hyperedges for that evidence.",
            "added_claim must be concise and grounded in the evidence.",
        ],
        "evidence_items": evidence_items,
        "candidate_hyperedges": candidate_hyperedges,
        "candidate_nodes": candidate_nodes,
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


# ═══════════════════════════════════════════════════════════════════════════
# OpenAI Structured Output JSON 스키마
# strict=True로 LLM이 정확한 구조의 JSON만 생성하도록 강제합니다.
# ═══════════════════════════════════════════════════════════════════════════


def _enrich_response_format() -> Dict[str, Any]:
    """단일 단계 enrichment용 JSON 스키마.

    LLM 응답 구조:
    {"items": [{evidence_block_id, useful, local_nodes, support, reinforce, discoveries}]}
    """
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "evidence_enrichment_batch",
            "strict": True,
            "schema": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "items": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "properties": {
                                "evidence_block_id": {"type": "string"},
                                "useful": {"type": "boolean"},
                                # Extracted from evidence (provenance: evidence)
                                "local_nodes": {
                                    "type": "array",
                                    "items": {
                                        "type": "object",
                                        "additionalProperties": False,
                                        "properties": {
                                            "local_id": {"type": "string"},
                                            "name": {"type": "string"},
                                            "aliases": {
                                                "type": "array",
                                                "items": {"type": "string"},
                                            },
                                            "description": {"type": "string"},
                                            "matched_graph_node_id": {
                                                "type": "string"
                                            },
                                        },
                                        "required": [
                                            "local_id",
                                            "name",
                                            "aliases",
                                            "description",
                                            "matched_graph_node_id",
                                        ],
                                    },
                                },
                                # Graph improvements (provenance: LLM decision)
                                "support": {
                                    "type": "array",
                                    "items": {
                                        "type": "object",
                                        "additionalProperties": False,
                                        "properties": {
                                            "hyperedge_id": {"type": "string"},
                                            "claim": {"type": "string"},
                                            "confidence": {
                                                "type": "number",
                                                "minimum": 0.0,
                                                "maximum": 1.0,
                                            },
                                        },
                                        "required": [
                                            "hyperedge_id",
                                            "claim",
                                            "confidence",
                                        ],
                                    },
                                },
                                "reinforce": {
                                    "type": "array",
                                    "items": {
                                        "type": "object",
                                        "additionalProperties": False,
                                        "properties": {
                                            "hyperedge_id": {"type": "string"},
                                            "added_claim": {"type": "string"},
                                            "reinforced_description": {
                                                "type": "string"
                                            },
                                            "confidence": {
                                                "type": "number",
                                                "minimum": 0.0,
                                                "maximum": 1.0,
                                            },
                                        },
                                        "required": [
                                            "hyperedge_id",
                                            "added_claim",
                                            "reinforced_description",
                                            "confidence",
                                        ],
                                    },
                                },
                                "discoveries": {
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
                                            "nodes": {
                                                "type": "array",
                                                "items": {
                                                    "type": "object",
                                                    "additionalProperties": False,
                                                    "properties": {
                                                        "fragment_node_id": {
                                                            "type": "string"
                                                        },
                                                        "reuse_node_id": {
                                                            "type": "string"
                                                        },
                                                        "name": {
                                                            "type": "string"
                                                        },
                                                        "aliases": {
                                                            "type": "array",
                                                            "items": {
                                                                "type": "string"
                                                            },
                                                        },
                                                        "description": {
                                                            "type": "string"
                                                        },
                                                        "confidence": {
                                                            "type": "number",
                                                            "minimum": 0.0,
                                                            "maximum": 1.0,
                                                        },
                                                    },
                                                    "required": [
                                                        "fragment_node_id",
                                                        "reuse_node_id",
                                                        "name",
                                                        "aliases",
                                                        "description",
                                                        "confidence",
                                                    ],
                                                },
                                            },
                                            "confidence": {
                                                "type": "number",
                                                "minimum": 0.0,
                                                "maximum": 1.0,
                                            },
                                        },
                                        "required": [
                                            "type",
                                            "description",
                                            "nodes",
                                            "confidence",
                                        ],
                                    },
                                },
                            },
                            "required": [
                                "evidence_block_id",
                                "useful",
                                "local_nodes",
                                "support",
                                "reinforce",
                                "discoveries",
                            ],
                        },
                    }
                },
                "required": ["items"],
            },
        },
    }


def _fragment_response_format() -> Dict[str, Any]:
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "evidence_knowledge_fragment_batch",
            "strict": True,
            "schema": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "items": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "properties": {
                                "evidence_block_id": {"type": "string"},
                                "useful": {"type": "boolean"},
                                "summary": {"type": "string"},
                                "nodes": {
                                    "type": "array",
                                    "items": {
                                        "type": "object",
                                        "additionalProperties": False,
                                        "properties": {
                                            "local_id": {"type": "string"},
                                            "name": {"type": "string"},
                                            "aliases": {
                                                "type": "array",
                                                "items": {"type": "string"},
                                            },
                                            "description": {"type": "string"},
                                            "confidence": {
                                                "type": "number",
                                                "minimum": 0.0,
                                                "maximum": 1.0,
                                            },
                                        },
                                        "required": [
                                            "local_id",
                                            "name",
                                            "aliases",
                                            "description",
                                            "confidence",
                                        ],
                                    },
                                },
                                "facts": {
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
                                            "node_ids": {
                                                "type": "array",
                                                "items": {"type": "string"},
                                            },
                                            "confidence": {
                                                "type": "number",
                                                "minimum": 0.0,
                                                "maximum": 1.0,
                                            },
                                        },
                                        "required": [
                                            "type",
                                            "description",
                                            "node_ids",
                                            "confidence",
                                        ],
                                    },
                                },
                            },
                            "required": [
                                "evidence_block_id",
                                "useful",
                                "summary",
                                "nodes",
                                "facts",
                            ],
                        },
                    }
                },
                "required": ["items"],
            },
        },
    }


def _comparison_response_format() -> Dict[str, Any]:
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "semantic_comparison_patch_batch",
            "strict": True,
            "schema": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "items": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "properties": {
                                "evidence_block_id": {"type": "string"},
                                "support": {
                                    "type": "array",
                                    "items": {
                                        "type": "object",
                                        "additionalProperties": False,
                                        "properties": {
                                            "hyperedge_id": {"type": "string"},
                                            "claim": {"type": "string"},
                                            "confidence": {
                                                "type": "number",
                                                "minimum": 0.0,
                                                "maximum": 1.0,
                                            },
                                        },
                                        "required": [
                                            "hyperedge_id",
                                            "claim",
                                            "confidence",
                                        ],
                                    },
                                },
                                "reinforce": {
                                    "type": "array",
                                    "items": {
                                        "type": "object",
                                        "additionalProperties": False,
                                        "properties": {
                                            "hyperedge_id": {"type": "string"},
                                            "added_claim": {"type": "string"},
                                            "reinforced_description": {
                                                "type": "string"
                                            },
                                            "confidence": {
                                                "type": "number",
                                                "minimum": 0.0,
                                                "maximum": 1.0,
                                            },
                                        },
                                        "required": [
                                            "hyperedge_id",
                                            "added_claim",
                                            "reinforced_description",
                                            "confidence",
                                        ],
                                    },
                                },
                                "discoveries": {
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
                                            "nodes": {
                                                "type": "array",
                                                "items": {
                                                    "type": "object",
                                                    "additionalProperties": False,
                                                    "properties": {
                                                        "fragment_node_id": {
                                                            "type": "string"
                                                        },
                                                        "reuse_node_id": {
                                                            "type": "string"
                                                        },
                                                        "name": {
                                                            "type": "string"
                                                        },
                                                        "aliases": {
                                                            "type": "array",
                                                            "items": {
                                                                "type": "string"
                                                            },
                                                        },
                                                        "description": {
                                                            "type": "string"
                                                        },
                                                        "confidence": {
                                                            "type": "number",
                                                            "minimum": 0.0,
                                                            "maximum": 1.0,
                                                        },
                                                    },
                                                    "required": [
                                                        "fragment_node_id",
                                                        "reuse_node_id",
                                                        "name",
                                                        "aliases",
                                                        "description",
                                                        "confidence",
                                                    ],
                                                },
                                            },
                                            "confidence": {
                                                "type": "number",
                                                "minimum": 0.0,
                                                "maximum": 1.0,
                                            },
                                        },
                                        "required": [
                                            "type",
                                            "description",
                                            "nodes",
                                            "confidence",
                                        ],
                                    },
                                },
                            },
                            "required": [
                                "evidence_block_id",
                                "support",
                                "reinforce",
                                "discoveries",
                            ],
                        },
                    }
                },
                "required": ["items"],
            },
        },
    }


def _legacy_link_response_format() -> Dict[str, Any]:
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "evidence_graph_patch_batch",
            "strict": True,
            "schema": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "items": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "properties": {
                                "evidence_block_id": {"type": "string"},
                                "links": {
                                    "type": "array",
                                    "items": {
                                        "type": "object",
                                        "additionalProperties": False,
                                        "properties": {
                                            "hyperedge_id": {"type": "string"},
                                            "role": {
                                                "type": "string",
                                                "enum": sorted(LINK_ROLES),
                                            },
                                            "added_claim": {"type": "string"},
                                            "confidence": {
                                                "type": "number",
                                                "minimum": 0.0,
                                                "maximum": 1.0,
                                            },
                                        },
                                        "required": [
                                            "hyperedge_id",
                                            "role",
                                            "added_claim",
                                            "confidence",
                                        ],
                                    },
                                },
                                "new_hyperedges": {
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
                                            "nodes": {
                                                "type": "array",
                                                "minItems": 2,
                                                "items": {"type": "string"},
                                            },
                                            "confidence": {
                                                "type": "number",
                                                "minimum": 0.0,
                                                "maximum": 1.0,
                                            },
                                        },
                                        "required": [
                                            "type",
                                            "description",
                                            "nodes",
                                            "confidence",
                                        ],
                                    },
                                },
                            },
                            "required": [
                                "evidence_block_id",
                                "links",
                                "new_hyperedges",
                            ],
                        },
                    }
                },
                "required": ["items"],
            },
        },
    }

"""Semantic HyperGraph 구축에 사용하는 LLM 프롬프트 템플릿.

이 모듈은 LLM(GPT 등)에 보낼 프롬프트를 생성합니다.
LLM은 이 프롬프트를 받아 페이지 텍스트에서 entity(노드)와 relation(하이퍼엣지)를
추출하여 JSON으로 반환합니다.

프롬프트 구조:
    1. SYSTEM_PROMPT:  LLM의 역할 정의 (하이퍼그래프 추출기)
    2. build_extraction_prompt():  페이지별 추출 요청
       - 정적 내용: 추출 규칙, 타입 목록, JSON 스키마 (모두 하드코딩)
       - 동적 내용: page_number, source_id, retrieval_context, text
"""

from __future__ import annotations

from typing import Any, Mapping


# ═══════════════════════════════════════════════════════════════════════════
# System Prompt (정적, 변경 없음)
# ═══════════════════════════════════════════════════════════════════════════

SYSTEM_PROMPT = """\
You construct the Shared Semantic Layer of a dual-layer document understanding system.

Text is the primary source for semantic extraction because the linguistic
representation space most directly encodes meaning through sequential
structure, explicit relations, and discourse organization. Your role is to
build a modality-agnostic semantic scaffold — entities and n-ary relations —
that can later serve as anchors for linking evidence from other
representation spaces (figures, tables, layouts).

Represent important, complete knowledge fragments as hyperedges. A hyperedge
should describe one n-ary relational fact, requirement, rule, condition, or
procedure in natural language and connect every reusable node needed to
understand that fact.

Nodes are reusable participants or anchors, not complete claims. Prefer concise,
human-readable names and avoid over-fragmenting minor details.

Return only valid JSON."""


# ═══════════════════════════════════════════════════════════════════════════
# Extraction Prompt Template (정적 부분은 모두 하드코딩)
# ═══════════════════════════════════════════════════════════════════════════
#
# 동적으로 주입되는 부분:
#   {retrieval_context}   — 이전 페이지에서 검색된 노드/엣지 후보
#   {text}                — 현재 페이지 텍스트

_EXTRACTION_TEMPLATE = """\
Extract a concise Semantic HyperGraph fragment from this page text.

This text comes from the linguistic representation space of the document —
the modality that most directly encodes semantic meaning. Extract entities
and n-ary relations that form a shared semantic scaffold. This scaffold will
later anchor evidence from visual-spatial and tabular-structural
representation spaces, so prefer concepts that are semantically reusable
across modalities.

Divide the text into complete knowledge segments. Each segment becomes a
natural-language hyperedge connecting all participating entities. This
preserves n-ary relations instead of reducing them to binary triples.

Read the full provided text before extracting. Build hyperedges from complete
semantic units rather than isolated sentences or line fragments. Use nearby
context to decide where each semantic unit starts and ends.

Node vs hyperedge boundary:
- Put complete claims, requirements, rules, conditions, procedures, and
  cause-effect statements in the hyperedge description.
- Use nodes only for short reusable participants or anchors inside that
  description: objects, systems, named concepts, actions, properties, values,
  contexts, or states that may appear again elsewhere.
- Do not create a node whose name is just the whole relation with words such as
  requirement, rule, condition, effect, result, relationship, or dependency.
- Bad node: "reactor temperature rise requirement".
- Better hyperedge description: "Continued operation requires the reactor
  temperature to rise during warmup."
- Better nodes: "continued operation", "reactor", "temperature rise", "warmup".

Allowed hyperedge types:
causal | comparative | conditional | definition | evidence | procedural | reference | relation | spatial | temporal

Output JSON schema:
{{
  "hyperedges": [
    {{
      "type": "one allowed hyperedge type",
      "description": "complete knowledge segment",
      "score": 0.0,
      "nodes": [
        {{
          "name": "short entity name",
          "aliases": ["alternate surface form"],
          "description": "short entity description",
          "reuse_node_id": "existing candidate node id, or empty string",
          "score": 0.0
        }}
      ]
    }}
  ]
}}

Rules:
- Use only information grounded in the input text.
- Every hyperedge must connect at least two nodes.
- Prefer fewer, higher-quality hyperedges over many tiny facts.
- Keep node names canonical, short, and reusable across pages.
- If a phrase can stand alone as a full assertion, make it a hyperedge
  description, not a node.
- Put alternate spellings, abbreviations, and code-like variants in aliases.
- If a node is exactly the same reusable entity as one of the provided candidate
  nodes, copy that candidate's node_id into reuse_node_id.
- If no candidate is clearly the same entity, set reuse_node_id to "".
- Do not reuse a candidate for related but different nodes, sibling items,
  part-whole relations, broader/narrower concepts, or different numbered/code
  instances.
- Use hyperedge score in the range 0.0 to 1.0 as the normalized completeness
  score of the semantic unit.
- Use node score in the range 0.0 to 1.0 as the normalized importance or
  extraction certainty of the node.
- Keep descriptions concise, complete, and human-readable.
- If the page contains no useful knowledge, return {{"hyperedges": []}}.

{retrieval_context}

Text:
\"\"\"
{text}
\"\"\""""


# ═══════════════════════════════════════════════════════════════════════════
# Public API
# ═══════════════════════════════════════════════════════════════════════════


def build_extraction_prompt(
    text: str,
    retrieval_context: Mapping[str, Any] | None = None,
) -> str:
    """한 페이지에 대한 하이퍼그래프 추출 프롬프트를 생성합니다.

    정적 내용(추출 규칙, 허용 타입, JSON 스키마)은 템플릿에 하드코딩되어 있고,
    동적 내용(retrieval_context, text)만 주입됩니다.

    Args:
        text:              현재 페이지의 텍스트
        retrieval_context: 이전 페이지에서 추출된 노드/엣지 후보
                           (VDB 검색 결과. 첫 페이지에서는 None)

    Returns:
        str — LLM에 보낼 전체 프롬프트 문자열
    """
    return _EXTRACTION_TEMPLATE.format(
        retrieval_context=_format_retrieval_context(retrieval_context),
        text=text,
    )


# ═══════════════════════════════════════════════════════════════════════════
# Retrieval Context Formatter (동적 부분)
# ═══════════════════════════════════════════════════════════════════════════


def _format_retrieval_context(
    retrieval_context: Mapping[str, Any] | None,
) -> str:
    """retrieval context를 프롬프트에 삽입할 텍스트로 변환합니다.

    이전 페이지에서 VDB 검색으로 가져온 후보 노드(V_c)와 문맥 하이퍼엣지(E_c)를
    LLM이 읽을 수 있는 형식으로 포맷팅합니다.

    retrieval_context가 None이면 "none yet"을 표시합니다 (첫 페이지).

    Args:
        retrieval_context: retrieve() 함수의 반환값:
            {
                "nodes": [
                    {"node_id": "n_001", "name": "GNN", "aliases": [...], "description": "..."},
                    ...
                ],
                "hyperedges": [
                    {
                        "hyperedge_id": "he_001",
                        "description": "GNN uses message passing...",
                        "nodes": [{"name": "GNN"}, {"name": "message passing"}]
                    },
                    ...
                ]
            }

    Returns:
        str — 프롬프트에 삽입할 context 텍스트
    """
    if not retrieval_context:
        return "Existing graph context: none yet."

    nodes = retrieval_context.get("nodes", [])
    hyperedges = retrieval_context.get("hyperedges", [])

    lines = [
        "Existing graph context retrieved from previous pages:",
        "",
        "Candidate nodes for reuse:",
    ]

    # 재사용 가능한 노드 후보 목록
    if nodes:
        for node in nodes:
            aliases = node.get("aliases") or []
            alias_text = f" aliases={aliases}" if aliases else ""
            lines.append(
                f"- {node.get('node_id')}: {node.get('name', '')}{alias_text}; "
                f"{node.get('description', '')}"
            )
    else:
        lines.append("- none")

    # 이미 추출된 하이퍼엣지 후보 목록
    lines.extend(["", "Candidate hyperedges for context:"])
    if hyperedges:
        for edge in hyperedges:
            node_names = ", ".join(
                node.get("name", "") for node in edge.get("nodes", [])
            )
            lines.append(
                f"- {edge.get('hyperedge_id')}: {edge.get('description', '')} "
                f"[nodes: {node_names}]"
            )
    else:
        lines.append("- none")

    return "\n".join(lines)


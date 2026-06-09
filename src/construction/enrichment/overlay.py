"""Enrichment overlay 구축, 검증, 및 enriched graph 출력.

LLM enrichment 결과(SUPPORT/REINFORCE/DISCOVER)를 검증하고,
그래프에 적용할 overlay를 구성합니다.

Overlay 구조:
    {
        "document_id": "...",
        "version": "evidence_centric_v1",
        "edge_groundings": [...],        ← evidence가 확인한 엣지 (링크)
        "edge_reinforcements": [...],    ← evidence가 보강한 엣지
        "node_groundings": [...],        ← evidence와 연결된 노드
        "discovered_nodes": [...],       ← 새로 발견된 노드
        "discovered_hyperedges": [...],  ← 새로 발견된 하이퍼엣지
        "patch_history": [...],          ← 각 evidence의 수락/거부 이력
        "summary": {...}                ← 통계 요약
    }

검증 규칙:
    - SUPPORT/REINFORCE: 후보 하이퍼엣지 ID여야 함 + confidence ≥ 0.65
    - DISCOVER: 후보 노드 ID로 재사용 또는 새 노드 생성 + 최소 2개 노드
    - 표면형 매칭(surface matching)으로 이미 있는 노드 자동 발견
    - 엣지 시그니처 중복 검사로 동일 엣지 중복 생성 방지
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping

from src.construction.hypergraph.models import HYPEREDGE_TYPES, SemanticHyperGraph

from .utils import (
    clean_aliases,
    clean_text,
    edge_dict,
    edge_signature,
    find_surface_node_id,
    index_node_surfaces,
    merge_node_payload,
    next_numeric_id,
    node_dict,
    normalize_score,
    surface_index,
)

# ═══════════════════════════════════════════════════════════════════════════
# 상수
# ═══════════════════════════════════════════════════════════════════════════

OVERLAY_VERSION = "evidence_centric_v1"
# LLM confidence 임계값: 이보다 낮으면 거부
MIN_LLM_CONFIDENCE = 0.65


# ═══════════════════════════════════════════════════════════════════════════
# 메인 함수
# ═══════════════════════════════════════════════════════════════════════════


def build_enrichment_overlay(
    *,
    graph: SemanticHyperGraph,
    fragments: List[Dict[str, Any]],
    contexts: List[Dict[str, Any]],
    patches: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """LLM enrichment 결과를 검증하고 enrichment overlay를 구축합니다.

    각 enrichment patch의 SUPPORT/REINFORCE/DISCOVER를 순회하며:
    - SUPPORT: 후보 엣지 ID 검증 + confidence 검증 → edge_groundings
    - REINFORCE: 후보 엣지 ID 검증 + confidence 검증 → edge_reinforcements
    - DISCOVER: 노드 해석(재사용/표면형 매칭/새 생성) + 엣지 중복 검사

    Args:
        graph:      기존 SemanticHyperGraph
        fragments:  enrichment 결과 (각 evidence의 local_nodes, useful 등)
        contexts:   VDB 검색 결과 (후보 노드/엣지)
        patches:    LLM enrichment 결과 (support/reinforce/discoveries)

    Returns:
        dict — enrichment overlay
    """
    fragment_by_id = {fragment["evidence_block_id"]: fragment for fragment in fragments}
    context_by_id = {context["evidence_block_id"]: context for context in contexts}
    candidate_node_ids_by_evidence = {
        context["evidence_block_id"]: {
            node["id"] for node in context.get("candidate_nodes", [])
        }
        for context in contexts
    }
    candidate_edge_ids_by_evidence = {
        context["evidence_block_id"]: {
            edge["id"] for edge in context.get("candidate_hyperedges", [])
        }
        for context in contexts
    }

    working_nodes = {_node.id: node_dict(_node) for _node in graph.nodes}
    surface_to_node_id = surface_index(working_nodes.values())
    edge_signature_to_id = {
        edge_signature(edge_dict(edge)): edge.id for edge in graph.hyperedges
    }

    overlay = {
        "document_id": graph.document_id,
        "version": OVERLAY_VERSION,
        "edge_groundings": [],
        "edge_reinforcements": [],
        "node_groundings": [],
        "discovered_nodes": [],
        "discovered_hyperedges": [],
        "patch_history": [],
        "summary": {},
    }
    discovered_node_by_id = {}
    discovered_edge_by_id = {}
    next_node_number = next_numeric_id(graph.nodes, "n")
    next_edge_number = next_numeric_id(graph.hyperedges, "h")

    for patch in patches:
        for item in patch.get("items", []):
            evidence_id = clean_text(item.get("evidence_block_id", ""))
            fragment = fragment_by_id.get(evidence_id)
            context = context_by_id.get(evidence_id)
            if fragment is None or context is None:
                continue
            page = fragment["page"]
            candidate_node_ids = candidate_node_ids_by_evidence.get(evidence_id, set())
            candidate_edge_ids = candidate_edge_ids_by_evidence.get(evidence_id, set())
            history = {
                "evidence_block_id": evidence_id,
                "page": page,
                "accepted": {
                    "support": 0,
                    "reinforce": 0,
                    "discover_nodes": 0,
                    "discover_hyperedges": 0,
                },
                "rejected": [],
            }

            # --- SUPPORT: evidence가 기존 하이퍼엣지를 확인 ---
            for support in item.get("support", []):
                edge_id = clean_text(support.get("hyperedge_id", ""))
                claim = clean_text(support.get("claim", ""))
                confidence = normalize_score(support.get("confidence", 0.0))
                if (
                    confidence < MIN_LLM_CONFIDENCE
                    or edge_id not in candidate_edge_ids
                    or not claim
                ):
                    history["rejected"].append(
                        {
                            "action": "SUPPORT",
                            "hyperedge_id": edge_id,
                            "reason": "low_confidence_or_invalid_edge_or_empty_claim",
                        }
                    )
                    continue
                overlay["edge_groundings"].append(
                    {
                        "hyperedge_id": edge_id,
                        "evidence_block_id": evidence_id,
                        "page": page,
                        "role": "supports",
                        "claim": claim,
                        "confidence": confidence,
                    }
                )
                _add_node_groundings_for_edge(
                    overlay=overlay,
                    graph=graph,
                    hyperedge_id=edge_id,
                    evidence_id=evidence_id,
                    page=page,
                    role="supports",
                    claim=claim,
                    confidence=confidence,
                )
                history["accepted"]["support"] += 1

            # --- REINFORCE: evidence가 기존 하이퍼엣지를 보강 ---
            for reinforcement in item.get("reinforce", []):
                edge_id = clean_text(reinforcement.get("hyperedge_id", ""))
                added_claim = clean_text(reinforcement.get("added_claim", ""))
                reinforced_description = clean_text(
                    reinforcement.get("reinforced_description", "")
                )
                confidence = normalize_score(reinforcement.get("confidence", 0.0))
                if (
                    confidence < MIN_LLM_CONFIDENCE
                    or edge_id not in candidate_edge_ids
                    or not added_claim
                ):
                    history["rejected"].append(
                        {
                            "action": "REINFORCE",
                            "hyperedge_id": edge_id,
                            "reason": "low_confidence_or_invalid_edge_or_empty_claim",
                        }
                    )
                    continue
                overlay["edge_reinforcements"].append(
                    {
                        "hyperedge_id": edge_id,
                        "evidence_block_id": evidence_id,
                        "page": page,
                        "added_claim": added_claim,
                        "reinforced_description": reinforced_description,
                        "confidence": confidence,
                    }
                )
                _add_node_groundings_for_edge(
                    overlay=overlay,
                    graph=graph,
                    hyperedge_id=edge_id,
                    evidence_id=evidence_id,
                    page=page,
                    role="reinforces",
                    claim=added_claim,
                    confidence=confidence,
                )
                history["accepted"]["reinforce"] += 1

            # --- DISCOVER: evidence에서 새로운 하이퍼엣지 발견 ---
            # fragment에서 추출된 local node들을 ID로 매핑
            fragment_nodes = {
                node["local_id"]: node for node in fragment.get("nodes", [])
            }
            for discovery in item.get("discoveries", []):
                confidence = normalize_score(discovery.get("confidence", 0.0))
                edge_type = clean_text(discovery.get("type", "relation"))
                description = clean_text(discovery.get("description", ""))
                if (
                    confidence < MIN_LLM_CONFIDENCE
                    or edge_type not in HYPEREDGE_TYPES
                    or not description
                ):
                    history["rejected"].append(
                        {
                            "action": "DISCOVER",
                            "reason": "low_confidence_or_invalid_type_or_empty_description",
                        }
                    )
                    continue

                pending_nodes = []
                invalid_node = False
                for raw_node in discovery.get("nodes", []):
                    fragment_node_id = clean_text(raw_node.get("fragment_node_id", ""))
                    fragment_node = fragment_nodes.get(fragment_node_id)
                    reuse_node_id = clean_text(raw_node.get("reuse_node_id", ""))
                    if reuse_node_id:
                        if reuse_node_id not in candidate_node_ids:
                            invalid_node = True
                            history["rejected"].append(
                                {
                                    "action": "DISCOVER_NODE",
                                    "reuse_node_id": reuse_node_id,
                                    "reason": "reuse_node_id_not_in_candidates",
                                }
                            )
                            break
                        pending_nodes.append(
                            {
                                "kind": "reuse",
                                "node_id": reuse_node_id,
                            }
                        )
                        continue
                    if fragment_node is None:
                        invalid_node = True
                        history["rejected"].append(
                            {
                                "action": "DISCOVER_NODE",
                                "fragment_node_id": fragment_node_id,
                                "reason": "fragment_node_id_not_found",
                            }
                        )
                        break

                    node_payload = _node_payload_from_discovery(
                        raw_node=raw_node,
                        fragment_node=fragment_node,
                        page=page,
                        confidence=confidence,
                    )
                    if not node_payload["name"]:
                        invalid_node = True
                        history["rejected"].append(
                            {
                                "action": "DISCOVER_NODE",
                                "fragment_node_id": fragment_node_id,
                                "reason": "empty_node_name",
                            }
                        )
                        break

                    pending_nodes.append(
                        {
                            "kind": "new_or_surface_match",
                            "payload": node_payload,
                        }
                    )

                if invalid_node or len(pending_nodes) < 2:
                    history["rejected"].append(
                        {
                            "action": "DISCOVER",
                            "reason": "invalid_or_too_few_nodes",
                        }
                    )
                    continue

                resolved_node_ids = []
                new_node_count = 0
                for pending_node in pending_nodes:
                    if pending_node["kind"] == "reuse":
                        node_id = pending_node["node_id"]
                        resolved_node_ids.append(node_id)
                        _add_node_grounding(
                            overlay=overlay,
                            node_id=node_id,
                            evidence_id=evidence_id,
                            page=page,
                            role="discovered_relation_participant",
                            claim=description,
                            confidence=confidence,
                        )
                        continue

                    node_payload = pending_node["payload"]
                    node_id = find_surface_node_id(surface_to_node_id, node_payload)
                    if node_id is None:
                        node_id = f"n_{next_node_number:06d}"
                        next_node_number += 1
                        node_payload["id"] = node_id
                        node_payload["source"] = "evidence_enrichment"
                        node_payload["evidence_refs"] = [
                            {
                                "evidence_block_id": evidence_id,
                                "page": page,
                                "role": "discovers",
                                "confidence": confidence,
                            }
                        ]
                        working_nodes[node_id] = node_payload
                        discovered_node_by_id[node_id] = node_payload
                        index_node_surfaces(surface_to_node_id, node_payload)
                        new_node_count += 1
                    else:
                        merge_node_payload(working_nodes[node_id], node_payload)
                    resolved_node_ids.append(node_id)
                    _add_node_grounding(
                        overlay=overlay,
                        node_id=node_id,
                        evidence_id=evidence_id,
                        page=page,
                        role="discovers",
                        claim=node_payload["description"] or description,
                        confidence=confidence,
                    )

                resolved_node_ids = list(dict.fromkeys(resolved_node_ids))
                if len(resolved_node_ids) < 2:
                    history["rejected"].append(
                        {
                            "action": "DISCOVER",
                            "reason": "too_few_unique_nodes",
                        }
                    )
                    continue

                edge_payload = {
                    "id": "",
                    "type": edge_type,
                    "description": description,
                    "nodes": resolved_node_ids,
                    "pages": [page],
                    "score": confidence,
                }
                sig = edge_signature(edge_payload)
                existing_edge_id = edge_signature_to_id.get(sig)
                if existing_edge_id is not None:
                    overlay["edge_groundings"].append(
                        {
                            "hyperedge_id": existing_edge_id,
                            "evidence_block_id": evidence_id,
                            "page": page,
                            "role": "supports",
                            "claim": description,
                            "confidence": confidence,
                        }
                    )
                    history["accepted"]["support"] += 1
                    continue

                edge_id = f"h_{next_edge_number:06d}"
                next_edge_number += 1
                edge_payload["id"] = edge_id
                edge_payload["source"] = "evidence_enrichment"
                edge_payload["evidence_refs"] = [
                    {
                        "evidence_block_id": evidence_id,
                        "page": page,
                        "role": "discovers",
                        "confidence": confidence,
                    }
                ]
                discovered_edge_by_id[edge_id] = edge_payload
                edge_signature_to_id[sig] = edge_id
                overlay["edge_groundings"].append(
                    {
                        "hyperedge_id": edge_id,
                        "evidence_block_id": evidence_id,
                        "page": page,
                        "role": "discovers",
                        "claim": description,
                        "confidence": confidence,
                    }
                )
                history["accepted"]["discover_nodes"] += new_node_count
                history["accepted"]["discover_hyperedges"] += 1

            overlay["patch_history"].append(history)

    overlay["discovered_nodes"] = list(discovered_node_by_id.values())
    overlay["discovered_hyperedges"] = list(discovered_edge_by_id.values())
    overlay["summary"] = {
        "evidence_record_count": len(fragment_by_id),
        "fragment_count": len([fragment for fragment in fragments if fragment.get("useful")]),
        "compared_evidence_count": len(overlay["patch_history"]),
        "linked_evidence_count": len(
            {
                entry["evidence_block_id"]
                for entry in [
                    *overlay["edge_groundings"],
                    *overlay["edge_reinforcements"],
                ]
            }
        ),
        "edge_grounding_count": len(overlay["edge_groundings"]),
        "edge_reinforcement_count": len(overlay["edge_reinforcements"]),
        "node_grounding_count": len(overlay["node_groundings"]),
        "discovered_node_count": len(overlay["discovered_nodes"]),
        "discovered_hyperedge_count": len(overlay["discovered_hyperedges"]),
    }
    return overlay


def build_enriched_graph_dict(
    *,
    graph: SemanticHyperGraph,
    overlay: Dict[str, Any],
) -> Dict[str, Any]:
    """발견된 노드/하이퍼엣지를 그래프에 병합하고 enrichment 메타데이터를 챨부합니다.

    overlay의 grounding/reinforcement에서 evidence_claims를 수집하여
    각 하이퍼엣지에 차부합니다.
    retrieval/generation 단계에서 참조할 수 있습니다.

    Returns:
        dict — enriched graph dict (semantic_hypergraph.json 구조 + enrichment 매타데이터)
    """
    payload = graph.to_dict()
    payload["nodes"].extend(overlay["discovered_nodes"])
    payload["hyperedges"].extend(overlay["discovered_hyperedges"])

    # Collect evidence claims per hyperedge from overlay
    claims_by_edge = _collect_evidence_claims(overlay)
    for edge in payload["hyperedges"]:
        claims = claims_by_edge.get(edge["id"], [])
        edge["evidence_claims"] = claims
        edge["linked_evidence_block_ids"] = list(
            dict.fromkeys(c["evidence_block_id"] for c in claims)
        )

    payload["enrichment"] = {
        "version": overlay["version"],
        "overlay_artifact": "enrichment_overlay.json",
        **overlay["summary"],
    }
    return payload


def _collect_evidence_claims(
    overlay: Dict[str, Any],
) -> Dict[str, List[Dict[str, Any]]]:
    """Aggregate evidence claims from overlay groundings and reinforcements."""
    claims: Dict[str, List[Dict[str, Any]]] = {}
    for grounding in overlay.get("edge_groundings", []):
        claims.setdefault(grounding["hyperedge_id"], []).append(
            {
                "evidence_block_id": grounding["evidence_block_id"],
                "role": grounding.get("role", "supports"),
                "claim": grounding.get("claim", ""),
                "confidence": grounding.get("confidence", 0.0),
                "page": grounding.get("page", 0),
            }
        )
    for reinforcement in overlay.get("edge_reinforcements", []):
        claims.setdefault(reinforcement["hyperedge_id"], []).append(
            {
                "evidence_block_id": reinforcement["evidence_block_id"],
                "role": "reinforces",
                "claim": reinforcement.get("added_claim", ""),
                "confidence": reinforcement.get("confidence", 0.0),
                "page": reinforcement.get("page", 0),
            }
        )
    return claims


def build_readable_summary(overlay: Dict[str, Any]) -> str:
    """Generate a human-readable Markdown summary of the enrichment overlay."""
    summary = overlay["summary"]
    lines = [
        f"# Enriched HyperGraph: {overlay['document_id']}",
        "",
        "## Summary",
        "",
        f"- Useful Evidence Fragments: {summary['fragment_count']}",
        f"- Compared Evidence Blocks: {summary['compared_evidence_count']}",
        f"- Edge Groundings: {summary['edge_grounding_count']}",
        f"- Edge Reinforcements: {summary['edge_reinforcement_count']}",
        f"- Discovered Nodes: {summary['discovered_node_count']}",
        f"- Discovered Hyperedges: {summary['discovered_hyperedge_count']}",
        "",
    ]

    if overlay["edge_groundings"]:
        lines.extend(["## Edge Groundings", ""])
        for grounding in overlay["edge_groundings"][:50]:
            lines.extend(
                [
                    f"### {grounding['hyperedge_id']} <- {grounding['evidence_block_id']}",
                    "",
                    f"- Role: {grounding['role']}",
                    f"- Page: {grounding['page']}",
                    f"- Confidence: {grounding['confidence']:.2f}",
                    f"- Claim: {grounding['claim']}",
                    "",
                ]
            )

    if overlay["edge_reinforcements"]:
        lines.extend(["## Edge Reinforcements", ""])
        for reinforcement in overlay["edge_reinforcements"][:50]:
            lines.extend(
                [
                    f"### {reinforcement['hyperedge_id']} <- {reinforcement['evidence_block_id']}",
                    "",
                    f"- Page: {reinforcement['page']}",
                    f"- Confidence: {reinforcement['confidence']:.2f}",
                    f"- Added Claim: {reinforcement['added_claim']}",
                    f"- Reinforced Description: {reinforcement['reinforced_description']}",
                    "",
                ]
            )

    if overlay["discovered_hyperedges"]:
        lines.extend(["## Discovered Hyperedges", ""])
        for edge in overlay["discovered_hyperedges"][:50]:
            lines.extend(
                [
                    f"### {edge['id']}",
                    "",
                    f"- Type: {edge['type']}",
                    f"- Pages: {edge.get('pages', [])}",
                    f"- Nodes: {', '.join(edge['nodes'])}",
                    f"- Description: {edge['description']}",
                    "",
                ]
            )

    return "\n".join(lines).rstrip() + "\n"


# ═══════════════════════════════════════════════════════════════════════════
# 내부 헬퍼
# ═══════════════════════════════════════════════════════════════════════════


def _node_payload_from_discovery(
    *,
    raw_node: Mapping[str, Any],
    fragment_node: Mapping[str, Any],
    page: int,
    confidence: float,
) -> Dict[str, Any]:
    """발견된 노드의 페이로드를 구성합니다.

    LLM의 discovery 노드와 fragment의 local node 정보를 합쳐
    그래프에 추가할 노드 데이터를 생성합니다.
    """
    name = clean_text(raw_node.get("name", "")) or clean_text(fragment_node.get("name", ""))
    aliases = clean_aliases(
        [*fragment_node.get("aliases", []), *raw_node.get("aliases", [])],
        name,
    )
    description = clean_text(raw_node.get("description", "")) or clean_text(
        fragment_node.get("description", "")
    )
    return {
        "id": "",
        "name": name,
        "aliases": aliases,
        "description": description,
        "pages": [page],
        "score": max(confidence, normalize_score(fragment_node.get("confidence", 0.0))),
    }


def _add_node_groundings_for_edge(
    *,
    overlay: Dict[str, Any],
    graph: SemanticHyperGraph,
    hyperedge_id: str,
    evidence_id: str,
    page: int,
    role: str,
    claim: str,
    confidence: float,
) -> None:
    edge = graph.get_hyperedge(hyperedge_id)
    if edge is None:
        return
    for node_id in edge.nodes:
        _add_node_grounding(
            overlay=overlay,
            node_id=node_id,
            evidence_id=evidence_id,
            page=page,
            role=role,
            claim=claim,
            confidence=confidence,
        )


def _add_node_grounding(
    *,
    overlay: Dict[str, Any],
    node_id: str,
    evidence_id: str,
    page: int,
    role: str,
    claim: str,
    confidence: float,
) -> None:
    key = (node_id, evidence_id, role, claim)
    existing_keys = {
        (
            entry["node_id"],
            entry["evidence_block_id"],
            entry["role"],
            entry["claim"],
        )
        for entry in overlay["node_groundings"]
    }
    if key in existing_keys:
        return
    overlay["node_groundings"].append(
        {
            "node_id": node_id,
            "evidence_block_id": evidence_id,
            "page": page,
            "role": role,
            "claim": claim,
            "confidence": confidence,
        }
    )

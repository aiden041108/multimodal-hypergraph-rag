"""Three-step hypergraph builder.

Flow:
1. Load page text into a list.
2. For each page, retrieve existing candidate nodes sentence by sentence and prompt the LLM.
3. Parse the LLM answer into graph nodes and hyper-relations.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Iterable, Mapping

from .llm import extract_hypergraph_fragment
from .models import HyperEdge, HyperGraphNode, RelationalHyperGraph
from .prompts import COMPLETION_DELIMITER, RECORD_DELIMITER, TUPLE_DELIMITER
from .source import PageText, load_page_texts


def build_hypergraph_from_parsed_pages(
    parsed_dir: str | Path,
    output_dir: str | Path,
    model: str,
    embedding_model: str | None = None,
) -> Path:
    """Build a graph from parsed page text using the requested three steps."""
    del embedding_model

    parsed_root = Path(parsed_dir)
    document_id = parsed_root.name
    output_root = Path(output_dir) / document_id
    output_root.mkdir(parents=True, exist_ok=True)

    pages = load_page_texts(parsed_root)
    graph = RelationalHyperGraph(document_id=document_id)

    print(
        f"Building HyperGraph: document={document_id}, pages={len(pages)}, model={model}",
        flush=True,
    )

    for page_index, page in enumerate(pages, start=1):
        candidate_nodes = _retrieve_candidate_nodes(page.text, graph)
        print(
            f"[{page_index}/{len(pages)}] {page.source_id}: "
            f"candidates={len(candidate_nodes)}",
            flush=True,
        )
        answer = extract_hypergraph_fragment(
            text=page.text,
            page_number=page.page_number,
            source_id=page.source_id,
            model=model,
            candidate_nodes=candidate_nodes,
        )
        segments = _parse_llm_answer(answer)
        _merge_segments(graph, page, segments, candidate_nodes)

    graph.validate()
    graph_path = output_root / "relational_hypergraph.json"
    graph.save(graph_path)
    print(
        f"Done: nodes={len(graph.nodes)}, hyperedges={len(graph.hyperedges)}",
        flush=True,
    )
    return graph_path


# ---------------------------------------------------------------------------
# Step 1: sentence-by-sentence retrieval
# ---------------------------------------------------------------------------


def _retrieve_candidate_nodes(
    text: str,
    graph: RelationalHyperGraph,
) -> list[dict[str, Any]]:
    if not graph.nodes:
        return []

    candidates: dict[str, dict[str, Any]] = {}
    for unit in _retrieval_units(text):
        for edge, score in _matching_hyperedges(unit, graph):
            for node_id in edge.nodes:
                node = graph.get_node(node_id)
                if node is not None:
                    _add_candidate(
                        candidates,
                        node,
                        source="similar_hyperedge",
                        hyperedge=edge,
                        score=score,
                    )
        for entity in _extract_line_entities(unit):
            for node in _matching_nodes(entity, graph.nodes):
                _add_candidate(
                    candidates,
                    node,
                    source="name_or_alias_match",
                    score=1.0,
                )
    return sorted(
        candidates.values(),
        key=lambda item: (-float(item.get("candidate_score", 0.0)), item.get("name", "")),
    )


def _retrieval_units(text: str) -> list[str]:
    units: list[str] = []
    for line in _text_lines(text):
        pieces = re.split(r"(?<=[.!?])\s+", line)
        units.extend(piece.strip() for piece in pieces if len(piece.strip()) > 2)
    return units


def _text_lines(text: str) -> list[str]:
    return [line.strip() for line in text.splitlines() if len(line.strip()) > 2]


def _extract_line_entities(line: str) -> list[str]:
    try:
        from src.tools.retrieval import extract_query_entities

        entities = [
            str(item.get("entity", "")).strip()
            for item in extract_query_entities(line)
            if str(item.get("entity", "")).strip()
        ]
        if entities:
            return entities
    except Exception:
        pass
    return _fallback_entities(line)


def _fallback_entities(line: str) -> list[str]:
    candidates = re.findall(r"[A-Za-z][A-Za-z0-9_/-]*(?:\s+[A-Za-z][A-Za-z0-9_/-]*){0,4}", line)
    return [item.strip() for item in candidates if len(item.strip()) > 2]


def _matching_nodes(entity: str, nodes: Iterable[HyperGraphNode]) -> list[HyperGraphNode]:
    entity_key = _norm(entity)
    if not entity_key:
        return []
    matches = []
    for node in nodes:
        names = [node.name, *node.aliases]
        for name in names:
            name_key = _norm(name)
            if not name_key:
                continue
            if entity_key == name_key or _contains_match(entity_key, name_key):
                matches.append(node)
                break
    return matches


def _contains_match(left: str, right: str) -> bool:
    if min(len(left), len(right)) < 4:
        return False
    return left in right or right in left


def _matching_hyperedges(
    text: str,
    graph: RelationalHyperGraph,
    *,
    limit: int = 3,
    min_score: float = 0.16,
) -> list[tuple[HyperEdge, float]]:
    text_tokens = _retrieval_token_set(text)
    if not text_tokens:
        return []
    scored = []
    for edge in graph.hyperedges:
        edge_tokens = _retrieval_token_set(edge.description)
        if not edge_tokens:
            continue
        overlap = text_tokens & edge_tokens
        if not overlap:
            continue
        score = len(overlap) / max(len(text_tokens | edge_tokens), 1)
        if score >= min_score:
            scored.append((edge, score))
    return sorted(scored, key=lambda item: (-item[1], item[0].id))[:limit]


def _retrieval_token_set(text: str) -> set[str]:
    split_camel = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)
    tokens = re.findall(r"[a-z0-9]+", split_camel.casefold())
    return {
        token
        for token in tokens
        if len(token) > 2 and token not in _RETRIEVAL_STOPWORDS
    }


_RETRIEVAL_STOPWORDS = {
    "the",
    "and",
    "are",
    "for",
    "with",
    "that",
    "this",
    "from",
    "into",
    "only",
    "more",
    "than",
    "between",
    "among",
    "where",
    "when",
    "then",
    "thereby",
    "through",
    "based",
    "existing",
    "previous",
    "standard",
}


def _add_candidate(
    candidates: dict[str, dict[str, Any]],
    node: HyperGraphNode,
    *,
    source: str,
    score: float,
    hyperedge: HyperEdge | None = None,
) -> None:
    payload = candidates.setdefault(node.id, _node_payload(node))
    payload["candidate_score"] = max(float(payload.get("candidate_score", 0.0)), score)
    sources = payload.setdefault("candidate_sources", [])
    if source not in sources:
        sources.append(source)
    if hyperedge is not None:
        matched = payload.setdefault("matched_hyperedges", [])
        if not any(item.get("id") == hyperedge.id for item in matched):
            matched.append(
                {
                    "id": hyperedge.id,
                    "description": hyperedge.description,
                    "score": round(score, 4),
                }
            )


def _node_payload(node: HyperGraphNode) -> dict[str, Any]:
    return {
        "node_id": node.id,
        "name": node.name,
        "entity_type": node.entity_type,
        "aliases": node.aliases,
        "description": node.description,
        "candidate_score": 0.0,
        "candidate_sources": [],
        "matched_hyperedges": [],
    }


# ---------------------------------------------------------------------------
# Step 3: LLM answer -> graph
# ---------------------------------------------------------------------------


def _parse_llm_answer(answer: str) -> list[dict[str, Any]]:
    clean_answer = answer.split(COMPLETION_DELIMITER, 1)[0]
    raw_records = _split_records(clean_answer)

    segments: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    for raw_record in raw_records:
        fields = _record_fields(raw_record)
        if not fields:
            continue
        record_type = fields[0].casefold()
        if record_type == "hyper-relation" and len(fields) >= 3:
            current = {
                "description": fields[1],
                "score": _normalize_score(fields[2], scale=10.0),
                "entities": [],
            }
            segments.append(current)
        elif record_type == "entity" and len(fields) >= 5 and current is not None:
            current["entities"].append(
                {
                    "name": fields[1],
                    "entity_type": fields[2],
                    "description": fields[3],
                    "score": _normalize_score(fields[4], scale=100.0),
                    "aliases": _parse_aliases(fields[5] if len(fields) > 5 else ""),
                }
            )
        elif record_type == "entity-ref" and len(fields) >= 2 and current is not None:
            current["entities"].append(
                {
                    "name": fields[1],
                    "entity_type": "",
                    "description": "",
                    "score": 0.0,
                    "aliases": _parse_aliases(fields[2] if len(fields) > 2 else ""),
                    "is_reference": True,
                }
            )
    return segments


def _split_records(answer: str) -> list[str]:
    parts = re.split(rf"\s*(?:\*\*)?{re.escape(RECORD_DELIMITER)}(?:\*\*)?\s*", answer)
    records = [part.strip() for part in parts if part.strip()]
    if len(records) > 1:
        return records
    return re.findall(r"\([^()]*\)", answer)


def _record_fields(record: str) -> list[str]:
    text = record.strip().strip(",")
    if text.startswith("(") and text.endswith(")"):
        text = text[1:-1]
    fields = [field.strip().strip('"').strip("'") for field in text.split(TUPLE_DELIMITER)]
    return [field for field in fields if field]


def _merge_segments(
    graph: RelationalHyperGraph,
    page: PageText,
    segments: list[dict[str, Any]],
    candidate_nodes: list[Mapping[str, Any]],
) -> None:
    for segment in segments:
        node_ids = []
        seen = set()
        for entity in segment.get("entities", []):
            node = _merge_entity(graph, entity, candidate_nodes)
            if node.id not in seen:
                node_ids.append(node.id)
                seen.add(node.id)
        for node in _referenced_existing_nodes(graph, _clean(segment.get("description", ""))):
            if node.id not in seen:
                node_ids.append(node.id)
                seen.add(node.id)
        if len(node_ids) < 2:
            continue
        _merge_hyperedge(graph, page, segment, node_ids)


def _merge_entity(
    graph: RelationalHyperGraph,
    entity: Mapping[str, Any],
    candidate_nodes: list[Mapping[str, Any]],
) -> HyperGraphNode:
    name = _clean(entity.get("name", ""))
    if not name:
        raise ValueError("Entity name must not be empty.")

    score = float(entity.get("score", 0.0))
    aliases = _clean_aliases(entity.get("aliases", []), name)
    existing = _find_existing_node(graph, name, aliases, candidate_nodes)
    if existing is None:
        entity_type = _clean(entity.get("entity_type", ""))
        if entity.get("is_reference") and not entity_type:
            entity_type = "Entity"
        node = HyperGraphNode(
            id=_next_node_id(graph),
            name=name,
            entity_type=entity_type,
            aliases=aliases,
            description=_clean(entity.get("description", "")),
            score=score,
        )
        graph.add_node(node)
        return node

    if not existing.entity_type:
        existing.entity_type = _clean(entity.get("entity_type", ""))
    if aliases:
        existing.aliases = _merge_aliases(existing.aliases, aliases, existing.name)
    description = _clean(entity.get("description", ""))
    if description and (not existing.description or score > existing.score):
        existing.description = description
    existing.score = max(existing.score, score)
    return existing


def _referenced_existing_nodes(
    graph: RelationalHyperGraph,
    description: str,
) -> list[HyperGraphNode]:
    if not description:
        return []
    description_key = _norm(description)
    description_tokens = _reference_token_list(description)
    matches = []
    for node in graph.nodes:
        if _description_mentions_node(description_key, description_tokens, node):
            matches.append(node)
    return matches


def _description_mentions_node(
    description_key: str,
    description_tokens: list[str],
    node: HyperGraphNode,
) -> bool:
    name_key = _norm(node.name)
    if len(name_key) >= 4 and name_key in description_key:
        return True
    for alias in node.aliases:
        alias_key = _norm(alias)
        if _is_specific_alias(alias) and alias_key in description_key:
            return True
    name_tokens = _reference_token_list(node.name)
    if len(name_tokens) >= 2 and any(len(token) >= 4 for token in name_tokens):
        return _tokens_match_in_order(name_tokens, description_tokens)
    return False


def _reference_token_list(value: str) -> list[str]:
    split_camel = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", value)
    words = re.findall(r"[a-z0-9]+", split_camel.casefold())
    return [word for word in words if len(word) > 1]


def _is_specific_alias(value: str) -> bool:
    alias_key = _norm(value)
    if not alias_key:
        return False
    if alias_key in {
        "graph",
        "method",
        "methods",
        "model",
        "models",
        "approach",
        "approaches",
        "relation",
        "relations",
        "entity",
        "entities",
        "task",
        "tasks",
        "text",
        "data",
        "system",
        "systems",
        "process",
        "value",
        "values",
    }:
        return False
    return len(alias_key) >= 6 or len(_reference_token_list(value)) >= 2


def _tokens_match_in_order(
    needle: list[str],
    haystack: list[str],
    *,
    max_gap: int = 2,
) -> bool:
    if not needle:
        return False
    start_positions = [
        index for index, token in enumerate(haystack) if token == needle[0]
    ]
    for start in start_positions:
        cursor = start
        matched = True
        for token in needle[1:]:
            window_end = min(len(haystack), cursor + max_gap + 2)
            try:
                offset = haystack[cursor + 1 : window_end].index(token)
            except ValueError:
                matched = False
                break
            cursor = cursor + 1 + offset
        if matched:
            return True
    return False


def _find_existing_node(
    graph: RelationalHyperGraph,
    name: str,
    aliases: list[str],
    candidate_nodes: list[Mapping[str, Any]],
) -> HyperGraphNode | None:
    keys = _entity_keys(name, aliases)
    candidate_ids = {
        str(item.get("node_id") or item.get("id"))
        for item in candidate_nodes
        if keys & _candidate_entity_keys(item)
    }
    for node_id in candidate_ids:
        node = graph.get_node(node_id)
        if node is not None:
            return node
    for node in graph.nodes:
        if keys & _entity_keys(node.name, node.aliases):
            return node
    return None


def _candidate_entity_keys(candidate: Mapping[str, Any]) -> set[str]:
    return _entity_keys(
        str(candidate.get("name", "")),
        [str(alias) for alias in candidate.get("aliases") or []],
    )


def _entity_keys(name: str, aliases: Iterable[str]) -> set[str]:
    return {
        key
        for key in [_norm(name), *[_norm(alias) for alias in aliases]]
        if key
    }


def _merge_hyperedge(
    graph: RelationalHyperGraph,
    page: PageText,
    segment: Mapping[str, Any],
    node_ids: list[str],
) -> None:
    description = _clean(segment.get("description", ""))
    if not description:
        return
    existing = _find_existing_hyperedge(graph, description, node_ids)
    source = page.source_location
    score = float(segment.get("score", 0.0))
    if existing is None:
        graph.add_hyperedge(
            HyperEdge(
                id=_next_hyperedge_id(graph),
                type="relation",
                description=description,
                nodes=node_ids,
                pages=[page.page_number],
                source=[source],
                score=score,
            )
        )
        return

    if page.page_number not in existing.pages:
        existing.pages.append(page.page_number)
        existing.pages.sort()
    if source not in existing.source:
        existing.source.append(source)
    existing.score = max(existing.score, score)


def _find_existing_hyperedge(
    graph: RelationalHyperGraph,
    description: str,
    node_ids: list[str],
) -> HyperEdge | None:
    desc_key = _norm(description)
    node_set = set(node_ids)
    for edge in graph.hyperedges:
        if _norm(edge.description) == desc_key and set(edge.nodes) == node_set:
            return edge
    return None


def _next_node_id(graph: RelationalHyperGraph) -> str:
    return f"n_{len(graph.nodes) + 1:06d}"


def _next_hyperedge_id(graph: RelationalHyperGraph) -> str:
    return f"h_{len(graph.hyperedges) + 1:06d}"


def _normalize_score(value: Any, *, scale: float) -> float:
    try:
        score = float(value)
    except (TypeError, ValueError):
        return 0.0
    return max(0.0, min(score / scale, 1.0))


def _parse_aliases(value: Any) -> list[str]:
    if isinstance(value, list):
        return [_clean(item) for item in value if _clean(item)]
    text = _clean(value)
    if not text:
        return []
    return [
        _clean(item)
        for item in re.split(r"\s*(?:;|,|\|)\s*", text)
        if _clean(item)
    ]


def _clean_aliases(values: Iterable[Any], name: str) -> list[str]:
    aliases = []
    seen = {_norm(name)}
    for value in values:
        alias = _clean(value)
        key = _norm(alias)
        if alias and key not in seen:
            aliases.append(alias)
            seen.add(key)
    return aliases


def _merge_aliases(existing: list[str], incoming: list[str], name: str) -> list[str]:
    return _clean_aliases([*existing, *incoming], name)


def _clean(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value)).strip()


def _norm(value: str) -> str:
    return _clean(value).casefold()

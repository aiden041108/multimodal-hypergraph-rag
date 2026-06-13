"""Build visual Evidence Blocks and link them into a Relational HyperGraph.

Stage 3 preserves only non-linguistic artifacts (`picture`, `table`, `formula`,
`code`). Text-like crops are skipped because Stage 2 already extracts the
document's linguistic content into the Relational HyperGraph.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional

from src.construction._logging import RunReport
from src.construction.hypergraph.models import (
    HyperEdge,
    HyperGraphNode,
    RelationalHyperGraph,
)

from .models import EVIDENCE_TYPES, EvidenceBlock, EvidenceBlockCollection
from .vlm import build_search_text, interpret_visual_evidence

VLM_INCLUDED_TYPES = EVIDENCE_TYPES


@dataclass(frozen=True)
class _PageRef:
    pdf: str
    page: int

    @property
    def source_key(self) -> str:
        return f"{self.pdf}:p{self.page}" if self.pdf else f"p{self.page}"

    def to_dict(self) -> dict[str, Any]:
        return {"pdf": self.pdf, "page": self.page}


@dataclass(frozen=True)
class _ResolvedPage:
    ref: _PageRef
    page_dir: Path
    global_page_number: int

    @property
    def global_page_id(self) -> str:
        return f"page_{self.global_page_number:04d}"

    @property
    def page_image_path(self) -> Path:
        return self.page_dir / f"{self.page_dir.name}.png"


def build_evidence_blocks_from_parsed_pages(
    parsed_dir: str | Path,
    output_dir: str | Path,
    *,
    hypergraph_path: str | Path | None = None,
    vlm_model: str,
    embedding_model: str | None = None,
) -> Path:
    """Build visual/structural Evidence Blocks and a linked graph.

    Args:
        parsed_dir: Parsed page directory (`data/parsed_pages/<document_id>`).
        output_dir: Evidence output root (`data/evidence_blocks`).
        hypergraph_path: Stage 2 `relational_hypergraph.json`. If omitted,
            inferred from the parsed directory's sibling `data/hypergraphs`.
        vlm_model: Vision-capable model for relational projection.
        embedding_model: Deprecated; accepted for CLI/API compatibility.

    Returns:
        Path to `evidence_blocks.json`.
    """
    parsed_root = Path(parsed_dir)
    document_id = parsed_root.name
    output_root = Path(output_dir) / document_id
    report = RunReport(output_root, "Evidence Construction + Graph Linking")

    if not vlm_model:
        error = ValueError("vlm_model is required for evidence construction.")
        report.error(
            stage="evidence_setup",
            item_id=document_id,
            error=error,
            handled=False,
        )
        report.write_summary()
        raise error

    graph_path = Path(hypergraph_path) if hypergraph_path else _default_hypergraph_path(parsed_root)
    if not graph_path.exists():
        error = FileNotFoundError(f"Relational HyperGraph not found: {graph_path}")
        report.error(
            stage="evidence_setup",
            item_id=document_id,
            error=error,
            handled=False,
        )
        report.write_summary()
        raise error

    graph = RelationalHyperGraph.load(graph_path)
    del embedding_model
    collection = EvidenceBlockCollection(document_id=document_id)
    discovered_edges: list[HyperEdge] = []
    next_block_number = 1
    next_edge_number = _initial_hyperedge_number(graph)

    pages = _iter_resolved_pages(parsed_root)
    print(
        f"Building Evidence Blocks + linked graph: document={document_id}, "
        f"pages={len(pages)}, vlm_model={vlm_model}",
        flush=True,
    )

    for page_index, page in enumerate(pages, start=1):
        page_label = _page_label(page)
        try:
            result = _process_page(
                page=page,
                graph=graph,
                start_block_number=next_block_number,
                start_edge_number=next_edge_number,
                vlm_model=vlm_model,
                report=report,
            )
        except Exception as error:
            print(
                f"[{page_index}/{len(pages)}] {page_label}: failed; page skipped",
                flush=True,
            )
            report.error(
                stage="evidence_page",
                item_id=page_label,
                error=error,
                handled=True,
            )
            continue

        collection.blocks.extend(result["blocks"])
        discovered_edges.extend(result["edges"])
        next_block_number = int(result["next_block_number"])
        next_edge_number = int(result["next_edge_number"])
        print(
            f"[{page_index}/{len(pages)}] {page_label}: "
            f"{len(result['blocks'])} evidence blocks, {len(result['edges'])} linked edges",
            flush=True,
        )
        report.success(
            stage="evidence_page",
            item_id=page_label,
            message="Page evidence linked.",
            evidence_blocks=len(result["blocks"]),
            linked_edges=len(result["edges"]),
        )

    for edge in discovered_edges:
        graph.add_hyperedge(edge)

    _validate_and_write_outputs(
        graph=graph,
        collection=collection,
        output_root=output_root,
        document_id=document_id,
        report=report,
    )
    print(
        f"Done: evidence_blocks={len(collection.blocks)}, "
        f"linked_edges={len(discovered_edges)}",
        flush=True,
    )
    report.write_summary()
    return output_root / "evidence_blocks.json"


def _process_page(
    *,
    page: _ResolvedPage,
    graph: RelationalHyperGraph,
    start_block_number: int,
    start_edge_number: int,
    vlm_model: str,
    report: RunReport,
) -> dict[str, Any]:
    page_dir = page.page_dir
    page_number = page.global_page_number
    page_id = page.global_page_id
    page_image_path = page.page_image_path

    dla_path = page_dir / "crops" / "dla.json"
    if not dla_path.exists():
        raise FileNotFoundError(f"Missing DLA payload: {dla_path}")

    payload = _read_json(dla_path)
    dla = payload["dla"]
    page_edges = _edges_for_page(graph, page_number)
    candidate_nodes = _nodes_for_edges(graph, page_edges)
    candidate_node_dicts = [_node_dict(node) for node in candidate_nodes]
    candidate_edge_dicts = [_edge_dict(edge) for edge in page_edges]

    blocks: list[EvidenceBlock] = []
    edges: list[HyperEdge] = []
    next_block_number = start_block_number
    next_edge_number = start_edge_number
    reserved_edge_ids = {edge.id for edge in graph.hyperedges}

    for local_index, crop in enumerate(_sorted_crops(payload.get("crop_pngs", []))):
        source_ref = crop.get("source_path", "")
        item, item_kind = _resolve_source(dla, source_ref)
        dla_label = (crop.get("label", "") or "").strip().lower() or item_kind

        if dla_label not in VLM_INCLUDED_TYPES:
            continue

        crop_path = _resolve_crop_path(page_dir, crop.get("path", ""))
        if crop_path is None:
            report.warning(
                stage="evidence_crop",
                item_id=f"{page_id}:crop_{local_index}",
                message="Missing crop image path; skipping.",
                page_id=page_id,
                source_ref=source_ref,
            )
            continue

        block_id = f"eb_{next_block_number:06d}"
        try:
            vlm_result = interpret_visual_evidence(
                crop_path=crop_path,
                page_image_path=page_image_path,
                candidate_nodes=candidate_node_dicts,
                candidate_edges=candidate_edge_dicts,
                dla_label=dla_label,
                model=vlm_model,
                source_ref=source_ref,
            )
        except Exception as error:
            report.error(
                stage="evidence_vlm",
                item_id=block_id,
                error=error,
                handled=True,
                page_id=page_id,
                crop_path=str(crop_path),
                source_ref=source_ref,
            )
            continue

        if vlm_result.get("skip"):
            report.success(
                stage="evidence_vlm",
                item_id=block_id,
                message="VLM marked crop as decorative or non-evidence.",
                page_id=page_id,
                crop_path=str(crop_path),
            )
            continue

        crop_source = _crop_source(page.ref, crop, local_index)
        block = EvidenceBlock(
            id=block_id,
            type=dla_label,
            source=page.ref.source_key,
            page=page_number,
            crop_path=str(crop_path),
            bbox=_bbox(crop.get("bbox")),
            text=build_search_text(vlm_result),
            vlm_metadata=vlm_result,
        )
        next_block_number += 1

        for edge_payload in vlm_result.get("hyperedges", []) or []:
            node_ids = _resolve_existing_nodes(
                edge_payload.get("node_ids", []),
                candidate_nodes,
            )
            if not node_ids:
                report.warning(
                    stage="evidence_link",
                    item_id=block_id,
                    message="Skipped VLM hyperedge with no valid candidate nodes.",
                    page_id=page_id,
                    crop_path=str(crop_path),
                    node_ids=edge_payload.get("node_ids", []),
                )
                continue

            edge_id, next_edge_number = _next_available_hyperedge_id(
                reserved_edge_ids,
                next_edge_number,
            )
            reserved_edge_ids.add(edge_id)
            edge = HyperEdge(
                id=edge_id,
                type=dla_label,
                description=_clean_text(edge_payload.get("description", "")),
                nodes=node_ids,
                pages=[page_number],
                source=[crop_source],
                evidence_id=block_id,
                score=_normalize_score(edge_payload.get("score", 0.0)),
            )
            try:
                edge.validate()
            except Exception as error:
                report.warning(
                    stage="evidence_link",
                    item_id=block_id,
                    message="Skipped invalid VLM hyperedge.",
                    page_id=page_id,
                    error=str(error),
                )
                continue
            edges.append(edge)
            block.linked_hyperedge_ids.append(edge.id)
            block.linked_node_ids = _unique([*block.linked_node_ids, *node_ids])

        blocks.append(block)
        report.success(
            stage="evidence_vlm",
            item_id=block_id,
            message="VLM relational projection generated.",
            page_id=page_id,
            crop_path=str(crop_path),
            linked_edges=len(block.linked_hyperedge_ids),
            linked_nodes=len(block.linked_node_ids),
        )

    return {
        "blocks": blocks,
        "edges": edges,
        "next_block_number": next_block_number,
        "next_edge_number": next_edge_number,
    }


def _validate_and_write_outputs(
    *,
    graph: RelationalHyperGraph,
    collection: EvidenceBlockCollection,
    output_root: Path,
    document_id: str,
    report: RunReport,
) -> None:
    try:
        collection.validate()
        graph.validate()
    except Exception as error:
        report.error(
            stage="evidence_validation",
            item_id=document_id,
            error=error,
            handled=False,
            evidence_blocks=len(collection.blocks),
            hyperedges=len(graph.hyperedges),
        )
        report.write_summary()
        raise

    collection.save(output_root / "evidence_blocks.json")
    _write_text(collection.to_readable_markdown(), output_root / "readable_evidence_blocks.md")
    graph.save(output_root / "linked_relational_hypergraph.json")
    _write_json(graph.to_bipartite_dict(), output_root / "linked_bipartite_hypergraph.json")
    _write_text(graph.to_readable_markdown(), output_root / "readable_linked_hypergraph.md")


def _default_hypergraph_path(parsed_root: Path) -> Path:
    data_root = parsed_root.parent.parent
    return data_root / "hypergraphs" / parsed_root.name / "relational_hypergraph.json"


def _edges_for_page(
    graph: RelationalHyperGraph,
    page_number: int,
) -> list[HyperEdge]:
    return [edge for edge in graph.hyperedges if page_number in set(edge.pages)]


def _nodes_for_edges(
    graph: RelationalHyperGraph,
    page_edges: list[HyperEdge],
) -> list[HyperGraphNode]:
    node_by_id = {node.id: node for node in graph.nodes}
    nodes: list[HyperGraphNode] = []
    seen: set[str] = set()
    for edge in page_edges:
        for node_id in edge.nodes:
            if node_id in seen:
                continue
            node = node_by_id.get(node_id)
            if node is None:
                continue
            nodes.append(node)
            seen.add(node_id)
    return nodes


def _resolve_existing_nodes(
    raw_node_ids: Any,
    candidate_nodes: list[HyperGraphNode],
) -> list[str]:
    if not isinstance(raw_node_ids, list):
        return []
    candidate_ids = {node.id for node in candidate_nodes}
    valid = []
    seen = set()
    for raw_node_id in raw_node_ids:
        node_id = str(raw_node_id).strip()
        if node_id in candidate_ids and node_id not in seen:
            valid.append(node_id)
            seen.add(node_id)
    return valid


def _initial_hyperedge_number(graph: RelationalHyperGraph) -> int:
    numbers = []
    for edge in graph.hyperedges:
        match = re.fullmatch(r"h_(\d+)", edge.id)
        if match:
            numbers.append(int(match.group(1)))
    if numbers:
        return max(numbers) + 1
    return len(graph.hyperedges) + 1


def _next_available_hyperedge_id(
    reserved_edge_ids: set[str],
    start_number: int,
) -> tuple[str, int]:
    number = start_number
    while True:
        edge_id = f"h_{number:06d}"
        number += 1
        if edge_id not in reserved_edge_ids:
            return edge_id, number


def _node_dict(node: HyperGraphNode) -> dict[str, Any]:
    return {
        "id": node.id,
        "name": node.name,
        "entity_type": node.entity_type,
        "aliases": node.aliases,
        "description": node.description,
        "score": node.score,
    }


def _edge_dict(edge: HyperEdge) -> dict[str, Any]:
    return {
        "id": edge.id,
        "type": edge.type,
        "description": edge.description,
        "nodes": edge.nodes,
        "pages": edge.pages,
        "source": edge.source,
        "evidence_id": edge.evidence_id,
        "score": edge.score,
    }


def _iter_resolved_pages(parsed_root: Path) -> list[_ResolvedPage]:
    if not parsed_root.exists():
        raise FileNotFoundError(f"Parsed directory not found: {parsed_root}")
    page_dirs = _iter_page_dirs(parsed_root)
    if not page_dirs:
        raise ValueError(f"No page_* directories found under: {parsed_root}")

    manifest_order = _manifest_order(parsed_root)
    pages: list[_ResolvedPage] = []
    for index, page_dir in enumerate(page_dirs, start=1):
        metadata = _read_page_source_metadata(page_dir)
        local_page = _page_number_from_dir(page_dir)
        ref = _page_ref(metadata, page_dir, local_page)
        global_page = _global_page_number(
            metadata,
            manifest_order.get((ref.pdf, ref.page), index),
        )
        pages.append(
            _ResolvedPage(
                ref=ref,
                page_dir=page_dir,
                global_page_number=global_page,
            )
        )
    return sorted(pages, key=lambda page: (page.global_page_number, str(page.page_dir)))


def _iter_page_dirs(parsed_root: Path) -> list[Path]:
    direct = [path for path in parsed_root.glob("page_*") if path.is_dir()]
    if direct:
        return sorted(direct, key=lambda path: (_page_number_from_dir(path), str(path)))
    return [
        page_dir
        for source_dir in sorted(parsed_root.iterdir())
        if source_dir.is_dir()
        and source_dir.name != "_sources"
        and not source_dir.name.startswith(".")
        for page_dir in source_dir.glob("page_*")
        if page_dir.is_dir()
    ]


def _manifest_order(parsed_root: Path) -> dict[tuple[str, int], int]:
    manifest_path = parsed_root / "manifest.json"
    if not manifest_path.exists():
        return {}
    try:
        manifest = _read_json(manifest_path)
    except Exception:
        return {}
    order: dict[tuple[str, int], int] = {}
    for index, item in enumerate(manifest.get("pages", []) or [], start=1):
        if not isinstance(item, Mapping):
            continue
        ref = _page_ref(item, parsed_root, index)
        order[(ref.pdf, ref.page)] = int(item.get("global_page_number", index))
    return order


def _read_page_source_metadata(page_dir: Path) -> dict[str, Any]:
    source_path = page_dir / "source.json"
    if not source_path.exists():
        return {}
    return _read_json(source_path)


def _page_ref(
    metadata: Mapping[str, Any],
    page_dir: Path,
    fallback_page: int,
) -> _PageRef:
    pdf = str(
        metadata.get("pdf")
        or metadata.get("source_pdf_name")
        or Path(str(metadata.get("source_pdf", ""))).name
        or page_dir.parent.name
    ).strip()
    page_value = (
        metadata.get("page")
        or metadata.get("source_page")
        or metadata.get("source_page_number")
        or fallback_page
    )
    return _PageRef(pdf=pdf, page=int(page_value))


def _global_page_number(metadata: Mapping[str, Any], fallback: int) -> int:
    value = metadata.get("global_page_number")
    if value is None:
        return fallback
    try:
        return int(value)
    except (TypeError, ValueError):
        return fallback


def _page_number_from_dir(page_dir: Path) -> int:
    match = re.fullmatch(r"page_(\d+)", page_dir.name)
    if match is None:
        raise ValueError(f"Invalid page directory name: {page_dir.name}")
    return int(match.group(1))


def _sorted_crops(crops: Iterable[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    return sorted(crops, key=lambda item: int(item.get("index", 0)))


def _crop_source(
    page_ref: _PageRef,
    crop: Mapping[str, Any],
    local_index: int,
) -> dict[str, Any]:
    source = page_ref.to_dict()
    source["crop"] = _crop_number(crop, local_index)
    return source


def _crop_number(crop: Mapping[str, Any], local_index: int) -> int:
    try:
        return int(crop["index"])
    except (KeyError, TypeError, ValueError):
        pass
    match = re.search(r"crop_(\d+)", str(crop.get("path", "")))
    if match is not None:
        return int(match.group(1))
    try:
        return int(local_index)
    except (TypeError, ValueError):
        return 0


def _resolve_crop_path(page_dir: Path, raw_path: str) -> Optional[Path]:
    if not raw_path:
        return None
    path = Path(raw_path)
    if path.is_absolute():
        return path
    return page_dir / "crops" / path.name


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _page_label(page: _ResolvedPage) -> str:
    return f"{page.global_page_id} ({page.ref.source_key})"


def _bbox(payload: Optional[Mapping[str, Any]]) -> Optional[dict[str, float]]:
    if not payload:
        return None
    return {
        "x0": float(payload.get("x0", 0.0)),
        "y0": float(payload.get("y0", 0.0)),
        "x1": float(payload.get("x1", 0.0)),
        "y1": float(payload.get("y1", 0.0)),
    }


def _resolve_source(dla: Mapping[str, Any], source_ref: str) -> tuple[dict[str, Any], str]:
    match = re.fullmatch(r"dla\.(texts|tables|pictures)\[(\d+)\]\.prov\[\d+\]", source_ref)
    if match is not None:
        collection_name, index = match.groups()
        return dict(dla.get(collection_name, [])[int(index)]), collection_name[:-1]

    match = re.fullmatch(
        r"dla\.tables\[(\d+)\]\.data\.table_cells\[(\d+)\]",
        source_ref,
    )
    if match is not None:
        table_index, cell_index = match.groups()
        table = dla.get("tables", [])[int(table_index)]
        cells = table.get("data", {}).get("table_cells", [])
        return dict(cells[int(cell_index)]), "table"

    return {}, "unknown"


def _write_json(payload: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def _write_text(text: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        handle.write(text)


def _clean_text(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value)).strip()


def _normalize_score(value: Any) -> float:
    try:
        score = float(value)
    except (TypeError, ValueError):
        return 0.0
    if score > 1.0:
        score = score / 10.0 if score <= 10.0 else score / 100.0
    return max(0.0, min(score, 1.0))


def _unique(items: Iterable[str]) -> list[str]:
    output = []
    seen = set()
    for item in items:
        if item not in seen:
            output.append(item)
            seen.add(item)
    return output

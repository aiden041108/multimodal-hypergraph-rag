"""Data models for the Semantic HyperGraph layer."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List


# Edit this dictionary when changing the node role schema used by the LLM.
# Keys are the only allowed node types. Values are shown in the extraction
# prompt as short guidance for each type.
NODE_TYPE_GUIDE = {
    "entity": "identifiable object, actor, system, material, organization, or source",
    "concept": "abstract idea, category, theory, method, or domain concept",
    "event": "action, process, occurrence, procedure, or state change",
    "property": "condition, state, quality, constraint, or descriptive attribute",
    "value": "number, measurement, code, label, threshold, or explicit parameter value",
    "context": "scope, time, place, section, situation, or other framing information",
}

NODE_TYPES = set(NODE_TYPE_GUIDE)

HYPEREDGE_TYPES = {
    "causal",
    "comparative",
    "conditional",
    "definition",
    "evidence",
    "procedural",
    "reference",
    "relation",
    "spatial",
    "temporal",
}


@dataclass
class HyperGraphNode:
    id: str
    name: str
    type: str
    aliases: List[str] = field(default_factory=list)
    description: str = ""
    pages: List[int] = field(default_factory=list)
    score: float = 0.0

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "HyperGraphNode":
        return cls(
            id=data["id"],
            name=data["name"],
            type=data["type"],
            aliases=list(data.get("aliases", [])),
            description=data.get("description", ""),
            pages=list(data.get("pages", [])),
            score=float(data.get("score", 0.0)),
        )

    def validate(self) -> None:
        if not self.id:
            raise ValueError("Node id must not be empty.")
        if not self.name:
            raise ValueError(f"Node '{self.id}' must have a name.")
        if self.type not in NODE_TYPES:
            raise ValueError(f"Unsupported node type for '{self.id}': {self.type}")
        if any(page < 1 for page in self.pages):
            raise ValueError(f"Node '{self.id}' has invalid page numbers.")
        if not 0.0 <= self.score <= 1.0:
            raise ValueError(f"Node '{self.id}' score must be between 0 and 1.")


@dataclass
class HyperEdge:
    id: str
    type: str
    description: str
    nodes: List[str]
    pages: List[int] = field(default_factory=list)
    score: float = 0.0

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "HyperEdge":
        return cls(
            id=data["id"],
            type=data["type"],
            description=data.get("description", ""),
            nodes=list(data.get("nodes", [])),
            pages=list(data.get("pages", [])),
            score=float(data.get("score", 0.0)),
        )

    def validate(self) -> None:
        if not self.id:
            raise ValueError("Hyperedge id must not be empty.")
        if self.type not in HYPEREDGE_TYPES:
            raise ValueError(f"Unsupported hyperedge type for '{self.id}': {self.type}")
        if not self.description:
            raise ValueError(f"Hyperedge '{self.id}' must have a description.")
        if len(self.nodes) < 2:
            raise ValueError(f"Hyperedge '{self.id}' must reference at least two nodes.")
        if len(set(self.nodes)) != len(self.nodes):
            raise ValueError(f"Hyperedge '{self.id}' has duplicate node references.")
        if any(page < 1 for page in self.pages):
            raise ValueError(f"Hyperedge '{self.id}' has invalid page numbers.")
        if not 0.0 <= self.score <= 1.0:
            raise ValueError(f"Hyperedge '{self.id}' score must be between 0 and 1.")


@dataclass
class SemanticHyperGraph:
    document_id: str
    nodes: List[HyperGraphNode] = field(default_factory=list)
    hyperedges: List[HyperEdge] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SemanticHyperGraph":
        return cls(
            document_id=data["document_id"],
            nodes=[HyperGraphNode.from_dict(item) for item in data.get("nodes", [])],
            hyperedges=[
                HyperEdge.from_dict(item) for item in data.get("hyperedges", [])
            ],
        )

    @classmethod
    def load(cls, path: str | Path) -> "SemanticHyperGraph":
        with Path(path).open("r", encoding="utf-8") as handle:
            return cls.from_dict(json.load(handle))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "document_id": self.document_id,
            "nodes": [asdict(node) for node in self.nodes],
            "hyperedges": [asdict(edge) for edge in self.hyperedges],
        }

    def to_bipartite_dict(self) -> Dict[str, Any]:
        graph_nodes: List[Dict[str, Any]] = []
        graph_edges = []

        for node in self.nodes:
            payload = asdict(node)
            payload["kind"] = "node"
            graph_nodes.append(payload)

        for edge in self.hyperedges:
            payload = asdict(edge)
            payload["kind"] = "hyperedge"
            graph_nodes.append(payload)
            for node_id in edge.nodes:
                graph_edges.append(
                    {
                        "source": edge.id,
                        "target": node_id,
                        "type": "incidence",
                    }
                )

        return {
            "document_id": self.document_id,
            "nodes": graph_nodes,
            "edges": graph_edges,
        }

    def to_entity_vector_records_dict(self) -> Dict[str, Any]:
        return {
            "document_id": self.document_id,
            "records": [
                {
                    "id": node.id,
                    "text": _entity_embedding_text(node),
                    "name": node.name,
                    "type": node.type,
                    "aliases": node.aliases,
                    "pages": node.pages,
                    "score": node.score,
                }
                for node in self.nodes
            ],
        }

    def to_hyperedge_vector_records_dict(self) -> Dict[str, Any]:
        return {
            "document_id": self.document_id,
            "records": [
                {
                    "id": edge.id,
                    "text": _hyperedge_embedding_text(edge),
                    "type": edge.type,
                    "nodes": edge.nodes,
                    "pages": edge.pages,
                    "score": edge.score,
                }
                for edge in self.hyperedges
            ],
        }

    def to_readable_markdown(self) -> str:
        node_by_id = {node.id: node for node in self.nodes}
        lines = [
            f"# Semantic HyperGraph: {self.document_id}",
            "",
            "## Summary",
            "",
            f"- Nodes: {len(self.nodes)}",
            f"- Hyperedges: {len(self.hyperedges)}",
            "",
        ]

        page_edges: Dict[int, List[HyperEdge]] = {}
        for edge in self.hyperedges:
            page_number = edge.pages[0] if edge.pages else 0
            page_edges.setdefault(page_number, []).append(edge)

        for page_number in sorted(page_edges):
            title = f"Page {page_number}" if page_number else "Unknown Page"
            lines.extend([f"## {title}", ""])
            for edge in page_edges[page_number]:
                lines.extend(_readable_edge_lines(edge, node_by_id))

        return "\n".join(lines).rstrip() + "\n"

    def save(self, path: str | Path) -> Path:
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as handle:
            json.dump(self.to_dict(), handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        return output_path

    def add_node(self, node: HyperGraphNode) -> None:
        if self.get_node(node.id) is not None:
            raise ValueError(f"Duplicate node id: {node.id}")
        node.validate()
        self.nodes.append(node)

    def add_hyperedge(self, edge: HyperEdge) -> None:
        if self.get_hyperedge(edge.id) is not None:
            raise ValueError(f"Duplicate hyperedge id: {edge.id}")
        edge.validate()
        self._validate_node_references(edge)
        self.hyperedges.append(edge)

    def get_node(self, node_id: str) -> HyperGraphNode | None:
        for node in self.nodes:
            if node.id == node_id:
                return node
        return None

    def get_hyperedge(self, edge_id: str) -> HyperEdge | None:
        for edge in self.hyperedges:
            if edge.id == edge_id:
                return edge
        return None

    def validate(self) -> None:
        if not self.document_id:
            raise ValueError("SemanticHyperGraph document_id must not be empty.")

        node_ids = set()
        edge_ids = set()

        for node in self.nodes:
            node.validate()
            if node.id in node_ids:
                raise ValueError(f"Duplicate node id: {node.id}")
            node_ids.add(node.id)

        for edge in self.hyperedges:
            edge.validate()
            if edge.id in edge_ids:
                raise ValueError(f"Duplicate hyperedge id: {edge.id}")
            edge_ids.add(edge.id)
            self._validate_node_references(edge)

    def _validate_node_references(self, edge: HyperEdge) -> None:
        known_node_ids = {node.id for node in self.nodes}
        missing = [node_id for node_id in edge.nodes if node_id not in known_node_ids]
        if missing:
            raise ValueError(
                f"Hyperedge '{edge.id}' references missing nodes: {missing}"
            )


def _entity_embedding_text(node: HyperGraphNode) -> str:
    parts = [
        f"Name: {node.name}",
        f"Type: {node.type}",
    ]
    if node.aliases:
        parts.append(f"Aliases: {', '.join(node.aliases)}")
    if node.description:
        parts.append(f"Description: {node.description}")
    return "\n".join(parts)


def _hyperedge_embedding_text(edge: HyperEdge) -> str:
    return f"Type: {edge.type}\nDescription: {edge.description}"


def _readable_edge_lines(
    edge: HyperEdge,
    node_by_id: Dict[str, HyperGraphNode],
) -> List[str]:
    return [
        f"### {edge.id}",
        "",
        f"- Type: {edge.type}",
        f"- Score: {edge.score:.2f}",
        f"- Pages: {edge.pages}",
        f"- Description: {edge.description}",
        f"- Nodes: {_readable_edge_nodes(edge, node_by_id)}",
        "",
    ]


def _readable_edge_nodes(
    edge: HyperEdge,
    node_by_id: Dict[str, HyperGraphNode],
) -> str:
    labels = []
    for node_id in edge.nodes:
        node = node_by_id.get(node_id)
        if node is None:
            labels.append(node_id)
        else:
            labels.append(f"{node.name} ({node.type})")
    return "; ".join(labels)

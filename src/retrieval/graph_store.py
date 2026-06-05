"""JSON HyperGraph lookup and expansion helpers."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Mapping


class HyperGraph:
    """Read-only HyperGraph view used after vector search returns graph IDs."""

    def __init__(self, graph: Mapping[str, Any]) -> None:
        self.document_id = str(graph["document_id"])
        self.node_by_id = {
            str(node["id"]): dict(node)
            for node in graph.get("nodes", [])
            if isinstance(node, Mapping) and node.get("id")
        }
        self.hyperedge_by_id = {
            str(edge["id"]): dict(edge)
            for edge in graph.get("hyperedges", [])
            if isinstance(edge, Mapping) and edge.get("id")
        }
        self.node_to_hyperedge_ids: Dict[str, List[str]] = defaultdict(list)
        self.hyperedge_to_node_ids: Dict[str, List[str]] = defaultdict(list)
        self.incidence_edges: List[Dict[str, str]] = []
        for hyperedge_id, hyperedge in self.hyperedge_by_id.items():
            for raw_node_id in hyperedge.get("nodes", []):
                node_id = str(raw_node_id)
                if node_id not in self.node_by_id:
                    continue
                self.node_to_hyperedge_ids[node_id].append(hyperedge_id)
                self.hyperedge_to_node_ids[hyperedge_id].append(node_id)
                self.incidence_edges.append(
                    {
                        "source": node_id,
                        "target": hyperedge_id,
                        "type": "incidence",
                    }
                )

    @classmethod
    def from_path(cls, path: str | Path) -> "HyperGraph":
        with Path(path).open("r", encoding="utf-8") as handle:
            return cls(json.load(handle))

    @property
    def node_count(self) -> int:
        return len(self.node_by_id)

    @property
    def hyperedge_count(self) -> int:
        return len(self.hyperedge_by_id)

    def node(self, node_id: str) -> Dict[str, Any] | None:
        return self.node_by_id.get(node_id)

    def hyperedge(self, edge_id: str) -> Dict[str, Any] | None:
        return self.hyperedge_by_id.get(edge_id)

    def hyperedges_for_node(self, node_id: str) -> List[Dict[str, Any]]:
        return [
            self.hyperedge_by_id[hyperedge_id]
            for hyperedge_id in self.node_to_hyperedge_ids.get(node_id, [])
            if hyperedge_id in self.hyperedge_by_id
        ]

    def nodes_for_hyperedge(self, edge_id: str) -> List[Dict[str, Any]]:
        return [
            self.node_by_id[node_id]
            for node_id in self.hyperedge_to_node_ids.get(edge_id, [])
            if node_id in self.node_by_id
        ]

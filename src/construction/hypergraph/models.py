"""Relational HyperGraph의 핵심 데이터 모델.

이 모듈은 하이퍼그래프를 구성하는 3가지 데이터 구조를 정의합니다:

    HyperGraphNode  — 그래프의 노드 (entity)
    HyperEdge       — 그래프의 하이퍼엣지 (n항 관계)
    RelationalHyperGraph — 노드 + 하이퍼엣지를 합친 전체 그래프

하이퍼그래프 vs 일반 그래프:
    일반 그래프의 edge는 2개 노드만 연결하지만,
    하이퍼엣지(HyperEdge)는 2개 이상의 노드를 동시에 연결합니다.
    예: "GNN은 message passing을 통해 neighborhood aggregation을 수행한다"
        → 3개 노드(GNN, message passing, neighborhood aggregation)를 하나의 관계로 연결

HYPEREDGE_TYPES:
    하이퍼엣지의 관계 유형.
    텍스트에서 추출된 edge는 semantic relation type을 사용하고,
    VLM에서 생성된 edge는 DLA artifact label을 그대로 사용합니다:
    - definition:   정의 ("X는 Y이다")
    - relation:     일반 관계 ("X는 Y와 관련있다")
    - causal:       인과 ("X 때문에 Y가 발생한다")
    - procedural:   절차 ("먼저 X를 하고 그 다음 Y를 한다")
    - conditional:  조건 ("X이면 Y이다")
    - comparative:  비교 ("X는 Y보다 Z하다")
    - temporal:     시간순 ("X 이후에 Y가 발생했다")
    - spatial:      공간 ("X는 Y 안에 있다")
    - reference:    참조 ("X는 Y를 참조한다")
    - picture/table/formula/code: VLM-derived artifact relation
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping

# LLM이 하이퍼엣지를 추출할 때 사용할 수 있는 관계 유형 집합.
# 이 집합에 없는 type이 들어오면 validate()에서 에러를 발생시킵니다.
HYPEREDGE_TYPES = {
    "causal",
    "comparative",
    "conditional",
    "definition",
    "formula",
    "picture",
    "procedural",
    "reference",
    "relation",
    "spatial",
    "table",
    "temporal",
    "code",
}

ARTIFACT_HYPEREDGE_TYPES = {"picture", "table", "formula", "code"}
TEXT_HYPEREDGE_TYPES = HYPEREDGE_TYPES - ARTIFACT_HYPEREDGE_TYPES


# ═══════════════════════════════════════════════════════════════════════════
# 노드 (Entity)
# ═══════════════════════════════════════════════════════════════════════════


@dataclass
class HyperGraphNode:
    """그래프의 노드. 문서에서 추출된 하나의 entity를 나타냅니다.

    JSON 예:
        {
            "id": "n_001",
            "name": "Graph Neural Networks",
            "entity_type": "Concept",
            "aliases": ["GNN", "GNNs"],
            "description": "A class of neural networks that operate on graph-structured data",
            "score": 0.95
        }

    Attributes:
        id:          고유 식별자 (예: "n_001")
        name:        대표 이름 (예: "Graph Neural Networks")
        entity_type: entity type
        aliases:     별칭 리스트 (예: ["GNN", "GNNs"])
        description: 노드 설명
        score:       중요도 점수 (0.0 ~ 1.0, LLM이 판단)
    """
    id: str
    name: str
    entity_type: str = ""
    aliases: List[str] = field(default_factory=list)
    description: str = ""
    score: float = 0.0

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "HyperGraphNode":
        """JSON dict에서 HyperGraphNode를 생성합니다.

        Legacy node-level page/source fields are intentionally ignored. Source
        provenance belongs to hyperedges.
        """
        return cls(
            id=data["id"],
            name=data["name"],
            entity_type=data.get("entity_type", data.get("type", "")),
            aliases=list(data.get("aliases", [])),
            description=data.get("description", ""),
            score=float(data.get("score", 0.0)),
        )

    def validate(self) -> None:
        """노드의 유효성을 검사합니다. 잘못된 값이면 ValueError를 발생시킵니다."""
        if not self.id:
            raise ValueError("Node id must not be empty.")
        if not self.name:
            raise ValueError(f"Node '{self.id}' must have a name.")
        if not 0.0 <= self.score <= 1.0:
            raise ValueError(f"Node '{self.id}' score must be between 0 and 1.")


# ═══════════════════════════════════════════════════════════════════════════
# 하이퍼엣지 (n항 관계)
# ═══════════════════════════════════════════════════════════════════════════


@dataclass
class HyperEdge:
    """그래프의 하이퍼엣지. 2개 이상의 노드를 연결하는 n항 관계를 나타냅니다.

    일반 그래프의 edge가 2개 노드만 연결하는 것과 달리,
    하이퍼엣지는 여러 노드를 하나의 관계로 동시에 연결합니다.

    JSON 예:
        {
            "id": "he_001",
            "type": "definition",
            "description": "GNN uses message passing for neighborhood aggregation",
            "nodes": ["n_001", "n_042", "n_078"],
            "pages": [24, 26],
            "source": [{"pdf": "19810010135.pdf", "page": 24}],
            "evidence_id": "",
            "score": 0.90
        }

    Attributes:
        id:          고유 식별자 (예: "he_001")
        type:        관계 유형 (HYPEREDGE_TYPES 중 하나)
        description: 관계 설명 (LLM이 생성한 자연어)
        nodes:       연결된 노드 ID 리스트 (최소 2개)
        pages:       이 관계가 등장하는 페이지 번호 리스트 (1-based)
        source:      compact 원본 위치.
                     Text-derived: [{"pdf": "file.pdf", "page": 4}]
                     Evidence-derived: [{"pdf": "file.pdf", "page": 4, "crop": 12}]
        evidence_id: VLM-derived edge가 참조하는 Evidence Block ID
        score:       신뢰도 점수 (0.0 ~ 1.0, LLM이 판단)
    """
    id: str
    type: str
    description: str
    nodes: List[str]
    pages: List[int] = field(default_factory=list)
    source: List[Dict[str, Any]] = field(default_factory=list)
    evidence_id: str = ""
    score: float = 0.0

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "HyperEdge":
        """JSON dict에서 HyperEdge를 생성합니다.

        Legacy ``source_pages`` and string ``source`` values are accepted on
        read, but new output stores structured source locations in ``source``.
        """
        return cls(
            id=data["id"],
            type=data["type"],
            description=data.get("description", ""),
            nodes=list(data.get("nodes", [])),
            pages=list(data.get("pages", [])),
            source=_source_locations_from_data(data),
            evidence_id=str(data.get("evidence_id", "")),
            score=float(data.get("score", 0.0)),
        )

    def validate(self) -> None:
        """하이퍼엣지의 유효성을 검사합니다."""
        if not self.id:
            raise ValueError("Hyperedge id must not be empty.")
        if self.type not in HYPEREDGE_TYPES:
            raise ValueError(f"Unsupported hyperedge type for '{self.id}': {self.type}")
        if not self.description:
            raise ValueError(f"Hyperedge '{self.id}' must have a description.")
        min_nodes = 1 if self.type in ARTIFACT_HYPEREDGE_TYPES else 2
        if len(self.nodes) < min_nodes:
            raise ValueError(
                f"Hyperedge '{self.id}' must reference at least {min_nodes} node(s)."
            )
        if len(set(self.nodes)) != len(self.nodes):
            raise ValueError(f"Hyperedge '{self.id}' has duplicate node references.")
        if any(page < 1 for page in self.pages):
            raise ValueError(f"Hyperedge '{self.id}' has invalid page numbers.")
        if not 0.0 <= self.score <= 1.0:
            raise ValueError(f"Hyperedge '{self.id}' score must be between 0 and 1.")


def _source_locations_from_data(data: Mapping[str, Any]) -> List[Dict[str, Any]]:
    raw_source = data.get("source", [])
    if isinstance(raw_source, Mapping):
        raw_source = [raw_source]
    if isinstance(raw_source, list) and all(
        isinstance(item, Mapping) for item in raw_source
    ):
        return [dict(item) for item in raw_source]

    legacy_source_pages = data.get("source_pages", [])
    if isinstance(legacy_source_pages, Mapping):
        legacy_source_pages = [legacy_source_pages]
    if isinstance(legacy_source_pages, list) and legacy_source_pages:
        return [
            dict(item)
            for item in legacy_source_pages
            if isinstance(item, Mapping)
        ]

    if not isinstance(raw_source, list):
        raw_source = [raw_source]
    return [
        parsed
        for parsed in (_parse_source_key(str(item)) for item in raw_source)
        if parsed is not None
    ]


def _parse_source_key(value: str) -> Dict[str, Any] | None:
    text = value.strip()
    if not text:
        return None
    if ":p" not in text:
        return {"pdf": text, "page": 0}
    pdf, raw_page = text.rsplit(":p", 1)
    try:
        page = int(raw_page)
    except ValueError:
        page = 0
    return {"pdf": pdf, "page": page}


# ═══════════════════════════════════════════════════════════════════════════
# 전체 하이퍼그래프
# ═══════════════════════════════════════════════════════════════════════════


@dataclass
class RelationalHyperGraph:
    """노드 + 하이퍼엣지로 구성된 전체 relational hypergraph.

    하나의 문서(document_id)에 대한 모든 entity와 관계를 담고 있으며,
    JSON 직렬화, 이분 그래프 변환, 벡터 레코드 생성 등을 지원합니다.

    핵심 JSON 구조 (relational_hypergraph.json):
        {
            "document_id": "20_gnn_1_769c1133fcfe",
            "nodes": [ ... HyperGraphNode 리스트 ... ],
            "hyperedges": [ ... HyperEdge 리스트 ... ]
        }

    Attributes:
        document_id: 문서 고유 ID
        nodes:       노드 리스트 (List[HyperGraphNode])
        hyperedges:  하이퍼엣지 리스트 (List[HyperEdge])
    """
    document_id: str
    nodes: List[HyperGraphNode] = field(default_factory=list)
    hyperedges: List[HyperEdge] = field(default_factory=list)

    # ── 생성 / 로드 ───────────────────────────────────────────────────

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RelationalHyperGraph":
        """JSON dict에서 RelationalHyperGraph를 생성합니다."""
        return cls(
            document_id=data["document_id"],
            nodes=[HyperGraphNode.from_dict(item) for item in data.get("nodes", [])],
            hyperedges=[
                HyperEdge.from_dict(item) for item in data.get("hyperedges", [])
            ],
        )

    @classmethod
    def load(cls, path: str | Path) -> "RelationalHyperGraph":
        """JSON 파일에서 RelationalHyperGraph를 로드합니다."""
        with Path(path).open("r", encoding="utf-8") as handle:
            return cls.from_dict(json.load(handle))

    # ── 직렬화 (다양한 형식) ──────────────────────────────────────────

    def to_dict(self) -> Dict[str, Any]:
        """기본 JSON 형식으로 변환합니다.

        Returns:
            {"document_id": ..., "nodes": [...], "hyperedges": [...]}
        """
        return {
            "document_id": self.document_id,
            "nodes": [asdict(node) for node in self.nodes],
            "hyperedges": [asdict(edge) for edge in self.hyperedges],
        }

    def to_bipartite_dict(self) -> Dict[str, Any]:
        """이분 그래프(bipartite graph) 형식으로 변환합니다.

        노드-하이퍼엣지 사이의 소속 관계(incidence)를 양방향으로 표현합니다.
        retrieval 시 "노드 → 관련 하이퍼엣지" 또는 "하이퍼엣지 → 관련 노드"를
        빠르게 찾기 위한 인접 리스트입니다.

        Returns:
            {
                "document_id": ...,
                "nodes": [...],          ← 노드 + 하이퍼엣지 (kind 필드로 구분)
                "edges": [...],          ← incidence edge (source=노드, target=하이퍼엣지)
                "node_to_hyperedges": {  ← 노드ID → 연결된 하이퍼엣지ID 리스트
                    "n_001": ["he_001", "he_005"], ...
                },
                "hyperedge_to_nodes": {  ← 하이퍼엣지ID → 연결된 노드ID 리스트
                    "he_001": ["n_001", "n_002", "n_003"], ...
                }
            }
        """
        graph_nodes: List[Dict[str, Any]] = []
        graph_edges = []
        node_to_hyperedges: Dict[str, List[str]] = {node.id: [] for node in self.nodes}
        hyperedge_to_nodes: Dict[str, List[str]] = {}

        for node in self.nodes:
            payload = asdict(node)
            payload["kind"] = "node"  # 노드와 하이퍼엣지를 구분하는 플래그
            graph_nodes.append(payload)

        for edge in self.hyperedges:
            payload = asdict(edge)
            payload["kind"] = "hyperedge"
            graph_nodes.append(payload)
            hyperedge_to_nodes[edge.id] = list(edge.nodes)
            # 각 노드-하이퍼엣지 쌍에 대해 incidence edge 생성
            for node_id in edge.nodes:
                node_to_hyperedges.setdefault(node_id, []).append(edge.id)
                graph_edges.append(
                    {
                        "source": node_id,
                        "target": edge.id,
                        "type": "incidence",
                    }
                )

        return {
            "document_id": self.document_id,
            "nodes": graph_nodes,
            "edges": graph_edges,
            "node_to_hyperedges": node_to_hyperedges,
            "hyperedge_to_nodes": hyperedge_to_nodes,
        }

    def to_entity_vector_records_dict(self) -> Dict[str, Any]:
        """노드를 VDB(벡터 데이터베이스) 저장용 레코드로 변환합니다.

        각 노드의 name을 벡터 임베딩 텍스트로 사용합니다.
        retrieval 시 쿼리와 노드 이름 간 유사도를 계산하는 데 사용됩니다.

        Returns:
            {
                "document_id": ...,
                "records": [
                    {"id": "n_001", "text": "Graph Neural Networks", "name": ..., ...},
                    ...
                ]
            }
        """
        return {
            "document_id": self.document_id,
            "records": [
                {
                    "id": node.id,
                    "text": _entity_embedding_text(node),  # = node.name
                    "name": node.name,
                    "entity_type": node.entity_type,
                    "aliases": node.aliases,
                    "score": node.score,
                }
                for node in self.nodes
            ],
        }

    def to_hyperedge_vector_records_dict(self) -> Dict[str, Any]:
        """하이퍼엣지를 VDB 저장용 레코드로 변환합니다.

        각 하이퍼엣지의 description을 벡터 임베딩 텍스트로 사용합니다.

        Returns:
            {
                "document_id": ...,
                "records": [
                    {"id": "he_001", "text": "GNN uses message passing...", ...},
                    ...
                ]
            }
        """
        return {
            "document_id": self.document_id,
            "records": [
                {
                    "id": edge.id,
                    "text": _hyperedge_embedding_text(edge),  # = edge.description
                    "type": edge.type,
                    "nodes": edge.nodes,
                    "pages": edge.pages,
                    "source": edge.source,
                    "evidence_id": edge.evidence_id,
                    "score": edge.score,
                }
                for edge in self.hyperedges
            ],
        }

    def to_readable_markdown(self) -> str:
        """사람이 읽기 쉬운 마크다운 형식으로 변환합니다.

        페이지별로 그룹화하여 각 하이퍼엣지의 type, score, description,
        연결된 노드 이름을 출력합니다.
        """
        node_by_id = {node.id: node for node in self.nodes}
        lines = [
            f"# Relational HyperGraph: {self.document_id}",
            "",
            "## Summary",
            "",
            f"- Nodes: {len(self.nodes)}",
            f"- Hyperedges: {len(self.hyperedges)}",
            "",
        ]

        # 첫 번째 등장 페이지별로 하이퍼엣지 그룹화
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

    # ── 파일 I/O ────────────────────────────────────────────────────────

    def save(self, path: str | Path) -> Path:
        """그래프를 JSON 파일로 저장합니다."""
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as handle:
            json.dump(self.to_dict(), handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        return output_path

    # ── 그래프 수정 ────────────────────────────────────────────────────

    def add_node(self, node: HyperGraphNode) -> None:
        """노드를 추가합니다. 중복 ID이면 ValueError를 발생시킵니다."""
        if self.get_node(node.id) is not None:
            raise ValueError(f"Duplicate node id: {node.id}")
        node.validate()
        self.nodes.append(node)

    def add_hyperedge(self, edge: HyperEdge) -> None:
        """하이퍼엣지를 추가합니다.
        중복 ID이거나 참조하는 노드가 없으면 ValueError를 발생시킵니다.
        """
        if self.get_hyperedge(edge.id) is not None:
            raise ValueError(f"Duplicate hyperedge id: {edge.id}")
        edge.validate()
        self._validate_node_references(edge)
        self.hyperedges.append(edge)

    # ── 조회 ──────────────────────────────────────────────────────────

    def get_node(self, node_id: str) -> HyperGraphNode | None:
        """ID로 노드를 조회합니다. 없으면 None."""
        for node in self.nodes:
            if node.id == node_id:
                return node
        return None

    def get_hyperedge(self, edge_id: str) -> HyperEdge | None:
        """ID로 하이퍼엣지를 조회합니다. 없으면 None."""
        for edge in self.hyperedges:
            if edge.id == edge_id:
                return edge
        return None

    # ── 유효성 검사 ──────────────────────────────────────────────────

    def validate(self) -> None:
        """전체 그래프의 유효성을 검사합니다.

        검사 항목:
            - document_id 비어있지 않음
            - 모든 노드 유효성 + ID 중복 없음
            - 모든 하이퍼엣지 유효성 + ID 중복 없음
            - 모든 하이퍼엣지가 참조하는 노드가 실제로 존재
        """
        if not self.document_id:
            raise ValueError("RelationalHyperGraph document_id must not be empty.")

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
        """하이퍼엣지가 참조하는 노드가 모두 그래프에 존재하는지 확인합니다."""
        known_node_ids = {node.id for node in self.nodes}
        missing = [node_id for node_id in edge.nodes if node_id not in known_node_ids]
        if missing:
            raise ValueError(
                f"Hyperedge '{edge.id}' references missing nodes: {missing}"
            )


# ═══════════════════════════════════════════════════════════════════════════
# 임베딩 텍스트 생성
# ═══════════════════════════════════════════════════════════════════════════


def _entity_embedding_text(node: HyperGraphNode) -> str:
    """노드의 VDB 임베딩에 사용할 텍스트를 반환합니다.

    name + aliases를 함께 사용하여 약어·대체 표기와의 매칭 recall을 높입니다.

    예:
        name="Graph Neural Networks", aliases=["GNN", "GNNs"]
        → "Graph Neural Networks (GNN, GNNs)"
    """
    if node.aliases:
        return f"{node.name} ({', '.join(node.aliases)})"
    return node.name


def _hyperedge_embedding_text(edge: HyperEdge) -> str:
    """하이퍼엣지의 VDB 임베딩에 사용할 텍스트를 반환합니다.

    현재는 관계 설명(description)만 사용합니다.
    """
    return edge.description


# ═══════════════════════════════════════════════════════════════════════════
# 마크다운 출력 헬퍼
# ═══════════════════════════════════════════════════════════════════════════


def _readable_edge_lines(
    edge: HyperEdge,
    node_by_id: Dict[str, HyperGraphNode],
) -> List[str]:
    """하이퍼엣지를 마크다운 줄로 변환합니다."""
    lines = [
        f"### {edge.id}",
        "",
        f"- Type: {edge.type}",
        f"- Score: {edge.score:.2f}",
        f"- Pages: {edge.pages}",
        f"- Description: {edge.description}",
        f"- Nodes: {_readable_edge_nodes(edge, node_by_id)}",
    ]
    if edge.evidence_id:
        lines.append(f"- Evidence: {edge.evidence_id}")
    lines.append("")
    return lines


def _readable_edge_nodes(
    edge: HyperEdge,
    node_by_id: Dict[str, HyperGraphNode],
) -> str:
    """하이퍼엣지에 연결된 노드들의 이름을 세미콜론으로 구분하여 반환합니다."""
    labels = []
    for node_id in edge.nodes:
        node = node_by_id.get(node_id)
        if node is None:
            labels.append(node_id)  # 노드를 찾지 못하면 ID를 그대로 표시
        else:
            labels.append(node.name)
    return "; ".join(labels)

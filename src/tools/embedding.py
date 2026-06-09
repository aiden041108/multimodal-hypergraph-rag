"""Local vector stores for Semantic HyperGraph node and hyperedge IDs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

MANIFEST_NAME = "manifest.json"
VECTOR_RECORDS_NAME = "vector_records.json"
ENTITY_VDB_NAME = "vdb_entities.json"
HYPEREDGE_VDB_NAME = "vdb_hyperedges.json"


class NanoVectorStore:
    """HyperGraphRAG-style local VDB backed by nano-vectordb JSON files."""

    backend = "nano"

    def __init__(
        self,
        *,
        document_id: str,
        embedding_model: str,
        artifact_dir: str | Path,
        similarity_threshold: float = -1.0,
    ) -> None:
        self.document_id = document_id
        self.embedding_model = embedding_model
        self.artifact_dir = Path(artifact_dir)
        self.similarity_threshold = similarity_threshold
        self._model: Any = None
        self._entities_client: Any = None
        self._hyperedges_client: Any = None

    @classmethod
    def create_for_document(
        cls,
        *,
        document_id: str,
        artifact_dir: str | Path,
        embedding_model: str,
    ) -> "NanoVectorStore":
        store = cls(
            document_id=document_id,
            artifact_dir=artifact_dir,
            embedding_model=embedding_model,
        )
        store.artifact_dir.mkdir(parents=True, exist_ok=True)
        store.write_manifest(node_count=0, hyperedge_count=0)
        return store

    @classmethod
    def from_manifest(cls, manifest_path: str | Path) -> "NanoVectorStore":
        with Path(manifest_path).open("r", encoding="utf-8") as handle:
            manifest = json.load(handle)
        if manifest.get("backend") != "nano":
            raise ValueError(f"Unsupported VDB backend: {manifest.get('backend')}")
        return cls(
            document_id=manifest["document_id"],
            embedding_model=manifest["embedding_model"],
            artifact_dir=Path(manifest_path).parent,
            similarity_threshold=float(manifest.get("similarity_threshold", -1.0)),
        )

    def reset_document(self) -> None:
        for path in [self._entity_vdb_path, self._hyperedge_vdb_path]:
            if path.exists():
                path.unlink()
        self._entities_client = None
        self._hyperedges_client = None

    def upsert_node(self, node: Mapping[str, Any]) -> None:
        self._upsert(
            record_kind="node",
            record_id=str(node["id"]),
            text=_entity_embedding_text(node),
        )

    def upsert_hyperedge(self, hyperedge: Mapping[str, Any]) -> None:
        self._upsert(
            record_kind="hyperedge",
            record_id=str(hyperedge["id"]),
            text=str(hyperedge.get("description", "")),
        )

    def search_nodes(
        self,
        queries: Sequence[str],
        *,
        limit: int,
    ) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, Any]]:
        return self._search(record_kind="node", queries=queries, limit=limit)

    def search_hyperedges(
        self,
        query: str,
        *,
        limit: int,
    ) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, Any]]:
        return self._search(record_kind="hyperedge", queries=[query], limit=limit)

    def write_artifacts(
        self,
        graph: Mapping[str, Any],
        artifact_dir: str | Path | None = None,
    ) -> None:
        if artifact_dir is not None:
            self.artifact_dir = Path(artifact_dir)
        self.artifact_dir.mkdir(parents=True, exist_ok=True)
        self._save_clients()
        nodes = list(graph.get("nodes", []))
        hyperedges = list(graph.get("hyperedges", []))
        self.write_manifest(node_count=len(nodes), hyperedge_count=len(hyperedges))
        _write_vector_records(
            document_id=self.document_id,
            backend=self.backend,
            embedding_model=self.embedding_model,
            nodes=nodes,
            hyperedges=hyperedges,
            path=self.artifact_dir / VECTOR_RECORDS_NAME,
        )

    def write_manifest(self, *, node_count: int, hyperedge_count: int) -> None:
        _write_json(
            {
                "backend": self.backend,
                "document_id": self.document_id,
                "embedding_model": self.embedding_model,
                "similarity_threshold": self.similarity_threshold,
                "entity_vdb": ENTITY_VDB_NAME,
                "hyperedge_vdb": HYPEREDGE_VDB_NAME,
                "record_id_mapping": {
                    "node": "semantic_hypergraph.json nodes[].id",
                    "hyperedge": "semantic_hypergraph.json hyperedges[].id",
                },
                "node_text": "node.name",
                "hyperedge_text": "hyperedge.description",
                "node_count": node_count,
                "hyperedge_count": hyperedge_count,
            },
            self.artifact_dir / MANIFEST_NAME,
        )

    @property
    def _entity_vdb_path(self) -> Path:
        return self.artifact_dir / ENTITY_VDB_NAME

    @property
    def _hyperedge_vdb_path(self) -> Path:
        return self.artifact_dir / HYPEREDGE_VDB_NAME

    def _client(self, record_kind: str) -> Any:
        from nano_vectordb import NanoVectorDB

        if record_kind == "node":
            if self._entities_client is None:
                self._entities_client = NanoVectorDB(
                    self._embedding_dim(),
                    storage_file=str(self._entity_vdb_path),
                )
            return self._entities_client
        if record_kind == "hyperedge":
            if self._hyperedges_client is None:
                self._hyperedges_client = NanoVectorDB(
                    self._embedding_dim(),
                    storage_file=str(self._hyperedge_vdb_path),
                )
            return self._hyperedges_client
        raise ValueError(f"Unsupported record kind: {record_kind}")

    def _upsert(self, *, record_kind: str, record_id: str, text: str) -> None:
        embedding = self._encode([text])[0]
        self._client(record_kind).upsert(
            datas=[
                {
                    "__id__": record_id,
                    "text": text,
                    "__vector__": embedding,
                }
            ]
        )

    def _search(
        self,
        *,
        record_kind: str,
        queries: Sequence[str],
        limit: int,
    ) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, Any]]:
        output: Dict[str, List[Dict[str, Any]]] = {}
        embeddings = self._encode(list(queries))
        client = self._client(record_kind)
        for query, embedding in zip(queries, embeddings):
            rows = client.query(
                query=embedding,
                top_k=limit,
                better_than_threshold=self.similarity_threshold,
            )
            output[query] = [
                {
                    "record_id": row["__id__"],
                    "text": row.get("text", ""),
                    "score": float(row.get("__metrics__", 0.0)),
                }
                for row in rows
            ]
        return output, {
            "backend": self.backend,
            "embedding_model": self.embedding_model,
            "record_kind": record_kind,
            "limit": limit,
            "similarity_threshold": self.similarity_threshold,
        }

    def _save_clients(self) -> None:
        if self._entities_client is not None:
            self._entities_client.save()
        if self._hyperedges_client is not None:
            self._hyperedges_client.save()

    def _embedding_dim(self) -> int:
        dimension = self._model_instance().get_sentence_embedding_dimension()
        if dimension is None:
            sample = self._encode(["dimension probe"])
            return int(len(sample[0]))
        return int(dimension)

    def _encode(self, texts: Sequence[str]) -> Any:
        return self._model_instance().encode(
            list(texts),
            normalize_embeddings=True,
            show_progress_bar=False,
            batch_size=8,
        )

    def _model_instance(self) -> Any:
        from sentence_transformers import SentenceTransformer

        if self._model is None:
            self._model = SentenceTransformer(self.embedding_model, device="cpu")
        return self._model


def default_manifest_path(graph_path: str | Path) -> Path:
    return Path(graph_path).parent / "vdb" / MANIFEST_NAME


def build_nano_vdb_from_graph(
    *,
    graph_path: str | Path,
    embedding_model: str,
) -> Path:
    graph_file = Path(graph_path)
    with graph_file.open("r", encoding="utf-8") as handle:
        graph = json.load(handle)
    store = NanoVectorStore.create_for_document(
        document_id=graph["document_id"],
        artifact_dir=default_manifest_path(graph_file).parent,
        embedding_model=embedding_model,
    )
    store.reset_document()
    for node in graph.get("nodes", []):
        store.upsert_node(node)
    for edge in graph.get("hyperedges", []):
        store.upsert_hyperedge(edge)
    store.write_artifacts(graph)
    return store.artifact_dir / MANIFEST_NAME


def _write_vector_records(
    *,
    document_id: str,
    backend: str,
    embedding_model: str,
    nodes: Sequence[Mapping[str, Any]],
    hyperedges: Sequence[Mapping[str, Any]],
    path: Path,
) -> None:
    _write_json(
        {
            "document_id": document_id,
            "backend": backend,
            "embedding_model": embedding_model,
            "records": [
                {
                    "record_kind": "node",
                    "record_id": node["id"],
                    "graph_json_path": "nodes[].id",
                    "text": str(node.get("name", "")),
                }
                for node in nodes
            ]
            + [
                {
                    "record_kind": "hyperedge",
                    "record_id": edge["id"],
                    "graph_json_path": "hyperedges[].id",
                    "text": str(edge.get("description", "")),
                }
                for edge in hyperedges
            ],
        },
        path,
    )

def _write_json(payload: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def _entity_embedding_text(node: Mapping[str, Any]) -> str:
    """노드의 VDB 임베딩에 사용할 텍스트를 생성합니다.

    name만 사용하면 alias(약어, 대체 표기)와의 매칭이 안 되므로,
    aliases를 함께 포함하여 검색 recall을 높입니다.

    예:
        name="Graph Neural Networks", aliases=["GNN", "GNNs"]
        → "Graph Neural Networks (GNN, GNNs)"

        name="message passing", aliases=[]
        → "message passing"
    """
    name = str(node.get("name", ""))
    aliases = node.get("aliases") or []
    if aliases:
        return f"{name} ({', '.join(str(a) for a in aliases)})"
    return name

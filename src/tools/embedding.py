"""Local vector stores for Relational HyperGraph node and hyperedge IDs."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np

from src.tools.config import local_llm_enabled

MANIFEST_NAME = "manifest.json"
VECTOR_RECORDS_NAME = "vector_records.json"
ENTITY_VDB_NAME = "vdb_entities.json"
HYPEREDGE_VDB_NAME = "vdb_hyperedges.json"
EMBEDDING_MODEL = "text-embedding-3-small"


class NanoVectorStore:
    """HyperGraphRAG-style local VDB backed by nano-vectordb JSON files."""

    backend = "nano"

    def __init__(
        self,
        *,
        document_id: str,
        artifact_dir: str | Path,
        similarity_threshold: float = -1.0,
    ) -> None:
        self.document_id = document_id
        self.embedding_model = EMBEDDING_MODEL
        self.artifact_dir = Path(artifact_dir)
        self.similarity_threshold = similarity_threshold
        self._openai_client: Any = None
        self._entities_client: Any = None
        self._hyperedges_client: Any = None

    @classmethod
    def create_for_document(
        cls,
        *,
        document_id: str,
        artifact_dir: str | Path,
    ) -> "NanoVectorStore":
        store = cls(
            document_id=document_id,
            artifact_dir=artifact_dir,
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
                    "node": "relational_hypergraph.json nodes[].id",
                    "hyperedge": "relational_hypergraph.json hyperedges[].id",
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
        return 1536  # text-embedding-3-small

    def _encode(self, texts: Sequence[str]) -> List[np.ndarray]:
        from openai import OpenAI

        if self._openai_client is None:
            api_key, base_url = _client_settings()
            kwargs: Dict[str, Any] = {}
            if api_key:
                kwargs["api_key"] = api_key
            kwargs["base_url"] = base_url
            self._openai_client = OpenAI(**kwargs)

        response = self._openai_client.embeddings.create(
            model=EMBEDDING_MODEL,
            input=list(texts),
        )
        return [np.asarray(item.embedding, dtype=np.float32) for item in response.data]


def default_manifest_path(graph_path: str | Path) -> Path:
    return Path(graph_path).parent / "vdb" / MANIFEST_NAME


def usable_vdb_manifest(
    manifest_path: str | Path,
    graph: Mapping[str, Any],
) -> bool:
    """Return whether a VDB manifest can serve the given graph."""
    manifest_file = Path(manifest_path)
    if not manifest_file.exists():
        return False
    try:
        with manifest_file.open("r", encoding="utf-8") as handle:
            manifest = json.load(handle)
    except Exception:
        return False

    expected_nodes = len(graph.get("nodes", []) or [])
    expected_hyperedges = len(graph.get("hyperedges", []) or [])
    if manifest.get("backend") != "nano":
        return False
    if manifest.get("document_id") != graph.get("document_id"):
        return False
    try:
        if int(manifest.get("node_count", -1)) != expected_nodes:
            return False
        if int(manifest.get("hyperedge_count", -1)) != expected_hyperedges:
            return False
    except (TypeError, ValueError):
        return False

    entity_vdb = manifest.get("entity_vdb")
    hyperedge_vdb = manifest.get("hyperedge_vdb")
    if not isinstance(entity_vdb, str) or not isinstance(hyperedge_vdb, str):
        return False
    return (manifest_file.parent / entity_vdb).exists() and (
        manifest_file.parent / hyperedge_vdb
    ).exists()


def build_nano_vdb_from_graph(
    *,
    graph_path: str | Path,
) -> Path:
    graph_file = Path(graph_path)
    with graph_file.open("r", encoding="utf-8") as handle:
        graph = json.load(handle)
    store = NanoVectorStore.create_for_document(
        document_id=graph["document_id"],
        artifact_dir=default_manifest_path(graph_file).parent,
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


def _env(name: str) -> str | None:
    value = os.environ.get(name)
    if value is None or not value.strip():
        return None
    return value.strip()


def _client_settings() -> tuple[str | None, str]:
    if local_llm_enabled():
        # TODO(publish): keep only this direct OpenAI branch.
        return (
            _env("OPENAI_API_KEY"),
            _env("OPENAI_BASE_URL") or "https://api.openai.com/v1",
        )

    litellm_api_key = _env("LITELLM_API_KEY")
    litellm_base_url = _env("LITELLM_BASE_URL")
    missing = []
    if not litellm_api_key:
        missing.append("LITELLM_API_KEY")
    if not litellm_base_url:
        missing.append("LITELLM_BASE_URL")
    if missing:
        joined = ", ".join(missing)
        raise RuntimeError(
            f"LOCAL_LLM=FALSE requires LiteLLM configuration: {joined}."
        )
    return litellm_api_key, litellm_base_url


def _entity_embedding_text(node: Mapping[str, Any]) -> str:
    """노드의 VDB 임베딩에 사용할 텍스트를 반환합니다."""
    return str(node.get("name", ""))

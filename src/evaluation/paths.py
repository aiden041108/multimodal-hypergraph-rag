"""Dataset path resolution for fixed evaluation data layouts."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class EvaluationDatasetPaths:
    dataset_id: str
    qa_path: Path
    graph_path: Path
    evidence_blocks_path: Path
    parsed_dir: Path
    vdb_manifest_path: Path
    retrieval_report_path: Path
    generation_report_path: Path
    quality_report_path: Path


DATASET_ALIASES = {
    "presolabs": "prestolabs",
    "presto-labs": "prestolabs",
}


def resolve_dataset_paths(
    dataset: str,
    *,
    project_root: str | Path,
) -> EvaluationDatasetPaths:
    """Resolve the fixed data/evaluation paths for a dataset id."""
    dataset_id = normalize_dataset_id(dataset)
    root = Path(project_root)
    return EvaluationDatasetPaths(
        dataset_id=dataset_id,
        qa_path=root / "data" / "qa" / dataset_id / "qa.jsonl",
        graph_path=root
        / "data"
        / "evidence_blocks"
        / dataset_id
        / "linked_relational_hypergraph.json",
        evidence_blocks_path=root
        / "data"
        / "evidence_blocks"
        / dataset_id
        / "evidence_blocks.json",
        parsed_dir=_resolve_parsed_dir(root / "data" / "parsed_pages" / dataset_id),
        vdb_manifest_path=root
        / "data"
        / "evidence_blocks"
        / dataset_id
        / "vdb"
        / "manifest.json",
        retrieval_report_path=root
        / "outputs"
        / "evaluation"
        / f"{dataset_id}_qa_retrieval.json",
        generation_report_path=root
        / "outputs"
        / "evaluation"
        / f"{dataset_id}_qa_generation_openai.json",
        quality_report_path=root
        / "outputs"
        / "evaluation"
        / f"{dataset_id}_qa_rag_quality_ge.json",
    )


def normalize_dataset_id(dataset: str) -> str:
    normalized = dataset.strip().casefold().replace("_", "-")
    return DATASET_ALIASES.get(normalized, normalized)


def default_evaluation_output_path(
    paths: EvaluationDatasetPaths,
    *,
    run_generation: bool,
) -> Path:
    if run_generation:
        return paths.generation_report_path
    return paths.retrieval_report_path


def _resolve_parsed_dir(root: Path) -> Path:
    """Return the parsed document directory below data/parsed_pages/<dataset>."""
    if _contains_page_dirs(root):
        return root
    if not root.exists():
        return root

    candidates = [
        child
        for child in sorted(root.iterdir())
        if child.is_dir() and _contains_page_dirs(child)
    ]
    if len(candidates) == 1:
        return candidates[0]
    if candidates:
        names = ", ".join(str(path) for path in candidates)
        raise ValueError(
            "Multiple parsed document directories found. Pass --parsed-dir "
            f"explicitly. Candidates: {names}"
        )
    return root


def _contains_page_dirs(path: Path) -> bool:
    if not path.exists() or not path.is_dir():
        return False
    return any(child.is_dir() and child.name.startswith("page_") for child in path.iterdir())

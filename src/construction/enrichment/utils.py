"""Enrichment 단계의 공유 유틸리티.

텍스트 정규화, 점수 정규화, 배치 분할, 그래프 노드/엣지 조작 등
enrichment 패키지 내 여러 모듈에서 공통으로 사용하는 헬퍼 함수 모음입니다.

주요 기능 그룹:
    1. 텍스트 정규화: clean_text, clean_aliases, normalize_score
    2. 배치 / 정렬:   chunks, records_by_page
    3. 노드 표면형 검색: surface_key, surface_index, find_surface_node_id
    4. 그래프 조작:    merge_node_payload, edge_signature
    5. I/O:           write_json, write_text
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Tuple


# ═══════════════════════════════════════════════════════════════════════════
# 텍스트 정규화
# ═══════════════════════════════════════════════════════════════════════════


def clean_text(value: Any) -> str:
    """연속 공백을 단일 공백으로 정규화합니다."""
    return re.sub(r"\s+", " ", str(value)).strip()


def clean_aliases(values: Any, name: str) -> List[str]:
    """별칭 리스트를 정리합니다.

    - 대표 이름과 동일한 별칭 제거
    - 빈 문자열 제거
    - 대소문자 무시 중복 제거

    Args:
        values: 원본 별칭 리스트
        name:   대표 이름 (이것과 동일한 별칭은 제거)

    Returns:
        List[str] — 정리된 별칭 리스트
    """
    if not isinstance(values, list):
        return []

    aliases = []
    seen = set()
    normalized_name = name.lower()
    for value in values:
        alias = clean_text(value)
        if not alias:
            continue
        if alias.lower() == normalized_name:
            continue
        key = alias.lower()
        if key not in seen:
            aliases.append(alias)
            seen.add(key)
    return aliases


def normalize_score(value: Any) -> float:
    """값을 0.0~1.0 범위의 float으로 정규화합니다.

    - 변환 불가능한 값 → 0.0
    - NaN → 0.0 (score != score 패턴)
    - 범위 밖 → 클리핑
    """
    try:
        score = float(value)
    except (TypeError, ValueError):
        return 0.0
    if score != score:  # NaN check
        return 0.0
    return max(0.0, min(score, 1.0))


# ═══════════════════════════════════════════════════════════════════════════
# 배치 분할 / 정렬
# ═══════════════════════════════════════════════════════════════════════════


def chunks(records: List[Dict[str, Any]], size: int) -> Iterable[List[Dict[str, Any]]]:
    """리스트를 size 단위로 분할합니다 (LLM 배치 호출용).

    예: chunks([1,2,3,4,5], 2) → [[1,2], [3,4], [5]]
    """
    for index in range(0, len(records), size):
        yield records[index : index + size]


def records_by_page(records: List[Dict[str, Any]]) -> Dict[int, List[Dict[str, Any]]]:
    """evidence block을 페이지별로 그룹화하고, 각 페이지 내에서 읽기 순서로 정렬합니다.

    정렬 기준: y0(위→아래) → x0(왼→오른) → id

    Args:
        records: evidence block dict 리스트 (각각 "page"와 "bbox" 키 포함)

    Returns:
        Dict[int, List[dict]] — {페이지번호: [정렬된 evidence block 리스트]}
    """
    grouped: Dict[int, List[Dict[str, Any]]] = {}
    for record in records:
        grouped.setdefault(record["page"], []).append(record)
    return {
        page: sorted(page_records, key=_reading_order_key)
        for page, page_records in sorted(grouped.items())
    }


def _reading_order_key(record: Dict[str, Any]) -> Tuple[float, float, str]:
    """evidence block의 읽기 순서 정렬 키를 반환합니다.

    정렬 기준: (y0, x0, id) — 위에서 아래로, 왼쪽에서 오른쪽으로.
    bbox가 없으면 infinity로 처리 (맨 뒤로).
    """
    bbox = record.get("bbox")
    if not isinstance(bbox, dict):
        return (float("inf"), float("inf"), str(record.get("id", "")))
    return (
        _bbox_number(bbox.get("y0")),
        _bbox_number(bbox.get("x0")),
        str(record.get("id", "")),
    )


def _bbox_number(value: Any) -> float:
    """값을 float으로 변환합니다. 변환 불가능하면 infinity 반환."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("inf")


def dedupe_payloads(items: List[Dict[str, Any]], key: str) -> List[Dict[str, Any]]:
    """dict 리스트에서 특정 키 기준으로 중복을 제거합니다.

    첫 번째 등장한 항목만 유지합니다.

    Args:
        items: dict 리스트
        key:   중복 검사에 사용할 키 (예: "id")

    Returns:
        List[dict] — 중복 제거된 리스트
    """
    output = []
    seen = set()
    for item in items:
        value = item.get(key)
        if value in seen:
            continue
        seen.add(value)
        output.append(item)
    return output


# ═══════════════════════════════════════════════════════════════════════════
# 그래프 노드/엣지 헬퍼
# ═══════════════════════════════════════════════════════════════════════════


def next_numeric_id(items: Iterable[Any], prefix: str) -> int:
    """기존 항목들의 ID에서 최대 번호를 찾아 +1을 반환합니다.

    예: items에 "n_000042", "n_000001"이 있으면 → 43 반환

    Args:
        items:  ID를 가진 항목 리스트 (객체 또는 dict)
        prefix: ID 접두사 (예: "n", "h", "eb")

    Returns:
        int — 다음에 사용할 번호
    """
    max_number = 0
    pattern = re.compile(rf"^{re.escape(prefix)}_(\d+)$")
    for item in items:
        item_id = getattr(item, "id", None)
        if item_id is None and isinstance(item, Mapping):
            item_id = item.get("id")
        match = pattern.match(str(item_id or ""))
        if match:
            max_number = max(max_number, int(match.group(1)))
    return max_number + 1


def surface_key(value: Any) -> str:
    """표면형 매칭용 정규화 키를 생성합니다.

    소문자 + 영숫자/한글만 남기고 나머지 제거.
    예: "Graph Neural Network" → "graphneuralnetwork"
    """
    text = clean_text(value).lower()
    if not text:
        return ""
    return re.sub(r"[^a-z0-9가-힣]+", "", text)


def surface_index(nodes: Iterable[Mapping[str, Any]]) -> Dict[str, str]:
    """노드의 이름/별칭으로 표면형 인덱스를 구축합니다.

    반환값: {surface_key → node_id}
    같은 표면형이면 먼저 등록된 노드가 우선합니다.
    """
    index: Dict[str, str] = {}
    for node in nodes:
        index_node_surfaces(index, node)
    return index


def index_node_surfaces(index: Dict[str, str], node: Mapping[str, Any]) -> None:
    """하나의 노드의 이름/별칭을 표면형 인덱스에 등록합니다."""
    node_id = clean_text(node.get("id", ""))
    if not node_id:
        return
    for value in [node.get("name", ""), *node.get("aliases", [])]:
        key = surface_key(value)
        if key and key not in index:
            index[key] = node_id


def find_surface_node_id(
    surface_to_node_id: Mapping[str, str],
    node: Mapping[str, Any],
) -> str | None:
    """노드의 이름/별칭을 표면형 인덱스에서 검색합니다.

    매칭되는 기존 노드 ID가 있으면 반환, 없으면 None.
    """
    for value in [node.get("name", ""), *node.get("aliases", [])]:
        key = surface_key(value)
        if key in surface_to_node_id:
            return surface_to_node_id[key]
    return None


def merge_node_payload(existing: Dict[str, Any], incoming: Mapping[str, Any]) -> None:
    """기존 노드 dict에 새 노드 정보를 병합합니다 (in-place).

    병합 규칙:
        - aliases: 합집합 (이름 중복 제거)
        - pages: 합집합 (정렬)
        - description: 더 높은 score의 것을 사용
        - score: 둘 중 큰 값
    """
    existing["aliases"] = clean_aliases(
        [*existing.get("aliases", []), incoming.get("name", ""), *incoming.get("aliases", [])],
        existing.get("name", ""),
    )
    existing["pages"] = sorted(set(existing.get("pages", [])) | set(incoming.get("pages", [])))
    incoming_score = normalize_score(incoming.get("score", 0.0))
    if incoming.get("description") and incoming_score > normalize_score(existing.get("score")):
        existing["description"] = incoming["description"]
    existing["score"] = max(normalize_score(existing.get("score")), incoming_score)


def edge_signature(edge: Mapping[str, Any]) -> Tuple[str, Tuple[str, ...], str]:
    """하이퍼엣지의 중복 검사용 시그니처를 생성합니다.

    같은 type + 같은 노드 집합 + 같은 description이면 동일한 엣지로 간주.

    Returns:
        (type, sorted_node_ids, description_surface_key)
    """
    return (
        clean_text(edge.get("type", "relation")),
        tuple(sorted(clean_text(node_id) for node_id in edge.get("nodes", []))),
        surface_key(edge.get("description", "")),
    )


def node_dict(node: Any) -> Dict[str, Any]:
    """노드 객체를 dict로 변환합니다."""
    return {
        "id": node.id,
        "name": node.name,
        "aliases": node.aliases,
        "description": node.description,
        "pages": node.pages,
        "score": node.score,
    }


def edge_dict(edge: Any) -> Dict[str, Any]:
    """하이퍼엣지 객체를 dict로 변환합니다."""
    return {
        "id": edge.id,
        "type": edge.type,
        "description": edge.description,
        "nodes": edge.nodes,
        "pages": edge.pages,
        "score": edge.score,
    }


# ═══════════════════════════════════════════════════════════════════════════
# I/O
# ═══════════════════════════════════════════════════════════════════════════


def write_json(payload: Dict[str, Any], path: Path) -> None:
    """dict를 JSON 파일로 저장합니다."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def write_text(text: str, path: Path) -> None:
    """텍스트를 파일로 저장합니다."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        handle.write(text)

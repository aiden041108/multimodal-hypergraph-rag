"""Evidence Block의 핵심 데이터 모델.

이 모듈은 visual/structural layout crop에서 생성된 evidence block을 담는 구조체를 정의합니다.

데이터 구조 계층:
    EvidenceBlockCollection  — 전체 evidence block 모음
      └── EvidenceBlock      — 하나의 evidence block (crop 단위)

EVIDENCE_TYPES:
    Relational projection이 필요한 visual/structural artifact만 포함:
    - picture, table, code, formula

JSON 구조 (evidence_blocks.json):
    {
        "document_id": "19810010135_979f998ca78b",
        "blocks": [
            {
                "id": "eb_000001",
                "type": "picture",
                "source": "19810010135.pdf:p4",
                "page": 4,
                "crop_path": ".../crop_0001_text.png",
                "bbox": {"x0": 72.0, "y0": 100.0, "x1": 540.0, "y1": 200.0},
                "text": "VLM relational retrieval text",
                "vlm_metadata": {"hyperedges": []}
            }
        ]
    }
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


# Evidence Block으로 보존할 DLA label만 포함 (Docling 원본 label 그대로 사용)
EVIDENCE_TYPES = {
    "code",
    "formula",
    "picture",
    "table",
}


# ═══════════════════════════════════════════════════════════════════════════
# Evidence Block (하나의 crop)
# ═══════════════════════════════════════════════════════════════════════════


@dataclass
class EvidenceBlock:
    """하나의 layout crop에서 생성된 evidence block.

    Attributes:
        id:        고유 ID (예: "eb_000001")
        type:      DLA label (EVIDENCE_TYPES 중 하나)
        source:    출처 식별자 (예: "19810010135.pdf:p4") — hypergraph join key
        page:      1-based 페이지 번호
        crop_path: crop 이미지 파일 경로
        bbox:      crop의 PDF 좌표 {"x0", "y0", "x1", "y1"} (None 가능)
        text:      VLM relational metadata에서 만든 검색용 텍스트
        vlm_metadata: VLM 원본 structured output
        linked_hyperedge_ids: 이 block과 직접 연결된 hyperedge ID 목록
        linked_node_ids:      이 block과 직접 연결된 node ID 목록
    """
    id: str
    type: str
    source: str
    page: int
    crop_path: str
    bbox: Optional[Dict[str, float]]
    text: str = ""
    vlm_metadata: Optional[Dict[str, Any]] = None
    linked_hyperedge_ids: List[str] = field(default_factory=list)
    linked_node_ids: List[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "EvidenceBlock":
        """JSON dict에서 EvidenceBlock를 생성합니다."""
        return cls(
            id=data["id"],
            type=data["type"],
            source=data.get("source", ""),
            page=int(data["page"]),
            crop_path=data.get("crop_path", ""),
            bbox=data.get("bbox"),
            text=data.get("text", ""),
            vlm_metadata=data.get("vlm_metadata"),
            linked_hyperedge_ids=data.get("linked_hyperedge_ids", []),
            linked_node_ids=data.get("linked_node_ids", []),
        )

    def validate(self) -> None:
        """evidence block의 유효성을 검사합니다."""
        if not self.id:
            raise ValueError("EvidenceBlock id must not be empty.")
        if self.page < 1:
            raise ValueError(f"EvidenceBlock '{self.id}' has invalid page: {self.page}")
        if self.type not in EVIDENCE_TYPES:
            raise ValueError(f"Unsupported evidence type for '{self.id}': {self.type}")


# ═══════════════════════════════════════════════════════════════════════════
# Evidence Block Collection (전체 모음)
# ═══════════════════════════════════════════════════════════════════════════


@dataclass
class EvidenceBlockCollection:
    """하나의 문서에 대한 전체 evidence block 모음.

    Attributes:
        document_id: 문서 고유 ID
        blocks:      evidence block 리스트 (List[EvidenceBlock])
    """
    document_id: str
    blocks: List[EvidenceBlock] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "EvidenceBlockCollection":
        """JSON dict에서 EvidenceBlockCollection을 생성합니다."""
        return cls(
            document_id=data["document_id"],
            blocks=[EvidenceBlock.from_dict(item) for item in data.get("blocks", [])],
        )

    @classmethod
    def load(cls, path: str | Path) -> "EvidenceBlockCollection":
        """JSON 파일에서 로드합니다."""
        with Path(path).open("r", encoding="utf-8") as handle:
            return cls.from_dict(json.load(handle))

    def to_dict(self) -> Dict[str, Any]:
        """JSON 직렬화용 dict로 변환합니다."""
        return {
            "document_id": self.document_id,
            "blocks": [asdict(block) for block in self.blocks],
        }

    def save(self, path: str | Path) -> Path:
        """JSON 파일로 저장합니다."""
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as handle:
            json.dump(self.to_dict(), handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        return output_path

    def validate(self) -> None:
        """전체 컬렉션의 유효성을 검사합니다 (중복 ID 검사 포함)."""
        if not self.document_id:
            raise ValueError("EvidenceBlockCollection document_id must not be empty.")

        block_ids = set()
        for block in self.blocks:
            block.validate()
            if block.id in block_ids:
                raise ValueError(f"Duplicate EvidenceBlock id: {block.id}")
            block_ids.add(block.id)

    def to_readable_markdown(self) -> str:
        """사람이 읽기 쉬운 마크다운 형식으로 변환합니다."""
        lines = [
            f"# Evidence Blocks: {self.document_id}",
            "",
            "## Summary",
            "",
            f"- Blocks: {len(self.blocks)}",
            "",
        ]

        current_page = None
        for block in self.blocks:
            if block.page != current_page:
                current_page = block.page
                lines.extend([f"## Page {current_page}", ""])
            lines.extend(_readable_block_lines(block))

        return "\n".join(lines).rstrip() + "\n"


# ═══════════════════════════════════════════════════════════════════════════
# 마크다운 출력 헬퍼
# ═══════════════════════════════════════════════════════════════════════════


def _readable_block_lines(block: EvidenceBlock) -> List[str]:
    """evidence block을 마크다운 줄로 변환합니다."""
    preview = block.text
    if len(preview) > 240:
        preview = preview[:237].rstrip() + "..."

    lines = [
        f"### {block.id}",
        "",
        f"- Type: {block.type}",
        f"- Source: {block.source}",
        f"- Page: {block.page}",
        f"- Crop: {block.crop_path}",
    ]
    if preview:
        lines.append(f"- Text: {preview}")
    if block.linked_node_ids:
        lines.append(f"- Linked nodes: {', '.join(block.linked_node_ids)}")
    if block.linked_hyperedge_ids:
        lines.append(f"- Linked hyperedges: {', '.join(block.linked_hyperedge_ids)}")
    lines.append("")
    return lines

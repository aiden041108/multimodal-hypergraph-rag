"""Evidence Block의 핵심 데이터 모델.

이 모듈은 layout crop에서 생성된 evidence block을 담는 구조체를 정의합니다.

데이터 구조 계층:
    EvidenceBlockCollection  — 전체 evidence block 모음
      └── EvidenceBlock      — 하나의 evidence block (crop 단위)
            └── EvidenceRaw  — crop에서 추출된 원본 텍스트들

EVIDENCE_TYPES:
    DLA로 감지된 layout 영역의 유형:
    - text:            일반 텍스트 문단
    - section_header:  섹션 제목
    - list_item:       목록 항목
    - figure:          그림/다이어그램
    - table:           표
    - caption:         그림/표 캡션
    - page_header:     페이지 머리글
    - page_footer:     페이지 바닥글
    - document_index:  목차
    - layout_region:   기타 (분류 불가)

JSON 구조 (evidence_blocks.json):
    {
        "document_id": "20_gnn_1_769c1133fcfe",
        "blocks": [
            {
                "id": "eb_000001",
                "page": 1,
                "page_id": "page_0001",
                "type": "text",
                "bbox": {"x0": 72.0, "y0": 100.0, "x1": 540.0, "y1": 200.0},
                "page_size": {"width": 612.0, "height": 792.0},
                "crop_path": ".../crop_0001_text.png",
                "page_image_path": ".../page_0001.png",
                "raw": {
                    "docling_text": "Docling이 추출한 텍스트",
                    "ocr_text": "Tesseract OCR 텍스트",
                    "vlm_text": "VLM이 생성한 설명 (figure만)",
                    "table_text": "표 텍스트 (table만)",
                    "source_ref": "dla.texts[0].prov[0]"
                }
            },
            ...
        ]
    }
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

# DLA가 감지할 수 있는 layout 영역 유형 집합
EVIDENCE_TYPES = {
    "caption",
    "document_index",
    "figure",
    "layout_region",
    "list_item",
    "page_footer",
    "page_header",
    "section_header",
    "table",
    "text",
}


# ═══════════════════════════════════════════════════════════════════════════
# 원본 텍스트 (crop에서 추출된 데이터)
# ═══════════════════════════════════════════════════════════════════════════


@dataclass
class EvidenceRaw:
    """crop에서 추출된 원본 텍스트들을 담는 구조체.

    하나의 crop에서 여러 방법으로 텍스트를 추출할 수 있으며,
    각 방법의 결과를 별도 필드에 저장합니다.

    Attributes:
        docling_text: Docling DLA가 추출한 텍스트 (PDF 임베딩 텍스트)
        ocr_text:     Tesseract OCR로 추출한 텍스트 (text류 crop만)
        vlm_text:     VLM(LLM)이 생성한 이미지 설명 (figure류 crop만)
        table_text:   Docling이 파싱한 표 텍스트 (table crop만)
        source_ref:   DLA 구조 내 위치 (예: "dla.texts[0].prov[0]")
    """
    docling_text: str = ""
    ocr_text: str = ""
    vlm_text: str = ""
    table_text: str = ""
    source_ref: str = ""

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "EvidenceRaw":
        """JSON dict에서 EvidenceRaw를 생성합니다."""
        return cls(
            docling_text=data.get("docling_text", ""),
            ocr_text=data.get("ocr_text", ""),
            vlm_text=data.get("vlm_text", ""),
            table_text=data.get("table_text", ""),
            source_ref=data.get("source_ref", ""),
        )


# ═══════════════════════════════════════════════════════════════════════════
# Evidence Block (하나의 crop)
# ═══════════════════════════════════════════════════════════════════════════


@dataclass
class EvidenceBlock:
    """하나의 layout crop에서 생성된 evidence block.

    crop 이미지의 위치, 유형, 추출된 텍스트 등을 포함합니다.

    Attributes:
        id:              고유 ID (예: "eb_000001")
        page:            1-based 페이지 번호
        page_id:         corpus 전역 페이지 ID (예: "page_0044")
        source_document_id: 원본 PDF document_id
        source_dir:      parsed_pages/<corpus_id> 아래 PDF별 디렉토리 이름
        source_pdf:      원본 PDF 경로
        source_pdf_name: 원본 PDF 파일명
        source_page:     원본 PDF 내 페이지 번호
        type:            EVIDENCE_TYPES 중 하나 (text, figure, table 등)
        bbox:            crop의 PDF 좌표 {"x0", "y0", "x1", "y1"} (None 가능)
        page_size:       페이지 크기 {"width", "height"} (None 가능)
        crop_path:       crop 이미지 파일 경로
        page_image_path: 전체 페이지 이미지 경로
        raw:             추출된 원본 텍스트들 (EvidenceRaw)
    """
    id: str
    page: int
    page_id: str
    type: str
    bbox: Optional[Dict[str, float]]
    page_size: Optional[Dict[str, float]]
    crop_path: str
    page_image_path: str
    source_document_id: str = ""
    source_dir: str = ""
    source_pdf: str = ""
    source_pdf_name: str = ""
    source_page: int = 0
    raw: EvidenceRaw = field(default_factory=EvidenceRaw)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "EvidenceBlock":
        """JSON dict에서 EvidenceBlock를 생성합니다."""
        return cls(
            id=data["id"],
            page=int(data["page"]),
            page_id=data["page_id"],
            type=data["type"],
            bbox=data.get("bbox"),
            page_size=data.get("page_size"),
            crop_path=data.get("crop_path", ""),
            page_image_path=data.get("page_image_path", ""),
            source_document_id=data.get("source_document_id", ""),
            source_dir=data.get("source_dir", ""),
            source_pdf=data.get("source_pdf", ""),
            source_pdf_name=data.get("source_pdf_name", ""),
            source_page=int(data.get("source_page", 0)),
            raw=EvidenceRaw.from_dict(data.get("raw", {})),
        )

    def validate(self) -> None:
        """evidence block의 유효성을 검사합니다."""
        if not self.id:
            raise ValueError("EvidenceBlock id must not be empty.")
        if self.page < 1:
            raise ValueError(f"EvidenceBlock '{self.id}' has invalid page: {self.page}")
        if not self.page_id:
            raise ValueError(f"EvidenceBlock '{self.id}' must have a page_id.")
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
    # 가장 적합한 텍스트를 미리보기로 사용 (우선순위: docling > ocr > table > vlm)
    preview = (
        block.raw.docling_text
        or block.raw.ocr_text
        or block.raw.table_text
        or block.raw.vlm_text
    )
    if len(preview) > 240:
        preview = preview[:237].rstrip() + "..."

    lines = [
        f"### {block.id}",
        "",
        f"- Type: {block.type}",
        f"- Page: {block.page_id}",
        f"- Crop: {block.crop_path}",
        f"- Source: {block.raw.source_ref}",
    ]
    if block.source_pdf_name:
        lines.append(f"- Source PDF: {block.source_pdf_name}, page {block.source_page}")
    if preview:
        lines.append(f"- Raw: {preview}")
    lines.append("")
    return lines

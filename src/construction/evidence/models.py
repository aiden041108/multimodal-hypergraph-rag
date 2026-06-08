"""Data models for raw Evidence Blocks."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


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


@dataclass
class EvidenceRaw:
    docling_text: str = ""
    ocr_text: str = ""
    vlm_text: str = ""
    table_text: str = ""
    source_ref: str = ""

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "EvidenceRaw":
        return cls(
            docling_text=data.get("docling_text", ""),
            ocr_text=data.get("ocr_text", ""),
            vlm_text=data.get("vlm_text", ""),
            table_text=data.get("table_text", ""),
            source_ref=data.get("source_ref", ""),
        )


@dataclass
class EvidenceBlock:
    id: str
    page: int
    page_id: str
    type: str
    bbox: Optional[Dict[str, float]]
    page_size: Optional[Dict[str, float]]
    crop_path: str
    page_image_path: str
    raw: EvidenceRaw = field(default_factory=EvidenceRaw)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "EvidenceBlock":
        return cls(
            id=data["id"],
            page=int(data["page"]),
            page_id=data["page_id"],
            type=data["type"],
            bbox=data.get("bbox"),
            page_size=data.get("page_size"),
            crop_path=data.get("crop_path", ""),
            page_image_path=data.get("page_image_path", ""),
            raw=EvidenceRaw.from_dict(data.get("raw", {})),
        )

    def validate(self) -> None:
        if not self.id:
            raise ValueError("EvidenceBlock id must not be empty.")
        if self.page < 1:
            raise ValueError(f"EvidenceBlock '{self.id}' has invalid page: {self.page}")
        if not self.page_id:
            raise ValueError(f"EvidenceBlock '{self.id}' must have a page_id.")
        if self.type not in EVIDENCE_TYPES:
            raise ValueError(f"Unsupported evidence type for '{self.id}': {self.type}")


@dataclass
class EvidenceBlockCollection:
    document_id: str
    blocks: List[EvidenceBlock] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "EvidenceBlockCollection":
        return cls(
            document_id=data["document_id"],
            blocks=[EvidenceBlock.from_dict(item) for item in data.get("blocks", [])],
        )

    @classmethod
    def load(cls, path: str | Path) -> "EvidenceBlockCollection":
        with Path(path).open("r", encoding="utf-8") as handle:
            return cls.from_dict(json.load(handle))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "document_id": self.document_id,
            "blocks": [asdict(block) for block in self.blocks],
        }

    def save(self, path: str | Path) -> Path:
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as handle:
            json.dump(self.to_dict(), handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        return output_path

    def validate(self) -> None:
        if not self.document_id:
            raise ValueError("EvidenceBlockCollection document_id must not be empty.")

        block_ids = set()
        for block in self.blocks:
            block.validate()
            if block.id in block_ids:
                raise ValueError(f"Duplicate EvidenceBlock id: {block.id}")
            block_ids.add(block.id)

    def to_readable_markdown(self) -> str:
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


def _readable_block_lines(block: EvidenceBlock) -> List[str]:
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
        f"- Crop: {block.crop_path}",
        f"- Source: {block.raw.source_ref}",
    ]
    if preview:
        lines.append(f"- Raw: {preview}")
    lines.append("")
    return lines

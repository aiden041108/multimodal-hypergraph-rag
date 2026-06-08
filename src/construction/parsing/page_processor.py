"""Page-first parsing for technical PDF manuals.

This module implements the intended parsing stage:

PDF manual
  -> one directory per page
  -> embedded text as text.txt, without OCR
  -> full-page PNG for visual inspection
  -> Docling DLA/layout output and crop PNGs under crops/
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Dict, List, Optional, Tuple

import fitz
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import (
    AcceleratorDevice,
    AcceleratorOptions,
    PdfPipelineOptions,
)
from docling.document_converter import DocumentConverter, PdfFormatOption

from .io import ensure_directory, stable_document_id, write_json, write_text


@dataclass
class PageOutput:
    page_number: int
    page_dir: Path
    crops_dir: Path
    text_path: Path
    dla_path: Path
    png_path: Optional[Path] = None
    crop_paths: List[Path] = field(default_factory=list)


@dataclass
class ManualParseResult:
    document_id: str
    source_pdf: Path
    output_root: Path
    pages: List[PageOutput] = field(default_factory=list)


def process_manual_pages(
    pdf_path: str,
    output_dir: str = "data/parsed_pages",
    page_numbers: Optional[List[int]] = None,
    png_dpi: int = 150,
) -> ManualParseResult:
    """Split a manual into per-page outputs.

    Text extraction uses PyMuPDF's embedded-text extraction. It does not OCR
    scanned pages. If a page has no embedded text, the corresponding .txt file
    will be empty except for a trailing newline.
    """

    source_pdf = Path(pdf_path)
    _validate_pdf_path(source_pdf)

    document_id = stable_document_id(source_pdf)
    output_root = ensure_directory(Path(output_dir) / document_id)

    converter = _build_docling_converter()
    pages: List[PageOutput] = []

    with fitz.open(str(source_pdf)) as pdf, TemporaryDirectory() as temp_dir:
        selected_indices = _selected_page_indices(len(pdf), page_numbers)
        for page_index in selected_indices:
            page_number = page_index + 1
            page_stem = f"page_{page_number:04d}"
            page = pdf.load_page(page_index)

            page_dir = ensure_directory(output_root / page_stem)
            crops_dir = ensure_directory(page_dir / "crops")

            page_pdf_path = Path(temp_dir) / f"{page_stem}.pdf"
            _write_single_page_pdf(pdf, page_index, page_pdf_path)

            text_path = page_dir / "text.txt"
            write_text(page.get_text("text") or "", text_path)

            png_path = page_dir / f"{page_stem}.png"
            _write_page_png(page, png_path, png_dpi)

            dla_path = crops_dir / "dla.json"
            dla_payload = _convert_page_with_docling(
                converter=converter,
                page_pdf_path=page_pdf_path,
                source_pdf=source_pdf,
                document_id=document_id,
                page_number=page_number,
            )
            crop_metadata = _write_dla_crop_pngs(
                page=page,
                dla_payload=dla_payload["dla"],
                crops_dir=crops_dir,
                png_dpi=png_dpi,
            )
            dla_payload["crop_pngs"] = crop_metadata
            write_json(dla_payload, dla_path)

            pages.append(
                PageOutput(
                    page_number=page_number,
                    page_dir=page_dir,
                    crops_dir=crops_dir,
                    text_path=text_path,
                    dla_path=dla_path,
                    png_path=png_path,
                    crop_paths=[Path(item["path"]) for item in crop_metadata],
                )
            )

    return ManualParseResult(
        document_id=document_id,
        source_pdf=source_pdf,
        output_root=output_root,
        pages=pages,
    )


def _build_docling_converter() -> DocumentConverter:
    pipeline_options = PdfPipelineOptions()
    pipeline_options.do_ocr = False
    pipeline_options.accelerator_options = AcceleratorOptions(
        device=_select_accelerator_device(),
    )
    return DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(
                pipeline_options=pipeline_options,
            )
        }
    )


def _select_accelerator_device() -> AcceleratorDevice:
    try:
        import torch

        if torch.cuda.is_available():
            return AcceleratorDevice.CUDA
    except ImportError:
        pass

    return AcceleratorDevice.CPU


def _validate_pdf_path(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {path}")
    if path.suffix.lower() != ".pdf":
        raise ValueError(f"Expected a .pdf file, got: {path}")


def _selected_page_indices(
    page_count: int,
    page_numbers: Optional[List[int]],
) -> List[int]:
    if page_numbers is None:
        return list(range(page_count))

    selected = []
    for page_number in page_numbers:
        if page_number < 1 or page_number > page_count:
            raise ValueError(
                f"Page {page_number} is outside the valid range 1-{page_count}."
            )
        selected.append(page_number - 1)
    return selected


def _write_single_page_pdf(
    source_pdf: Any,
    page_index: int,
    output_path: Path,
) -> None:
    single_page_pdf = fitz.open()
    try:
        single_page_pdf.insert_pdf(
            source_pdf,
            from_page=page_index,
            to_page=page_index,
        )
        single_page_pdf.save(str(output_path))
    finally:
        single_page_pdf.close()


def _write_page_png(page: Any, output_path: Path, png_dpi: int) -> None:
    scale = png_dpi / 72.0
    matrix = fitz.Matrix(scale, scale)
    pixmap = page.get_pixmap(matrix=matrix, alpha=False)
    pixmap.save(str(output_path))


def _convert_page_with_docling(
    converter: Any,
    page_pdf_path: Path,
    source_pdf: Path,
    document_id: str,
    page_number: int,
) -> Dict[str, Any]:
    result = converter.convert(str(page_pdf_path))
    docling_document = result.document

    return {
        "document_id": document_id,
        "source_pdf": str(source_pdf),
        "source_page_pdf": str(page_pdf_path),
        "page_number": page_number,
        "parser": "docling",
        "ocr_policy": "disabled_when_supported",
        "dla": _export_docling_document(docling_document),
    }


def _export_docling_document(docling_document: object) -> Dict[str, Any]:
    return docling_document.export_to_dict()


def _write_dla_crop_pngs(
    page: Any,
    dla_payload: Dict[str, Any],
    crops_dir: Path,
    png_dpi: int,
) -> List[Dict[str, Any]]:
    scale = png_dpi / 72.0
    matrix = fitz.Matrix(scale, scale)
    crop_metadata: List[Dict[str, Any]] = []
    seen: set = set()

    for candidate in _iter_bbox_candidates(dla_payload):
        rect = _candidate_to_page_rect(page, candidate)
        if rect is None:
            continue

        key = (
            round(rect.x0, 2),
            round(rect.y0, 2),
            round(rect.x1, 2),
            round(rect.y1, 2),
        )
        if key in seen:
            continue
        seen.add(key)

        label = _safe_label(candidate.get("label") or "region")
        crop_index = len(crop_metadata) + 1
        crop_path = crops_dir / f"crop_{crop_index:04d}_{label}.png"
        pixmap = page.get_pixmap(matrix=matrix, clip=rect, alpha=False)
        pixmap.save(str(crop_path))

        crop_metadata.append(
            {
                "index": crop_index,
                "path": str(crop_path),
                "label": candidate.get("label") or "region",
                "bbox": {
                    "x0": rect.x0,
                    "y0": rect.y0,
                    "x1": rect.x1,
                    "y1": rect.y1,
                    "coordinate_system": "pdf_points_top_left",
                },
                "source_path": candidate.get("source_path"),
            }
        )

    return crop_metadata


def _iter_bbox_candidates(
    payload: Any,
    source_path: str = "dla",
    inherited_label: Optional[str] = None,
) -> List[Dict[str, Any]]:
    candidates: List[Dict[str, Any]] = []

    if isinstance(payload, dict):
        label = _label_from_payload(payload) or inherited_label
        bbox_payload = _find_bbox_payload(payload)
        if bbox_payload is not None:
            candidates.append(
                {
                    "bbox": bbox_payload,
                    "parent": payload,
                    "label": label,
                    "source_path": source_path,
                }
            )

        for key, value in payload.items():
            candidates.extend(
                _iter_bbox_candidates(
                    value,
                    source_path=f"{source_path}.{key}",
                    inherited_label=label,
                )
            )
        return candidates

    if isinstance(payload, list):
        for index, item in enumerate(payload):
            candidates.extend(
                _iter_bbox_candidates(
                    item,
                    source_path=f"{source_path}[{index}]",
                    inherited_label=inherited_label,
                )
            )

    return candidates


def _find_bbox_payload(payload: Dict[str, Any]) -> Optional[Any]:
    for key in ("bbox", "bounding_box", "box"):
        if key in payload:
            return payload[key]
    if _extract_bbox_values(payload) is not None:
        return payload
    return None


def _candidate_to_page_rect(page: Any, candidate: Dict[str, Any]) -> Optional[Any]:
    bbox_payload = candidate["bbox"]
    values = _extract_bbox_values(bbox_payload)
    if values is None:
        return None

    x0, y0, x1, y1 = values
    left = min(x0, x1)
    right = max(x0, x1)

    origin = _bbox_origin(bbox_payload, candidate.get("parent"))
    if "bottom" in origin.lower():
        top = page.rect.height - max(y0, y1)
        bottom = page.rect.height - min(y0, y1)
    else:
        top = min(y0, y1)
        bottom = max(y0, y1)

    rect = fitz.Rect(left, top, right, bottom) & page.rect
    if rect.width < 2 or rect.height < 2:
        return None
    return rect


def _extract_bbox_values(payload: Any) -> Optional[Tuple[float, float, float, float]]:
    if isinstance(payload, (list, tuple)) and len(payload) == 4:
        return tuple(float(value) for value in payload)

    if not isinstance(payload, dict):
        return None

    key_sets = (
        ("l", "t", "r", "b"),
        ("left", "top", "right", "bottom"),
        ("x0", "y0", "x1", "y1"),
    )
    for keys in key_sets:
        if all(key in payload for key in keys):
            return tuple(float(payload[key]) for key in keys)
    return None


def _bbox_origin(bbox_payload: Any, parent_payload: Optional[Dict[str, Any]]) -> str:
    for payload in (bbox_payload, parent_payload):
        if not isinstance(payload, dict):
            continue
        for key in ("coord_origin", "coordinate_origin", "origin"):
            value = payload.get(key)
            if value is not None:
                return str(value)
    return "top_left"


def _label_from_payload(payload: Dict[str, Any]) -> Optional[str]:
    for key in ("label", "type", "name", "category"):
        value = payload.get(key)
        if value:
            return str(value)
    self_ref = payload.get("self_ref")
    if self_ref:
        return str(self_ref).strip("#/").split("/")[-1]
    return None


def _safe_label(value: str) -> str:
    cleaned = "".join(char.lower() if char.isalnum() else "_" for char in value)
    cleaned = "_".join(part for part in cleaned.split("_") if part)
    return cleaned[:40] or "region"

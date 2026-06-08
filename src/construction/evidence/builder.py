"""Build raw Evidence Blocks from parsed page outputs."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from src.construction._logging import RunReport

from .models import EvidenceBlock, EvidenceBlockCollection, EvidenceRaw

OCR_EXCLUDED_TYPES = {"figure"}
VLM_INCLUDED_TYPES = {"figure"}


def build_evidence_blocks_from_parsed_pages(
    parsed_dir: str | Path,
    output_dir: str | Path,
    *,
    use_ocr: bool = True,
    ocr_lang: str = "eng",
    use_vlm: bool = True,
    vlm_model: Optional[str] = None,
) -> Path:
    parsed_root = Path(parsed_dir)
    document_id = parsed_root.name
    output_root = Path(output_dir) / document_id
    report = RunReport(output_root, "Evidence Block Construction")

    if use_ocr and shutil.which("tesseract") is None:
        error = RuntimeError(
            "OCR requested, but tesseract was not found. Install tesseract or rerun with --no-ocr."
        )
        report.error(
            stage="evidence_setup",
            item_id=document_id,
            error=error,
            handled=False,
        )
        report.write_summary()
        raise error
    if use_vlm and not vlm_model:
        error = ValueError("VLM requested, but no VLM model was provided.")
        report.error(
            stage="evidence_setup",
            item_id=document_id,
            error=error,
            handled=False,
        )
        report.write_summary()
        raise error

    collection = EvidenceBlockCollection(document_id=document_id)
    next_block_number = 1

    page_dirs = _iter_page_dirs(parsed_root)
    print(
        f"Building Evidence Blocks: document={document_id}, pages={len(page_dirs)}, "
        f"ocr={'on' if use_ocr else 'off'}, ocr_lang={ocr_lang}, "
        f"vlm={'on' if use_vlm else 'off'}, vlm_model={vlm_model or ''}",
        flush=True,
    )

    for page_index, page_dir in enumerate(page_dirs, start=1):
        try:
            blocks = _blocks_from_page(
                page_dir=page_dir,
                start_index=next_block_number,
                use_ocr=use_ocr,
                ocr_lang=ocr_lang,
                use_vlm=use_vlm,
                vlm_model=vlm_model,
                report=report,
            )
        except Exception as error:
            print(
                f"[{page_index}/{len(page_dirs)}] {page_dir.name}: failed; page skipped",
                flush=True,
            )
            report.error(
                stage="evidence_page",
                item_id=page_dir.name,
                error=error,
                handled=True,
            )
            continue
        collection.blocks.extend(blocks)
        next_block_number += len(blocks)
        print(
            f"[{page_index}/{len(page_dirs)}] {page_dir.name}: "
            f"{len(blocks)} evidence blocks",
            flush=True,
        )
        report.success(
            stage="evidence_page",
            item_id=page_dir.name,
            message="Page evidence blocks built.",
            evidence_blocks=len(blocks),
        )

    try:
        collection.validate()
    except Exception as error:
        report.error(
            stage="evidence_validation",
            item_id=document_id,
            error=error,
            handled=False,
            evidence_blocks=len(collection.blocks),
        )
        report.write_summary()
        raise

    output_path = output_root / "evidence_blocks.json"
    collection.save(output_path)

    readable_path = output_root / "readable_evidence_blocks.md"
    _write_text(collection.to_readable_markdown(), readable_path)

    print(f"Done: evidence_blocks={len(collection.blocks)}", flush=True)
    report.write_summary()
    return output_path


def _blocks_from_page(
    page_dir: Path,
    start_index: int,
    use_ocr: bool,
    ocr_lang: str,
    use_vlm: bool,
    vlm_model: Optional[str],
    report: RunReport,
) -> List[EvidenceBlock]:
    page_number = _page_number_from_dir(page_dir)
    page_id = page_dir.name
    page_image_path = page_dir / f"{page_id}.png"
    dla_path = page_dir / "crops" / "dla.json"
    if not dla_path.exists():
        raise FileNotFoundError(f"Missing DLA payload: {dla_path}")

    payload = _read_json(dla_path)
    dla = payload["dla"]
    page_size = _page_size(dla)

    blocks = []
    for local_index, crop in enumerate(_sorted_crops(payload.get("crop_pngs", []))):
        block_id = f"eb_{start_index + local_index:06d}"
        source_ref = crop.get("source_path", "")
        item, item_kind = _resolve_source(dla, source_ref)
        evidence_type = _evidence_type(crop.get("label", ""), item_kind)
        crop_path = _resolve_crop_path(page_dir, crop.get("path", ""))
        bbox = _bbox(crop.get("bbox"))

        docling_text = _docling_text(item)
        table_text = _table_text(item, item_kind)
        ocr_text = ""
        if use_ocr and evidence_type not in OCR_EXCLUDED_TYPES and crop_path:
            try:
                ocr_text = _run_tesseract(crop_path, ocr_lang)
            except Exception as error:
                report.error(
                    stage="evidence_ocr",
                    item_id=block_id,
                    error=error,
                    handled=True,
                    page_id=page_id,
                    crop_path=str(crop_path),
                    source_ref=source_ref,
                )
        vlm_text = ""
        if use_vlm and evidence_type in VLM_INCLUDED_TYPES and crop_path:
            from .vlm import describe_visual_evidence

            try:
                vlm_text = describe_visual_evidence(
                    crop_path=crop_path,
                    page_image_path=page_image_path,
                    bbox=bbox,
                    page_size=page_size,
                    source_ref=source_ref,
                    model=vlm_model,
                )
                report.success(
                    stage="evidence_vlm",
                    item_id=block_id,
                    message="VLM description generated.",
                    page_id=page_id,
                    crop_path=str(crop_path),
                    text_chars=len(vlm_text),
                )
            except Exception as error:
                report.error(
                    stage="evidence_vlm",
                    item_id=block_id,
                    error=error,
                    handled=True,
                    page_id=page_id,
                    crop_path=str(crop_path),
                    source_ref=source_ref,
                )

        raw = EvidenceRaw(
            docling_text=docling_text,
            ocr_text=ocr_text,
            vlm_text=vlm_text,
            table_text=table_text,
            source_ref=source_ref,
        )
        block = EvidenceBlock(
            id=block_id,
            page=page_number,
            page_id=page_id,
            type=evidence_type,
            bbox=bbox,
            page_size=page_size,
            crop_path=str(crop_path) if crop_path else "",
            page_image_path=str(page_image_path),
            raw=raw,
        )
        blocks.append(block)

    return blocks


def _iter_page_dirs(parsed_root: Path) -> List[Path]:
    if not parsed_root.exists():
        raise FileNotFoundError(f"Parsed directory not found: {parsed_root}")

    page_dirs = [path for path in sorted(parsed_root.glob("page_*")) if path.is_dir()]
    if not page_dirs:
        raise ValueError(f"No page_* directories found under: {parsed_root}")
    return page_dirs


def _sorted_crops(crops: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return sorted(crops, key=lambda item: int(item.get("index", 0)))


def _resolve_crop_path(page_dir: Path, raw_path: str) -> Optional[Path]:
    if not raw_path:
        return None
    path = Path(raw_path)
    if path.is_absolute():
        return path
    return page_dir / "crops" / path.name


def _read_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _write_text(text: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        handle.write(text)


def _page_number_from_dir(page_dir: Path) -> int:
    match = re.fullmatch(r"page_(\d+)", page_dir.name)
    if match is None:
        raise ValueError(f"Invalid page directory name: {page_dir.name}")
    return int(match.group(1))


def _page_size(dla: Dict[str, Any]) -> Optional[Dict[str, float]]:
    pages = dla.get("pages", {})
    if not pages:
        return None
    first_page = next(iter(pages.values()))
    size = first_page.get("size", {})
    if not size:
        return None
    return {
        "width": float(size.get("width", 0.0)),
        "height": float(size.get("height", 0.0)),
    }


def _bbox(payload: Optional[Dict[str, Any]]) -> Optional[Dict[str, float]]:
    if not payload:
        return None
    return {
        "x0": float(payload.get("x0", 0.0)),
        "y0": float(payload.get("y0", 0.0)),
        "x1": float(payload.get("x1", 0.0)),
        "y1": float(payload.get("y1", 0.0)),
    }


def _resolve_source(dla: Dict[str, Any], source_ref: str) -> Tuple[Dict[str, Any], str]:
    match = re.fullmatch(r"dla\.(texts|tables|pictures)\[(\d+)\]\.prov\[\d+\]", source_ref)
    if match is not None:
        collection_name, index = match.groups()
        return dla.get(collection_name, [])[int(index)], collection_name[:-1]

    match = re.fullmatch(
        r"dla\.tables\[(\d+)\]\.data\.table_cells\[(\d+)\]",
        source_ref,
    )
    if match is not None:
        table_index, cell_index = match.groups()
        table = dla.get("tables", [])[int(table_index)]
        cells = table.get("data", {}).get("table_cells", [])
        return cells[int(cell_index)], "table_cell"

    return {}, "unknown"


def _evidence_type(label: str, item_kind: str) -> str:
    normalized = label.strip().lower() or item_kind
    mapping = {
        "picture": "figure",
        "text": "text",
        "section_header": "section_header",
        "list_item": "list_item",
        "caption": "caption",
        "table": "table",
        "table_cell": "table",
        "page_header": "page_header",
        "page_footer": "page_footer",
        "document_index": "document_index",
    }
    return mapping.get(normalized, "layout_region")


def _docling_text(item: Dict[str, Any]) -> str:
    for key in ("text", "orig"):
        value = item.get(key)
        if isinstance(value, str) and value.strip():
            return _clean_text(value)
    return ""


def _table_text(item: Dict[str, Any], item_kind: str) -> str:
    if item_kind == "table_cell":
        return _clean_text(item.get("text", ""))
    if item_kind != "table":
        return ""

    cells = item.get("data", {}).get("table_cells", [])
    if not cells:
        return ""
    return _table_cells_to_text(cells)


def _table_cells_to_text(cells: List[Dict[str, Any]]) -> str:
    rows: Dict[int, Dict[int, str]] = {}
    max_col = 0
    for cell in cells:
        row = int(cell.get("start_row_offset_idx", 0))
        col = int(cell.get("start_col_offset_idx", 0))
        rows.setdefault(row, {})[col] = _clean_text(cell.get("text", ""))
        max_col = max(max_col, col)

    lines = []
    for row_index in sorted(rows):
        row = rows[row_index]
        values = [row.get(col_index, "") for col_index in range(max_col + 1)]
        if any(values):
            lines.append(" | ".join(values))
    return "\n".join(lines)


def _run_tesseract(image_path: Path, ocr_lang: str) -> str:
    result = subprocess.run(
        ["tesseract", str(image_path), "stdout", "-l", ocr_lang, "--psm", "6"],
        check=True,
        capture_output=True,
        text=True,
    )
    return _clean_text(result.stdout)


def _clean_text(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value)).strip()

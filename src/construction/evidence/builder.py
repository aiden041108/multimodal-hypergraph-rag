"""파싱 결과에서 Evidence Block을 구축하는 메인 빌더 모듈.

이 모듈은 파이프라인의 세 번째 단계(Stage 2-2: Evidence Blocks)를 담당합니다.

전체 처리 흐름:
    data/parsed_pages/<doc_id>/<source_dir>/page_NNNN/crops/
      ├── dla.json          ← DLA 분석 결과 (crop 메타데이터)
      ├── crop_0001_text.png
      ├── crop_0002_picture.png
      └── ...
        ↓
    각 crop에 대해:
        - text류  → Tesseract OCR
        - figure류 → VLM (LLM vision)
        - table류  → Docling 표 파싱
        ↓
    data/evidence_blocks/<doc_id>/
      ├── evidence_blocks.json       ← 핵심 출력
      └── readable_evidence_blocks.md

crop 유형별 텍스트 추출 방법:
    ┌────────────────┬──────────┬─────┬─────────────┐
    │ evidence type  │ Docling  │ OCR │ VLM         │
    ├────────────────┼──────────┼─────┼─────────────┤
    │ text           │ ✓        │ ✓   │ ✗           │
    │ section_header │ ✓        │ ✓   │ ✗           │
    │ list_item      │ ✓        │ ✓   │ ✗           │
    │ caption        │ ✓        │ ✓   │ ✗           │
    │ table          │ ✓ (표)   │ ✓   │ ✗           │
    │ figure         │ ✓        │ ✗   │ ✓ (이미지)  │
    │ page_header    │ ✓        │ ✓   │ ✗           │
    │ page_footer    │ ✓        │ ✓   │ ✗           │
    └────────────────┴──────────┴─────┴─────────────┘
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from src.construction._logging import RunReport

from .models import EvidenceBlock, EvidenceBlockCollection, EvidenceRaw

# figure 유형은 OCR 제외 (이미지에 OCR을 돌리면 노이즈가 많음)
OCR_EXCLUDED_TYPES = {"figure"}
# figure 유형만 VLM 대상 (텍스트류는 OCR이면 충분)
VLM_INCLUDED_TYPES = {"figure"}


# ═══════════════════════════════════════════════════════════════════════════
# 메인 빌드 함수
# ═══════════════════════════════════════════════════════════════════════════


def build_evidence_blocks_from_parsed_pages(
    parsed_dir: str | Path,
    output_dir: str | Path,
    *,
    use_ocr: bool = True,
    ocr_lang: str = "eng",
    use_vlm: bool = True,
    vlm_model: Optional[str] = None,
) -> Path:
    """파싱된 페이지 crop들에서 Evidence Block을 구축합니다.

    각 페이지의 DLA 결과(dla.json)를 읽고, 각 crop에 대해
    OCR 또는 VLM을 적용하여 텍스트를 추출합니다.

    Args:
        parsed_dir: 파싱 결과 디렉토리 (예: data/parsed_pages/<doc_id>)
        output_dir: 출력 디렉토리 (예: data/evidence_blocks)
        use_ocr:    Tesseract OCR 사용 여부 (기본: True)
        ocr_lang:   OCR 언어 (기본: "eng")
        use_vlm:    VLM 사용 여부 (기본: True)
        vlm_model:  VLM 모델명 (use_vlm=True일 때 필수)

    Returns:
        Path — evidence_blocks.json 경로
    """
    parsed_root = Path(parsed_dir)
    document_id = parsed_root.name
    output_root = Path(output_dir) / document_id
    report = RunReport(output_root, "Evidence Block Construction")

    # Tesseract 바이너리 존재 여부 확인
    if use_ocr and shutil.which("tesseract") is None:
        error = RuntimeError(
            "OCR requested, but tesseract was not found. Install tesseract before running evidence construction."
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
    next_block_number = 1  # evidence block ID의 시작 번호

    page_dirs = _iter_page_dirs(parsed_root)
    print(
        f"Building Evidence Blocks: document={document_id}, pages={len(page_dirs)}, "
        f"ocr={'on' if use_ocr else 'off'}, ocr_lang={ocr_lang}, "
        f"vlm={'on' if use_vlm else 'off'}, vlm_model={vlm_model or ''}",
        flush=True,
    )

    # ── 페이지 반복 처리 ─────────────────────────────────────────────
    for page_index, page_dir in enumerate(page_dirs, start=1):
        page_label = _page_label(page_dir)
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
            # 페이지 전체 실패 → 건너뛰고 에러 기록
            print(
                f"[{page_index}/{len(page_dirs)}] {page_label}: failed; page skipped",
                flush=True,
            )
            report.error(
                stage="evidence_page",
                item_id=page_label,
                error=error,
                handled=True,
            )
            continue
        collection.blocks.extend(blocks)
        next_block_number += len(blocks)
        print(
            f"[{page_index}/{len(page_dirs)}] {page_label}: "
            f"{len(blocks)} evidence blocks",
            flush=True,
        )
        report.success(
            stage="evidence_page",
            item_id=page_label,
            message="Page evidence blocks built.",
            evidence_blocks=len(blocks),
        )

    # ── 유효성 검사 + 저장 ────────────────────────────────────────────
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


# ═══════════════════════════════════════════════════════════════════════════
# 페이지 단위 처리
# ═══════════════════════════════════════════════════════════════════════════


def _blocks_from_page(
    page_dir: Path,
    start_index: int,
    use_ocr: bool,
    ocr_lang: str,
    use_vlm: bool,
    vlm_model: Optional[str],
    report: RunReport,
) -> List[EvidenceBlock]:
    """한 페이지의 모든 crop에서 evidence block을 생성합니다.

    처리 흐름 (crop당):
        1. DLA 메타데이터에서 crop 정보(label, bbox, source_ref) 읽기
        2. Docling 텍스트 추출 (DLA에 임베딩된 텍스트)
        3. OCR 적용 (text류 crop만, figure 제외)
        4. VLM 적용 (figure류 crop만)
        5. EvidenceBlock 생성

    Args:
        page_dir:     페이지 디렉토리 (예: .../page_0001/)
        start_index:  이 페이지의 첫 evidence block 번호
        use_ocr:      OCR 사용 여부
        ocr_lang:     OCR 언어
        use_vlm:      VLM 사용 여부
        vlm_model:    VLM 모델명
        report:       실행 로그 기록용

    Returns:
        List[EvidenceBlock] — 이 페이지에서 생성된 evidence block 리스트
    """
    local_page_number = _page_number_from_dir(page_dir)
    local_page_id = page_dir.name
    source = _read_page_source_metadata(page_dir, local_page_number)
    page_number = int(source.get("global_page_number", local_page_number))
    page_id = source.get("global_page_id", f"page_{page_number:04d}")
    page_image_path = page_dir / f"{local_page_id}.png"

    # DLA 결과 읽기
    dla_path = page_dir / "crops" / "dla.json"
    if not dla_path.exists():
        raise FileNotFoundError(f"Missing DLA payload: {dla_path}")

    payload = _read_json(dla_path)
    dla = payload["dla"]
    page_size = _page_size(dla)

    blocks = []
    # crop을 인덱스 순서대로 처리
    for local_index, crop in enumerate(_sorted_crops(payload.get("crop_pngs", []))):
        block_id = f"eb_{start_index + local_index:06d}"  # 예: "eb_000042"
        source_ref = crop.get("source_path", "")

        # DLA 구조에서 해당 crop의 원본 데이터 참조
        item, item_kind = _resolve_source(dla, source_ref)
        # label을 EVIDENCE_TYPES로 매핑 (예: "picture" → "figure")
        evidence_type = _evidence_type(crop.get("label", ""), item_kind)
        crop_path = _resolve_crop_path(page_dir, crop.get("path", ""))
        bbox = _bbox(crop.get("bbox"))

        # ── 텍스트 추출 (3가지 방법) ──

        # 1. Docling 텍스트: DLA에 임베딩된 텍스트 (항상)
        docling_text = _docling_text(item)
        # 2. 표 텍스트: table 유형일 때만
        table_text = _table_text(item, item_kind)

        # 3. OCR: text류 crop만 (figure 제외)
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

        # 4. VLM: figure류 crop만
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

        # ── Evidence Block 생성 ──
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
            source_document_id=source.get("source_document_id", ""),
            source_dir=source.get("source_dir", page_dir.parent.name),
            source_pdf=source.get("source_pdf", ""),
            source_pdf_name=source.get("source_pdf_name", ""),
            source_page=int(source.get("source_page_number", local_page_number)),
            raw=raw,
        )
        blocks.append(block)

    return blocks


# ═══════════════════════════════════════════════════════════════════════════
# 페이지 디렉토리 / crop 유틸리티
# ═══════════════════════════════════════════════════════════════════════════


def _iter_page_dirs(parsed_root: Path) -> List[Path]:
    """page_* 디렉토리 목록을 corpus 전역 페이지 순서로 반환합니다."""
    if not parsed_root.exists():
        raise FileNotFoundError(f"Parsed directory not found: {parsed_root}")

    page_dirs = [path for path in parsed_root.glob("page_*") if path.is_dir()]
    if not page_dirs:
        page_dirs = [
            page_dir
            for source_dir in sorted(parsed_root.iterdir())
            if source_dir.is_dir()
            and source_dir.name != "_sources"
            and not source_dir.name.startswith(".")
            for page_dir in source_dir.glob("page_*")
            if page_dir.is_dir()
        ]
    if not page_dirs:
        raise ValueError(f"No page_* directories found under: {parsed_root}")
    return sorted(page_dirs, key=_page_sort_key)


def _sorted_crops(crops: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """crop 메타데이터를 인덱스 순서로 정렬합니다."""
    return sorted(crops, key=lambda item: int(item.get("index", 0)))


def _resolve_crop_path(page_dir: Path, raw_path: str) -> Optional[Path]:
    """crop 경로를 절대경로로 변환합니다.

    raw_path가 절대경로이면 그대로, 상대경로이면 page_dir/crops/ 기준으로 변환.
    """
    if not raw_path:
        return None
    path = Path(raw_path)
    if path.is_absolute():
        return path
    return page_dir / "crops" / path.name


# ═══════════════════════════════════════════════════════════════════════════
# 파일 I/O
# ═══════════════════════════════════════════════════════════════════════════


def _read_json(path: Path) -> Dict[str, Any]:
    """JSON 파일을 dict로 로드합니다."""
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _read_page_source_metadata(page_dir: Path, page_number: int) -> Dict[str, Any]:
    """page_dir/source.json을 읽고, 없으면 단일 문서 fallback을 반환합니다."""
    source_path = page_dir / "source.json"
    if not source_path.exists():
        return {
            "source_document_id": page_dir.parent.name,
            "source_dir": page_dir.parent.name,
            "source_pdf": "",
            "source_pdf_name": "",
            "source_page_number": page_number,
        }
    return _read_json(source_path)


def _page_sort_key(page_dir: Path) -> Tuple[int, str]:
    """source.json의 global_page_number를 우선해 페이지를 정렬합니다."""
    source_path = page_dir / "source.json"
    if source_path.exists():
        try:
            payload = _read_json(source_path)
            return int(payload.get("global_page_number", 0)), str(page_dir)
        except Exception:
            pass
    return _page_number_from_dir(page_dir), str(page_dir)


def _page_label(page_dir: Path) -> str:
    """로그에 사용할 corpus page + 실제 source page 경로를 반환합니다."""
    source = _read_page_source_metadata(page_dir, _page_number_from_dir(page_dir))
    global_page_id = source.get("global_page_id", page_dir.name)
    source_dir = source.get("source_dir", page_dir.parent.name)
    return f"{global_page_id} ({source_dir}/{page_dir.name})"


def _write_text(text: str, path: Path) -> None:
    """텍스트를 파일로 저장합니다."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        handle.write(text)


def _page_number_from_dir(page_dir: Path) -> int:
    """디렉토리 이름에서 페이지 번호를 추출합니다. 예: "page_0042" → 42."""
    match = re.fullmatch(r"page_(\d+)", page_dir.name)
    if match is None:
        raise ValueError(f"Invalid page directory name: {page_dir.name}")
    return int(match.group(1))


# ═══════════════════════════════════════════════════════════════════════════
# DLA 데이터 추출
# ═══════════════════════════════════════════════════════════════════════════


def _page_size(dla: Dict[str, Any]) -> Optional[Dict[str, float]]:
    """DLA 결과에서 페이지 크기를 추출합니다. {"width": ..., "height": ...}"""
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
    """bbox를 float으로 정규화합니다."""
    if not payload:
        return None
    return {
        "x0": float(payload.get("x0", 0.0)),
        "y0": float(payload.get("y0", 0.0)),
        "x1": float(payload.get("x1", 0.0)),
        "y1": float(payload.get("y1", 0.0)),
    }


def _resolve_source(dla: Dict[str, Any], source_ref: str) -> Tuple[Dict[str, Any], str]:
    """source_ref 경로로 DLA 구조에서 원본 데이터를 찾습니다.

    source_ref 형식 예:
        "dla.texts[0].prov[0]"       → texts 배열의 0번째 → item_kind="text"
        "dla.tables[1].data.table_cells[3]" → table cell → item_kind="table_cell"
        "dla.pictures[0].prov[0]"    → pictures 배열의 0번째 → item_kind="picture"

    Returns:
        (item_dict, item_kind) — DLA 원본 데이터 dict + 유형 문자열
    """
    # 일반 패턴: dla.texts[0].prov[0], dla.tables[0].prov[0], dla.pictures[0].prov[0]
    match = re.fullmatch(r"dla\.(texts|tables|pictures)\[(\d+)\]\.prov\[\d+\]", source_ref)
    if match is not None:
        collection_name, index = match.groups()
        return dla.get(collection_name, [])[int(index)], collection_name[:-1]  # "texts" → "text"

    # table cell 패턴: dla.tables[0].data.table_cells[3]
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
    """DLA label + item_kind를 EVIDENCE_TYPES로 매핑합니다.

    예: label="picture" → "figure", label="text" → "text"
    매핑되지 않는 label은 "layout_region"으로 분류합니다.
    """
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


# ═══════════════════════════════════════════════════════════════════════════
# Docling 텍스트 추출
# ═══════════════════════════════════════════════════════════════════════════


def _docling_text(item: Dict[str, Any]) -> str:
    """DLA 결과에서 임베딩된 텍스트를 추출합니다.

    "text" 또는 "orig" 키에서 비어있지 않은 값을 찾습니다.
    """
    for key in ("text", "orig"):
        value = item.get(key)
        if isinstance(value, str) and value.strip():
            return _clean_text(value)
    return ""


def _table_text(item: Dict[str, Any], item_kind: str) -> str:
    """table 유형에서 표 텍스트를 추출합니다.

    table_cell이면 해당 셀 텍스트만,
    table이면 전체 셀을 행/열 구조로 " | "로 연결합니다.
    """
    if item_kind == "table_cell":
        return _clean_text(item.get("text", ""))
    if item_kind != "table":
        return ""

    cells = item.get("data", {}).get("table_cells", [])
    if not cells:
        return ""
    return _table_cells_to_text(cells)


def _table_cells_to_text(cells: List[Dict[str, Any]]) -> str:
    """Docling table_cells를 텍스트 표로 변환합니다.

    각 셀의 row/col 오프셋을 사용하여 행/열 위치를 결정하고,
    " | "로 열을 구분합니다.

    예: "Column1 | Column2 | Column3"
    """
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


# ═══════════════════════════════════════════════════════════════════════════
# Tesseract OCR
# ═══════════════════════════════════════════════════════════════════════════


def _run_tesseract(image_path: Path, ocr_lang: str) -> str:
    """Tesseract OCR로 이미지에서 텍스트를 추출합니다.

    Args:
        image_path: crop 이미지 경로
        ocr_lang:   OCR 언어 코드 (예: "eng", "kor")

    Returns:
        str — OCR 결과 텍스트 (공백 정규화됨)
    """
    result = subprocess.run(
        ["tesseract", str(image_path), "stdout", "-l", ocr_lang, "--psm", "6"],
        check=True,
        capture_output=True,
        text=True,
    )
    return _clean_text(result.stdout)


def _clean_text(value: Any) -> str:
    """연속 공백을 단일 공백으로 정규화합니다."""
    return re.sub(r"\s+", " ", str(value)).strip()

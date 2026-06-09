"""PDF 디렉토리를 corpus 페이지 단위로 분해하는 모듈.

이 모듈은 파이프라인의 첫 번째 단계(Stage 1: Parsing)를 담당합니다.

처리 흐름:
    PDF 디렉토리
      → PDF별 디렉토리 생성 (<source_dir>/page_0001/, <source_dir>/page_0002/, ...)
      → 각 페이지에서 text.txt, full-page PNG, crops/dla.json, crop PNG 생성

출력 디렉토리 구조 (예: corpus_id = "gnn_..."):
    data/parsed_pages/gnn_.../
      ├── manifest.json
      ├── 20_gnn_1/
      │   ├── page_0001/
      │   │   ├── text.txt                     ← PDF에서 추출한 텍스트 (OCR 아님)
      │   │   ├── page_0001.png                ← 전체 페이지 이미지 (150 DPI)
      │   │   ├── source.json                  ← 원본 PDF/page 추적 정보
      │   │   └── crops/
      │   │       ├── dla.json                 ← Docling DLA 분석 결과
      │   │       └── crop_0001_text.png
      │   └── page_0002/
      └── 21_gnn_2/
          └── page_0001/
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Dict, List, Optional, Tuple

import fitz  # PyMuPDF — PDF 파싱 및 렌더링

from .io import (
    collect_pdfs,
    ensure_directory,
    slugify,
    stable_corpus_id,
    stable_document_id,
    write_json,
    write_text,
)


# ═══════════════════════════════════════════════════════════════════════════
# 데이터 구조 (dataclass)
# ═══════════════════════════════════════════════════════════════════════════


@dataclass
class PageOutput:
    """한 페이지의 파싱 결과를 담는 구조체.

    Attributes:
        page_number: 1-based 페이지 번호
        page_dir:    페이지 출력 디렉토리 (예: data/parsed_pages/.../page_0001/)
        crops_dir:   crop 이미지 디렉토리 (예: .../page_0001/crops/)
        text_path:   추출된 텍스트 파일 경로 (.../page_0001/text.txt)
        dla_path:    DLA 분석 결과 JSON 경로 (.../page_0001/crops/dla.json)
        png_path:    전체 페이지 PNG 경로 (.../page_0001/page_0001.png)
        crop_paths:  각 layout 영역 crop 이미지 경로 리스트
    """
    page_number: int
    page_dir: Path
    crops_dir: Path
    text_path: Path
    dla_path: Path
    png_path: Optional[Path] = None
    crop_paths: List[Path] = field(default_factory=list)


@dataclass
class ManualParseResult:
    """전체 PDF 파싱 결과를 담는 구조체.

    Attributes:
        document_id: 문서 고유 ID (예: "20_gnn_1_769c1133fcfe")
        source_pdf:  원본 PDF 경로
        output_root: 출력 루트 디렉토리 (예: data/parsed_pages/20_gnn_1_769c1133fcfe/)
        pages:       각 페이지의 파싱 결과 리스트 (List[PageOutput])
    """
    document_id: str
    source_pdf: Path
    output_root: Path
    pages: List[PageOutput] = field(default_factory=list)


@dataclass
class DirectoryParseResult:
    """디렉토리 단위 파싱 결과.

    Attributes:
        corpus_id:    입력 디렉토리 전체를 대표하는 corpus ID
        input_dir:    원본 PDF 디렉토리
        output_root:  corpus parsed pages 루트 (data/parsed_pages/<corpus_id>/)
        manifest_path: source/page 매핑 manifest 경로
        source_results: 각 PDF별 source 파싱 결과
        pages:        corpus 전역 page_NNNN 결과 리스트
    """
    corpus_id: str
    input_dir: Path
    output_root: Path
    manifest_path: Path
    source_results: List[ManualParseResult] = field(default_factory=list)
    pages: List[PageOutput] = field(default_factory=list)


# ═══════════════════════════════════════════════════════════════════════════
# 메인 함수
# ═══════════════════════════════════════════════════════════════════════════


def process_manual_directory(
    input_dir: str | Path,
    output_dir: str | Path = "data/parsed_pages",
    page_numbers: Optional[List[int]] = None,
    png_dpi: int = 150,
    corpus_id: Optional[str] = None,
) -> DirectoryParseResult:
    """PDF 디렉토리를 하나의 corpus로 파싱합니다.

    디렉토리 안의 PDF들을 순서대로 읽고, 각 PDF 아래에 페이지를
    data/parsed_pages/<corpus_id>/<source_dir>/page_NNNN 형태로 바로 생성합니다.
    원본 PDF/page 추적 정보는 각 page_NNNN/source.json과 manifest.json에 남깁니다.
    """
    root = Path(input_dir)
    if not root.exists():
        raise FileNotFoundError(f"Input directory not found: {root}")
    if not root.is_dir():
        raise ValueError(f"Expected a directory containing PDFs, got: {root}")

    pdf_files = collect_pdfs(root)
    if not pdf_files:
        raise ValueError(f"No PDF files found under: {root}")

    resolved_corpus_id = corpus_id or stable_corpus_id(root, pdf_files)
    output_root = ensure_directory(Path(output_dir) / resolved_corpus_id)

    # Docling import/초기화가 성공한 뒤에 기존 산출물을 지웁니다.
    # 환경이 잘못된 상태에서 기존 parsed output을 먼저 지우는 일을 막기 위함입니다.
    converter = _build_docling_converter()
    _clear_corpus_outputs(output_root)

    print(
        f"Parsing corpus {resolved_corpus_id}: {len(pdf_files)} PDF(s) -> {output_root}",
        flush=True,
    )

    manifest = {
        "corpus_id": resolved_corpus_id,
        "input_dir": str(root),
        "pdf_count": len(pdf_files),
        "sources": [],
        "pages": [],
    }
    source_results: List[ManualParseResult] = []
    pages: List[PageOutput] = []

    used_source_dirs: set[str] = set()
    for pdf_index, pdf_path in enumerate(pdf_files, start=1):
        source_dir_name = _source_dir_name(pdf_path, used_source_dirs)
        source_result, page_entries = _process_pdf_into_corpus_pages(
            pdf_path=pdf_path,
            output_root=output_root,
            source_dir_name=source_dir_name,
            corpus_id=resolved_corpus_id,
            global_page_start=len(pages) + 1,
            pdf_index=pdf_index,
            pdf_total=len(pdf_files),
            converter=converter,
            page_numbers=page_numbers,
            png_dpi=png_dpi,
        )
        source_results.append(source_result)
        pages.extend(source_result.pages)
        manifest["sources"].append(
            {
                "source_document_id": source_result.document_id,
                "source_dir": source_dir_name,
                "source_pdf": str(source_result.source_pdf),
                "source_pdf_name": source_result.source_pdf.name,
                "pages": len(source_result.pages),
            }
        )
        manifest["pages"].extend(page_entries)

    manifest_path = write_json(manifest, output_root / "manifest.json")
    print(
        f"Completed parsing corpus {resolved_corpus_id}: {len(pages)} page(s)",
        flush=True,
    )

    if not is_complete_parsed_corpus(output_root):
        raise FileNotFoundError(f"Incomplete parsed corpus output: {output_root}")
    return DirectoryParseResult(
        corpus_id=resolved_corpus_id,
        input_dir=root,
        output_root=output_root,
        manifest_path=manifest_path,
        source_results=source_results,
        pages=pages,
    )


def _process_pdf_into_corpus_pages(
    *,
    pdf_path: Path,
    output_root: Path,
    source_dir_name: str,
    corpus_id: str,
    global_page_start: int,
    pdf_index: int,
    pdf_total: int,
    converter: Any,
    page_numbers: Optional[List[int]],
    png_dpi: int,
) -> Tuple[ManualParseResult, List[Dict[str, Any]]]:
    """한 PDF의 페이지들을 corpus 아래 source_dir/page_NNNN에 직접 씁니다."""
    source_pdf = Path(pdf_path)
    _validate_pdf_path(source_pdf)
    document_id = stable_document_id(source_pdf)
    source_root = ensure_directory(output_root / source_dir_name)

    pages: List[PageOutput] = []
    manifest_pages: List[Dict[str, Any]] = []

    with fitz.open(str(source_pdf)) as pdf, TemporaryDirectory() as temp_dir:
        page_count = len(pdf)
        selected_indices = _selected_page_indices(page_count, page_numbers)
        print(
            f"  PDF {pdf_index}/{pdf_total}: {source_pdf.name} "
            f"({len(selected_indices)} selected page(s) of {page_count})",
            flush=True,
        )

        for selected_position, page_index in enumerate(selected_indices, start=1):
            source_page_number = page_index + 1
            global_page_number = global_page_start + len(pages)
            global_page_id = f"page_{global_page_number:04d}"
            source_page_id = f"page_{source_page_number:04d}"
            page = pdf.load_page(page_index)

            page_dir = ensure_directory(source_root / source_page_id)
            crops_dir = ensure_directory(page_dir / "crops")
            page_pdf_path = Path(temp_dir) / f"{source_dir_name}_{source_page_id}.pdf"
            _write_single_page_pdf(pdf, page_index, page_pdf_path)

            text_path = page_dir / "text.txt"
            write_text(page.get_text("text") or "", text_path)

            png_path = page_dir / f"{source_page_id}.png"
            _write_page_png(page, png_path, png_dpi)

            dla_path = crops_dir / "dla.json"
            dla_payload = _convert_page_with_docling(
                converter=converter,
                page_pdf_path=page_pdf_path,
                source_pdf=source_pdf,
                document_id=document_id,
                page_number=source_page_number,
            )
            crop_metadata = _write_dla_crop_pngs(
                page=page,
                dla_payload=dla_payload["dla"],
                crops_dir=crops_dir,
                png_dpi=png_dpi,
            )
            dla_payload["corpus_id"] = corpus_id
            dla_payload["global_page_number"] = global_page_number
            dla_payload["global_page_id"] = global_page_id
            dla_payload["crop_pngs"] = crop_metadata
            write_json(dla_payload, dla_path)

            source_payload = {
                "corpus_id": corpus_id,
                "global_page_number": global_page_number,
                "global_page_id": global_page_id,
                "source_document_id": document_id,
                "source_dir": source_dir_name,
                "source_pdf": str(source_pdf),
                "source_pdf_name": source_pdf.name,
                "source_page_number": source_page_number,
                "source_page_id": source_page_id,
            }
            write_json(source_payload, page_dir / "source.json")
            manifest_pages.append(source_payload)

            pages.append(
                PageOutput(
                    page_number=global_page_number,
                    page_dir=page_dir,
                    crops_dir=crops_dir,
                    text_path=text_path,
                    dla_path=dla_path,
                    png_path=png_path,
                    crop_paths=[Path(item["path"]) for item in crop_metadata],
                )
            )
            print(
                f"    {global_page_id}: {source_pdf.name} "
                f"{source_dir_name}/{source_page_id} "
                f"({selected_position}/{len(selected_indices)}), "
                f"{len(crop_metadata)} crop(s)",
                flush=True,
            )

    return (
        ManualParseResult(
            document_id=document_id,
            source_pdf=source_pdf,
            output_root=source_root,
            pages=pages,
        ),
        manifest_pages,
    )


def process_manual_pages(
    pdf_path: str,
    output_dir: str = "data/parsed_pages",
    page_numbers: Optional[List[int]] = None,
    png_dpi: int = 150,
) -> ManualParseResult:
    """
    PDF를 페이지 단위로 분해하여 텍스트 + 이미지 + DLA crop을 생성합니다.

    텍스트 추출은 PyMuPDF의 임베딩 텍스트 추출을 사용합니다.
    OCR은 사용하지 않으므로, 스캔된 PDF에서는 text.txt가 비어있을 수 있습니다.

    처리 흐름 (페이지당):
        1. 임시 디렉토리에 단일 페이지 PDF 생성 (Docling이 단일 페이지만 처리하도록)
        2. PyMuPDF로 임베딩 텍스트 추출 → text.txt
        3. PyMuPDF로 전체 페이지 PNG 렌더링 → page_NNNN.png
        4. Docling DLA로 layout 분석 → dla.json
        5. DLA의 각 bbox를 crop하여 PNG 저장 → crop_NNNN_label.png

    Args:
        pdf_path:     PDF 파일 경로 (str)
        output_dir:   출력 디렉토리 기본 경로 (기본: "data/parsed_pages")
        page_numbers: 처리할 페이지 번호 리스트 (1-based). None이면 전체 페이지.
        png_dpi:      이미지 렌더링 DPI (기본: 150)

    Returns:
        ManualParseResult — 전체 파싱 결과 구조체
    """
    source_pdf = Path(pdf_path)
    _validate_pdf_path(source_pdf)

    # PDF 경로로부터 안정적인 문서 ID 생성 (slug + SHA1)
    document_id = stable_document_id(source_pdf)
    # 출력 루트 디렉토리: data/parsed_pages/<document_id>/
    output_root = ensure_directory(Path(output_dir) / document_id)

    # Docling DocumentConverter 초기화 (DLA layout 분석용, OCR 비활성화)
    converter = _build_docling_converter()
    pages: List[PageOutput] = []

    # PyMuPDF로 PDF를 열고, 임시 디렉토리를 사용해 단일 페이지 PDF를 생성
    with fitz.open(str(source_pdf)) as pdf, TemporaryDirectory() as temp_dir:
        # 처리할 페이지 인덱스 리스트 (0-based)
        selected_indices = _selected_page_indices(len(pdf), page_numbers)

        for page_index in selected_indices:
            page_number = page_index + 1  # 1-based 페이지 번호
            page_stem = f"page_{page_number:04d}"  # 예: "page_0001"
            page = pdf.load_page(page_index)

            # 페이지별 출력 디렉토리 생성
            page_dir = ensure_directory(output_root / page_stem)
            crops_dir = ensure_directory(page_dir / "crops")

            # ── Step 1: 단일 페이지 PDF 생성 (Docling 입력용) ──
            # Docling은 전체 PDF를 받으면 모든 페이지를 처리하므로,
            # 한 페이지만 추출한 임시 PDF를 만들어 전달합니다.
            page_pdf_path = Path(temp_dir) / f"{page_stem}.pdf"
            _write_single_page_pdf(pdf, page_index, page_pdf_path)

            # ── Step 2: 텍스트 추출 → text.txt ──
            # PyMuPDF의 get_text("text")는 PDF에 임베딩된 텍스트만 추출합니다.
            # 스캔된 이미지 PDF에서는 빈 문자열이 될 수 있습니다.
            text_path = page_dir / "text.txt"
            write_text(page.get_text("text") or "", text_path)

            # ── Step 3: 전체 페이지 PNG 렌더링 ──
            # png_dpi(기본 150)에 따라 스케일링합니다.
            # PDF 기본 해상도는 72 DPI이므로, 150 DPI = 약 2.08배 확대.
            png_path = page_dir / f"{page_stem}.png"
            _write_page_png(page, png_path, png_dpi)

            # ── Step 4: Docling DLA layout 분석 ──
            # Docling이 페이지의 layout을 분석해 각 영역의 bbox와 label을 반환합니다.
            # label 예: "text", "section_header", "picture", "table", "caption", "list_item"
            # 결과 구조: {"document_id": ..., "page_number": ..., "dla": {Docling 내부 구조}}
            dla_path = crops_dir / "dla.json"
            dla_payload = _convert_page_with_docling(
                converter=converter,
                page_pdf_path=page_pdf_path,
                source_pdf=source_pdf,
                document_id=document_id,
                page_number=page_number,
            )

            # ── Step 5: DLA bbox에 따라 layout 영역 crop ──
            # DLA 결과에서 bbox를 추출하고, 각 영역을 crop하여 PNG로 저장합니다.
            # crop_metadata: [{"index": 1, "path": "...", "label": "text", "bbox": {...}}, ...]
            crop_metadata = _write_dla_crop_pngs(
                page=page,
                dla_payload=dla_payload["dla"],
                crops_dir=crops_dir,
                png_dpi=png_dpi,
            )
            # DLA 결과에 crop 메타데이터를 추가하고 JSON으로 저장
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


def _page_outputs_from_existing_root(output_root: Path) -> List[PageOutput]:
    """기존 parsed root에서 PageOutput 목록을 복원합니다."""
    pages = []
    for page_dir in _page_dirs(output_root):
        if not _is_complete_page_dir(page_dir):
            raise FileNotFoundError(f"Incomplete parsed page output: {page_dir}")
        page_number = _page_number_from_dir(page_dir)
        crops_dir = page_dir / "crops"
        page_id = page_dir.name
        png_path = page_dir / f"{page_id}.png"
        pages.append(
            PageOutput(
                page_number=page_number,
                page_dir=page_dir,
                crops_dir=crops_dir,
                text_path=page_dir / "text.txt",
                dla_path=crops_dir / "dla.json",
                png_path=png_path if png_path.exists() else None,
                crop_paths=sorted(crops_dir.glob("crop_*.png")),
            )
        )
    return pages


def _source_dir_name(pdf_path: Path, used_names: set[str]) -> str:
    """PDF 파일명을 읽기 쉬운 source directory 이름으로 변환합니다."""
    base_name = slugify(pdf_path.stem)
    candidate = base_name
    suffix = 2
    while candidate in used_names:
        candidate = f"{base_name}_{suffix}"
        suffix += 1
    used_names.add(candidate)
    return candidate


def _page_dirs(root: Path) -> List[Path]:
    """root 아래 page_NNNN 디렉토리를 정렬해서 반환합니다."""
    return [path for path in sorted(root.glob("page_*")) if path.is_dir()]


def _corpus_page_dirs(root: Path) -> List[Path]:
    """corpus root 아래 source_dir/page_NNNN 디렉토리를 정렬해서 반환합니다."""
    page_dirs = []
    for source_dir in _source_dirs(root):
        page_dirs.extend(_page_dirs(source_dir))
    return sorted(page_dirs, key=_corpus_page_sort_key)


def _source_dirs(root: Path) -> List[Path]:
    """corpus root 아래 PDF별 source directory 목록을 반환합니다."""
    return [
        path
        for path in sorted(root.iterdir())
        if path.is_dir() and path.name != "_sources" and not path.name.startswith(".")
    ]


def _corpus_page_sort_key(page_dir: Path) -> Tuple[int, str]:
    """source.json의 global page 번호를 기준으로 정렬합니다."""
    source_path = page_dir / "source.json"
    if source_path.exists():
        try:
            with source_path.open("r", encoding="utf-8") as handle:
                payload = json.load(handle)
            return int(payload.get("global_page_number", 0)), str(page_dir)
        except Exception:
            pass
    return _page_number_from_dir(page_dir), str(page_dir)


def is_complete_parsed_corpus(parsed_root: str | Path) -> bool:
    """corpus page 출력이 실제 파일로 완성되어 있는지 확인합니다."""
    root = Path(parsed_root)
    if not (root / "manifest.json").exists():
        return False
    if (root / "_sources").exists():
        return False
    if _page_dirs(root):
        return False
    return _has_complete_corpus_page_dirs(root)


def _has_complete_corpus_page_dirs(root: Path) -> bool:
    """corpus 아래 모든 source_dir/page_NNNN 디렉토리가 필요한 산출물을 갖췄는지 확인합니다."""
    page_dirs = _corpus_page_dirs(root)
    if not page_dirs:
        return False
    return all(_is_complete_page_dir(page_dir, require_source=True) for page_dir in page_dirs)


def _has_complete_page_dirs(root: Path, *, require_source: bool = False) -> bool:
    """root 아래 모든 page_NNNN 디렉토리가 필요한 산출물을 갖췄는지 확인합니다."""
    page_dirs = _page_dirs(root)
    if not page_dirs:
        return False
    return all(_is_complete_page_dir(page_dir, require_source=require_source) for page_dir in page_dirs)


def _is_complete_page_dir(page_dir: Path, *, require_source: bool = False) -> bool:
    """한 page_NNNN 디렉토리의 필수 산출물을 확인합니다."""
    page_id = page_dir.name
    text_path = page_dir / "text.txt"
    png_path = page_dir / f"{page_id}.png"
    crops_dir = page_dir / "crops"
    required_paths = [
        text_path,
        png_path,
        crops_dir / "dla.json",
    ]
    if require_source:
        required_paths.append(page_dir / "source.json")
    if any(path.is_symlink() for path in [text_path, png_path, crops_dir]):
        return False
    return all(path.exists() for path in required_paths)


def _clear_corpus_outputs(output_root: Path) -> None:
    """corpus root의 기존 parsed 산출물을 삭제합니다."""
    for path in output_root.iterdir():
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink()


def _page_number_from_dir(page_dir: Path) -> int:
    """page_NNNN 디렉토리명에서 페이지 번호를 추출합니다."""
    suffix = page_dir.name.removeprefix("page_")
    if not suffix.isdigit():
        raise ValueError(f"Invalid page directory name: {page_dir.name}")
    return int(suffix)


# ═══════════════════════════════════════════════════════════════════════════
# Docling DLA 설정
# ═══════════════════════════════════════════════════════════════════════════


def _build_docling_converter() -> DocumentConverter:
    """Docling DocumentConverter를 초기화합니다.

    설정:
        - OCR 비활성화 (do_ocr=False): 텍스트 추출은 PyMuPDF가 담당
        - 가속기: CUDA 사용 가능하면 CUDA, 아니면 CPU
          (MPS는 float64 연산 실패 가능성 때문에 의도적으로 제외)
    """
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import AcceleratorOptions, PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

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
    """DLA 모델에 사용할 가속기 장치를 선택합니다.

    우선순위: CUDA > CPU (MPS는 의도적으로 제외)
    """
    from docling.datamodel.pipeline_options import AcceleratorDevice

    try:
        import torch

        if torch.cuda.is_available():
            return AcceleratorDevice.CUDA
    except ImportError:
        pass

    return AcceleratorDevice.CPU


# ═══════════════════════════════════════════════════════════════════════════
# 입력 검증 / 페이지 선택
# ═══════════════════════════════════════════════════════════════════════════


def _validate_pdf_path(path: Path) -> None:
    """PDF 파일 경로를 검증합니다. 존재하지 않거나 .pdf가 아니면 예외를 발생시킵니다."""
    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {path}")
    if path.suffix.lower() != ".pdf":
        raise ValueError(f"Expected a .pdf file, got: {path}")


def _selected_page_indices(
    page_count: int,
    page_numbers: Optional[List[int]],
) -> List[int]:
    """처리할 페이지의 인덱스 리스트를 반환합니다.

    Args:
        page_count:   PDF 전체 페이지 수
        page_numbers: 사용자가 지정한 페이지 번호 (1-based). None이면 전체.

    Returns:
        List[int] — 0-based 페이지 인덱스 리스트
    """
    if page_numbers is None:
        return list(range(page_count))

    selected = []
    for page_number in page_numbers:
        if page_number < 1 or page_number > page_count:
            raise ValueError(
                f"Page {page_number} is outside the valid range 1-{page_count}."
            )
        selected.append(page_number - 1)  # 1-based → 0-based 변환
    return selected


# ═══════════════════════════════════════════════════════════════════════════
# 페이지 렌더링 / PDF 분할
# ═══════════════════════════════════════════════════════════════════════════


def _write_single_page_pdf(
    source_pdf: Any,
    page_index: int,
    output_path: Path,
) -> None:
    """원본 PDF에서 한 페이지만 추출하여 새 PDF로 저장합니다.

    Docling은 전체 PDF를 처리하므로, 페이지별로 단일 페이지 PDF를 만들어
    Docling에 전달합니다.

    Args:
        source_pdf:  열려있는 fitz.Document 객체
        page_index:  추출할 페이지 인덱스 (0-based)
        output_path: 저장할 PDF 경로
    """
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
    """페이지를 PNG 이미지로 렌더링합니다.

    PDF 기본 해상도 72 DPI → png_dpi로 스케일링합니다.
    예: 150 DPI면 scale = 150/72 ≈ 2.08배 확대.

    Args:
        page:        fitz.Page 객체
        output_path: 저장할 PNG 경로
        png_dpi:     렌더링 DPI
    """
    scale = png_dpi / 72.0
    matrix = fitz.Matrix(scale, scale)
    pixmap = page.get_pixmap(matrix=matrix, alpha=False)
    pixmap.save(str(output_path))


# ═══════════════════════════════════════════════════════════════════════════
# Docling DLA 분석
# ═══════════════════════════════════════════════════════════════════════════


def _convert_page_with_docling(
    converter: Any,
    page_pdf_path: Path,
    source_pdf: Path,
    document_id: str,
    page_number: int,
) -> Dict[str, Any]:
    """Docling으로 단일 페이지 PDF를 layout 분석합니다.

    Docling이 페이지 내의 각 layout 영역(text, figure, table 등)의
    위치(bbox)와 유형(label)을 감지합니다.

    Args:
        converter:     Docling DocumentConverter 인스턴스
        page_pdf_path: 단일 페이지 PDF 경로 (임시 파일)
        source_pdf:    원본 PDF 경로 (메타데이터용)
        document_id:   문서 고유 ID
        page_number:   1-based 페이지 번호

    Returns:
        dict — DLA 분석 결과:
            {
                "document_id": "20_gnn_1_769c1133fcfe",
                "source_pdf": "/path/to/20-gnn-1.pdf",
                "page_number": 1,
                "parser": "docling",
                "ocr_policy": "disabled_when_supported",
                "dla": { ... Docling 내부 구조 (bbox, label 포함) ... },
            }
    """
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
    """Docling Document 객체를 Python dict로 변환합니다."""
    return docling_document.export_to_dict()


# ═══════════════════════════════════════════════════════════════════════════
# DLA bbox → Crop PNG 생성
# ═══════════════════════════════════════════════════════════════════════════


def _write_dla_crop_pngs(
    page: Any,
    dla_payload: Dict[str, Any],
    crops_dir: Path,
    png_dpi: int,
) -> List[Dict[str, Any]]:
    """DLA 분석 결과의 각 bbox 영역을 crop하여 PNG로 저장합니다.

    DLA 결과를 재귀적으로 순회하여 bbox가 있는 모든 영역을 찾고,
    중복을 제거한 뒤 각 영역을 crop하여 PNG로 저장합니다.

    Args:
        page:        fitz.Page 객체
        dla_payload: Docling DLA 분석 결과 dict
        crops_dir:   crop 이미지 저장 디렉토리
        png_dpi:     렌더링 DPI

    Returns:
        List[dict] — 각 crop의 메타데이터 리스트:
            [
                {
                    "index": 1,                           ← 1-based 인덱스
                    "path": ".../crop_0001_text.png",     ← crop 이미지 경로
                    "label": "text",                      ← DLA label (text/picture/table 등)
                    "bbox": {                             ← PDF 좌표 (points, top-left 기준)
                        "x0": 72.0, "y0": 100.0,
                        "x1": 540.0, "y1": 200.0,
                        "coordinate_system": "pdf_points_top_left"
                    },
                    "source_path": "dla.body[0]"          ← DLA 구조 내 위치
                },
                ...
            ]
    """
    scale = png_dpi / 72.0
    matrix = fitz.Matrix(scale, scale)
    crop_metadata: List[Dict[str, Any]] = []
    # 동일한 bbox가 중복으로 crop되는 것을 방지하기 위한 중복 검사
    seen: set = set()

    # DLA 결과를 재귀적으로 순회하여 bbox가 있는 후보를 수집
    for candidate in _iter_bbox_candidates(dla_payload):
        # bbox를 fitz.Rect (PDF 좌표)로 변환
        rect = _candidate_to_page_rect(page, candidate)
        if rect is None:
            continue

        # 좌표를 반올림하여 중복 키 생성
        key = (
            round(rect.x0, 2),
            round(rect.y0, 2),
            round(rect.x1, 2),
            round(rect.y1, 2),
        )
        if key in seen:
            continue
        seen.add(key)

        # label을 파일명에 안전한 형태로 변환 (예: "section_header" → "section_header")
        label = _safe_label(candidate.get("label") or "region")
        crop_index = len(crop_metadata) + 1
        crop_path = crops_dir / f"crop_{crop_index:04d}_{label}.png"

        # bbox 영역만 잘라서 PNG로 저장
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


# ═══════════════════════════════════════════════════════════════════════════
# DLA 구조 재귀 탐색 — bbox 후보 추출
# ═══════════════════════════════════════════════════════════════════════════


def _iter_bbox_candidates(
    payload: Any,
    source_path: str = "dla",
    inherited_label: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """DLA 결과를 재귀적으로 순회하여 bbox가 있는 모든 요소를 수집합니다.

    Docling의 출력 구조는 중첩된 dict/list이므로,
    재귀적으로 탐색하며 bbox 키가 있는 노드를 모두 찾습니다.

    Args:
        payload:         탐색할 dict/list (DLA 결과의 일부)
        source_path:     현재 위치를 추적하는 경로 문자열 (예: "dla.body[0]")
        inherited_label: 상위 노드에서 상속받은 label

    Returns:
        List[dict] — bbox 후보 리스트:
            [{"bbox": ..., "parent": ..., "label": ..., "source_path": ...}, ...]
    """
    candidates: List[Dict[str, Any]] = []

    if isinstance(payload, dict):
        # 현재 노드에서 label 추출 시도
        label = _label_from_payload(payload) or inherited_label
        # 현재 노드에 bbox가 있는지 확인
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

        # 자식 노드를 재귀적으로 탐색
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


# ═══════════════════════════════════════════════════════════════════════════
# bbox 파싱 유틸리티
# ═══════════════════════════════════════════════════════════════════════════


def _find_bbox_payload(payload: Dict[str, Any]) -> Optional[Any]:
    """dict에서 bbox 데이터를 찾습니다.

    "bbox", "bounding_box", "box" 키를 확인하고,
    없으면 dict 자체가 좌표 키(x0,y0,x1,y1 등)를 포함하는지 검사합니다.
    """
    for key in ("bbox", "bounding_box", "box"):
        if key in payload:
            return payload[key]
    # dict 자체가 좌표 키를 포함하는 경우 (예: {"l": 0, "t": 0, "r": 100, "b": 100})
    if _extract_bbox_values(payload) is not None:
        return payload
    return None


def _candidate_to_page_rect(page: Any, candidate: Dict[str, Any]) -> Optional[Any]:
    """bbox 후보를 fitz.Rect (PDF 좌표)로 변환합니다.

    좌표 원점(top-left vs bottom-left)을 감지하여 적절히 변환합니다.
    너무 작은 영역(2px 미만)은 무시합니다.

    Args:
        page:      fitz.Page 객체
        candidate: bbox 후보 dict

    Returns:
        fitz.Rect 또는 None (변환 불가/너무 작은 영역)
    """
    bbox_payload = candidate["bbox"]
    values = _extract_bbox_values(bbox_payload)
    if values is None:
        return None

    x0, y0, x1, y1 = values
    left = min(x0, x1)
    right = max(x0, x1)

    # 좌표 원점 감지: "bottom" 포함이면 bottom-left 원점 → top-left로 변환
    origin = _bbox_origin(bbox_payload, candidate.get("parent"))
    if "bottom" in origin.lower():
        top = page.rect.height - max(y0, y1)
        bottom = page.rect.height - min(y0, y1)
    else:
        top = min(y0, y1)
        bottom = max(y0, y1)

    # 페이지 경계로 클리핑 (& 연산자)
    rect = fitz.Rect(left, top, right, bottom) & page.rect
    # 너무 작은 영역은 무시 (노이즈 방지)
    if rect.width < 2 or rect.height < 2:
        return None
    return rect


def _extract_bbox_values(payload: Any) -> Optional[Tuple[float, float, float, float]]:
    """다양한 형식의 bbox에서 (x0, y0, x1, y1) 값을 추출합니다.

    지원 형식:
        - 리스트/튜플: [x0, y0, x1, y1]
        - dict: {"l": ..., "t": ..., "r": ..., "b": ...}
        - dict: {"left": ..., "top": ..., "right": ..., "bottom": ...}
        - dict: {"x0": ..., "y0": ..., "x1": ..., "y1": ...}

    Returns:
        (x0, y0, x1, y1) 또는 None
    """
    # 리스트/튜플 형식: [x0, y0, x1, y1]
    if isinstance(payload, (list, tuple)) and len(payload) == 4:
        return tuple(float(value) for value in payload)

    if not isinstance(payload, dict):
        return None

    # dict 형식: 여러 키 조합을 시도
    key_sets = (
        ("l", "t", "r", "b"),                        # 축약형
        ("left", "top", "right", "bottom"),           # 전체 이름
        ("x0", "y0", "x1", "y1"),                    # 좌표 이름
    )
    for keys in key_sets:
        if all(key in payload for key in keys):
            return tuple(float(payload[key]) for key in keys)
    return None


def _bbox_origin(bbox_payload: Any, parent_payload: Optional[Dict[str, Any]]) -> str:
    """bbox의 좌표 원점을 감지합니다.

    "coord_origin", "coordinate_origin", "origin" 키를 확인합니다.
    없으면 "top_left" (기본값)으로 간주합니다.

    Returns:
        str — "top_left" 또는 "bottom_left" 등
    """
    for payload in (bbox_payload, parent_payload):
        if not isinstance(payload, dict):
            continue
        for key in ("coord_origin", "coordinate_origin", "origin"):
            value = payload.get(key)
            if value is not None:
                return str(value)
    return "top_left"


# ═══════════════════════════════════════════════════════════════════════════
# label 추출 / 정규화
# ═══════════════════════════════════════════════════════════════════════════


def _label_from_payload(payload: Dict[str, Any]) -> Optional[str]:
    """DLA 노드에서 label(유형 이름)을 추출합니다.

    우선순위: "label" > "type" > "name" > "category" > self_ref에서 추출
    """
    for key in ("label", "type", "name", "category"):
        value = payload.get(key)
        if value:
            return str(value)
    # self_ref에서 마지막 경로 구성요소를 label로 사용
    # 예: "#/body/0/tables/0" → "0" (유용하지 않을 수 있음)
    self_ref = payload.get("self_ref")
    if self_ref:
        return str(self_ref).strip("#/").split("/")[-1]
    return None


def _safe_label(value: str) -> str:
    """label을 파일명에 안전한 형태로 정규화합니다.

    - 영숫자만 남기고 나머지는 '_'로 치환
    - 소문자 변환
    - 40자 제한

    예: "Section Header!" → "section_header"
    """
    cleaned = "".join(char.lower() if char.isalnum() else "_" for char in value)
    cleaned = "_".join(part for part in cleaned.split("_") if part)
    return cleaned[:40] or "region"

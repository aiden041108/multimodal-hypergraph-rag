"""파싱 결과에서 페이지별 텍스트를 로드하는 모듈.

Stage 1(Parsing)의 출력물인 data/parsed_pages/<corpus_id>/<source_dir>/page_NNNN/text.txt를
읽어서 HyperGraph 구축(Stage 2)에 전달합니다.
page_NNNN/source.json이 있으면 원본 PDF와 원본 페이지 정보도 함께 로드합니다.

데이터 흐름:
    data/parsed_pages/<corpus_id>/
      ├── pdf1/page_0001/text.txt  ──→  PageText(page_number=1, text="...")
      ├── pdf1/page_0001/source.json ─→  source PDF/page metadata
      ├── pdf1/page_0002/text.txt  ──→  PageText(page_number=2, text="...")
      └── pdf2/page_0001/text.txt  ──→  PageText(page_number=44, text="...")

    load_page_texts("data/parsed_pages/gnn")
      → [PageText(1, ...), PageText(2, ...), ...]  (빈 페이지는 제외)
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List


@dataclass(frozen=True)
class PageText:
    """한 페이지의 텍스트를 담는 불변(frozen) 구조체.

    Attributes:
        page_number: 1-based 페이지 번호
        page_dir:    페이지 디렉토리 경로 (예: .../page_0001/)
        text_path:   text.txt 파일 경로
        text:        페이지 텍스트 내용
        source_document_id: 원본 PDF document_id
        source_dir:  parsed_pages/<corpus_id> 아래 PDF별 디렉토리 이름
        source_pdf:  원본 PDF 절대 경로
        source_pdf_name: 원본 PDF 파일명
        source_page_number: 원본 PDF 내 페이지 번호
    """
    page_number: int
    page_dir: Path
    text_path: Path
    text: str
    source_document_id: str = ""
    source_dir: str = ""
    source_pdf: str = ""
    source_pdf_name: str = ""
    source_page_number: int = 0

    @property
    def id(self) -> str:
        """corpus 전역 페이지 ID 문자열 (예: "page_0001")."""
        return f"page_{self.page_number:04d}"

    @property
    def source_id(self) -> str:
        """LLM prompt와 로그에 사용할 source 식별자."""
        if self.source_pdf_name and self.source_page_number:
            return f"{self.source_pdf_name}:page_{self.source_page_number:04d}"
        return self.id

    @property
    def source_key(self) -> str:
        """간결한 출처 식별자 (evidence block 연결 키).

        예: "19810010135.pdf:p4"
        """
        if self.source_pdf_name and self.source_page_number:
            return f"{self.source_pdf_name}:p{self.source_page_number}"
        return f"p{self.page_number}"

    @property
    def source_location(self) -> Dict[str, Any]:
        """graph JSON에 남길 source 위치 메타데이터."""
        return {
            "page": self.page_number,
            "page_id": self.id,
            "source_document_id": self.source_document_id,
            "source_dir": self.source_dir,
            "source_pdf": self.source_pdf,
            "source_pdf_name": self.source_pdf_name,
            "source_page": self.source_page_number or self.page_number,
        }


def load_page_texts(parsed_dir: str | Path) -> List[PageText]:
    """파싱 결과 디렉토리에서 모든 페이지의 텍스트를 로드합니다.

    page_*/text.txt 파일을 페이지 순서대로 읽고,
    텍스트가 비어있는 페이지는 건너뜁니다.

    Args:
        parsed_dir: 파싱 결과 디렉토리 경로
                    (예: "data/parsed_pages/gnn")

    Returns:
        List[PageText] — 비어있지 않은 페이지들의 텍스트 리스트 (페이지 순서)

    Raises:
        FileNotFoundError: 디렉토리 또는 text.txt가 없을 때
        ValueError:        비어있지 않은 페이지가 하나도 없을 때
    """
    root = Path(parsed_dir)
    if not root.exists():
        raise FileNotFoundError(f"Parsed directory not found: {root}")

    pages = []
    # source_dir/page_* 디렉토리를 corpus 전역 페이지 순서로 순회
    for page_dir in _iter_page_dirs(root):
        local_page_number = _page_number_from_dir(page_dir)
        text_path = page_dir / "text.txt"
        if not text_path.exists():
            raise FileNotFoundError(f"Missing parsed text file: {text_path}")
        text = text_path.read_text(encoding="utf-8")
        # 텍스트가 비어있는 페이지는 건너뜀 (스캔된 이미지 PDF 등)
        if not text.strip():
            continue
        source = _read_source_metadata(page_dir, local_page_number)
        page_number = int(source.get("global_page_number", local_page_number))
        pages.append(
            PageText(
                page_number=page_number,
                page_dir=page_dir,
                text_path=text_path,
                text=text,
                source_document_id=source.get("source_document_id", ""),
                source_dir=source.get("source_dir", page_dir.parent.name),
                source_pdf=source.get("source_pdf", ""),
                source_pdf_name=source.get("source_pdf_name", ""),
                source_page_number=int(source.get("source_page_number", local_page_number)),
            )
        )

    if not pages:
        raise ValueError(f"No non-empty page_*/text.txt files found under: {root}")
    return pages


def _iter_page_dirs(root: Path) -> List[Path]:
    """직접 page_* 또는 source_dir/page_* 구조를 모두 지원해 페이지를 반환합니다."""
    direct_page_dirs = [path for path in root.glob("page_*") if path.is_dir()]
    if direct_page_dirs:
        return sorted(direct_page_dirs, key=_page_sort_key)

    nested_page_dirs = [
        path
        for source_dir in sorted(root.iterdir())
        if source_dir.is_dir() and source_dir.name != "_sources" and not source_dir.name.startswith(".")
        for path in source_dir.glob("page_*")
        if path.is_dir()
    ]
    if nested_page_dirs:
        return sorted(nested_page_dirs, key=_page_sort_key)
    return []


def _page_sort_key(page_dir: Path) -> tuple[int, str]:
    """source.json의 global_page_number를 우선해 페이지를 정렬합니다."""
    source_path = page_dir / "source.json"
    if source_path.exists():
        try:
            with source_path.open("r", encoding="utf-8") as handle:
                payload = json.load(handle)
            return int(payload.get("global_page_number", 0)), str(page_dir)
        except Exception:
            pass
    return _page_number_from_dir(page_dir), str(page_dir)


def _page_number_from_dir(page_dir: Path) -> int:
    """디렉토리 이름에서 페이지 번호를 추출합니다.

    예: "page_0042" → 42

    Raises:
        ValueError: "page_NNNN" 형식이 아닐 때
    """
    match = re.fullmatch(r"page_(\d+)", page_dir.name)
    if match is None:
        raise ValueError(f"Invalid page directory name: {page_dir.name}")
    return int(match.group(1))


def _read_source_metadata(page_dir: Path, page_number: int) -> Dict[str, Any]:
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
    with source_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)

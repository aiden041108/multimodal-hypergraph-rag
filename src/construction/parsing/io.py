"""파싱 단계의 파일시스템 유틸리티.

PDF → document_id 생성, JSON/텍스트 파일 쓰기 등
파싱 결과물의 I/O를 담당하는 헬퍼 함수 모음입니다.

핵심 함수:
    stable_document_id(path) → str
        PDF 경로로부터 고유하고 안정적인 문서 ID를 생성합니다.
        예: "20-gnn-1.pdf" → "20_gnn_1_769c1133fcfe"
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Dict, List


def ensure_directory(path: Path) -> Path:
    """디렉토리가 없으면 생성합니다 (중간 경로 포함).

    Args:
        path: 생성할 디렉토리 경로

    Returns:
        Path — 생성된 디렉토리 경로 (체이닝용)
    """
    path.mkdir(parents=True, exist_ok=True)
    return path


def slugify(value: str) -> str:
    """문자열을 파일시스템 안전한 slug로 변환합니다.

    변환 규칙:
        1. 소문자로 변환
        2. 영숫자가 아닌 문자를 '_'로 치환
        3. 연속된 '_'를 하나로 합침
        4. 양쪽 '_' 제거

    예: "20-GNN-1" → "20_gnn_1"
        "Hello World!!!" → "hello_world"

    Args:
        value: 원본 문자열

    Returns:
        str — slug화된 문자열. 빈 문자열이면 "document" 반환.
    """
    value = value.strip().lower()
    value = re.sub(r"[^a-z0-9]+", "_", value)
    value = re.sub(r"_+", "_", value).strip("_")
    return value or "document"


def file_sha1(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """파일의 SHA-1 해시를 계산합니다.

    대용량 파일도 메모리 효율적으로 처리하기 위해
    chunk_size(기본 1MB)씩 읽어가며 해시를 업데이트합니다.

    Args:
        path:       파일 경로
        chunk_size: 한 번에 읽을 바이트 수 (기본: 1MB)

    Returns:
        str — 40자리 16진수 SHA-1 해시 문자열
    """
    digest = hashlib.sha1()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stable_document_id(path: Path) -> str:
    """
    PDF 경로로부터 고유하고 안정적인 문서 ID를 생성합니다.

    구성: {slugify(파일명)}_{sha1_앞_12자리}
    동일한 PDF 파일을 다시 파싱해도 같은 ID가 생성됩니다.

    예: Path("data/raw/gnn/20-gnn-1.pdf")
        → slugify("20-gnn-1") = "20_gnn_1"
        → file_sha1(...)[:12] = "769c1133fcfe"
        → "20_gnn_1_769c1133fcfe"

    Args:
        path: PDF 파일 경로

    Returns:
        str — 문서 고유 ID (예: "20_gnn_1_769c1133fcfe")
    """
    return f"{slugify(path.stem)}_{file_sha1(path)[:12]}"


def resolve_input_path(value: str | Path, project_root: Path | None = None) -> Path:
    """CLI 입력 경로를 실제 파일/디렉토리 경로로 해석합니다.

    "gnn"처럼 경로 구분자가 없는 bare corpus id는 data/raw, data/raw_pdfs
    아래를 먼저 확인합니다. 명시적 경로("./gnn", "data/raw/gnn")는 해당
    경로를 먼저 확인합니다.
    """
    raw_text = str(value).strip()
    raw_path = Path(value).expanduser()
    candidates = [raw_path]
    if raw_path.is_absolute() or project_root is None:
        candidates = [raw_path]
    elif len(raw_path.parts) == 1 and not raw_text.startswith((".", "~")):
        candidates = [
            project_root / "data" / "raw" / raw_path,
            project_root / "data" / "raw_pdfs" / raw_path,
            project_root / raw_path,
            raw_path,
        ]
    else:
        candidates = [
            raw_path,
            project_root / raw_path,
            project_root / "data" / "raw" / raw_path,
            project_root / "data" / "raw_pdfs" / raw_path,
        ]

    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    return raw_path.resolve()


def collect_pdfs(input_dir: str | Path) -> List[Path]:
    """PDF 디렉토리 바로 아래의 처리 대상 PDF 목록을 수집합니다."""
    path = Path(input_dir)
    if path.is_dir():
        return sorted(pdf.resolve() for pdf in path.glob("*.pdf"))
    return []


def stable_corpus_id(input_dir: str | Path, pdf_files: List[Path]) -> str:
    """PDF 디렉토리 이름으로 corpus ID를 생성합니다."""
    root = Path(input_dir)
    return slugify(root.name)


def write_json(payload: Dict[str, Any], output_path: Path) -> Path:
    """딕셔너리를 JSON 파일로 저장합니다.

    - 부모 디렉토리가 없으면 자동 생성
    - ensure_ascii=False: 한글 등 유니코드를 그대로 저장
    - indent=2: 사람이 읽기 쉽도록 들여쓰기
    - default=str: datetime 등 직렬화 불가능한 타입을 str로 변환

    Args:
        payload:     저장할 딕셔너리
        output_path: 출력 파일 경로

    Returns:
        Path — 저장된 파일 경로
    """
    ensure_directory(output_path.parent)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, default=str)
        handle.write("\n")
    return output_path


def write_text(text: str, output_path: Path) -> Path:
    """텍스트를 파일로 저장합니다.

    - 부모 디렉토리가 없으면 자동 생성
    - 후행 공백 제거 + 줄바꿈 추가

    Args:
        text:        저장할 텍스트
        output_path: 출력 파일 경로

    Returns:
        Path — 저장된 파일 경로
    """
    ensure_directory(output_path.parent)
    with output_path.open("w", encoding="utf-8") as handle:
        handle.write(text.rstrip())
        handle.write("\n")
    return output_path

"""知识库离线资产的统一目录解析。

布局：
    <RAG_DATA_ROOT>/raw/<document_id>/v<N>/
    <RAG_DATA_ROOT>/mineru/<document_id>/v<N>/
    <RAG_DATA_ROOT>/processed/<document_id>/v<N>/
"""

from __future__ import annotations

import os
import re
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent


def _resolve_path(raw: str) -> Path:
    path = Path(raw).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def data_root() -> Path:
    return _resolve_path(os.getenv("RAG_DATA_ROOT", "").strip() or "data")


def document_id(default: str = "quickbi_whitepaper") -> str:
    value = os.getenv("DOCUMENT_ID", "").strip() or default
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", value):
        raise ValueError("DOCUMENT_ID 只能包含字母、数字、下划线、点和短横线")
    return value


def version_label() -> str:
    explicit = os.getenv("DOCUMENT_VERSION", "").strip()
    if explicit:
        if re.fullmatch(r"v\d+", explicit):
            return explicit
        if explicit.isdigit():
            return f"v{int(explicit)}"
        raise ValueError("DOCUMENT_VERSION 必须是 v1/v2 或整数形式")
    corpus_version = os.getenv("CORPUS_VERSION", "1").strip() or "1"
    if not corpus_version.isdigit() or int(corpus_version) < 1:
        raise ValueError("CORPUS_VERSION 必须是正整数")
    return f"v{int(corpus_version)}"


def stage_dir(
    stage: str,
    *,
    default_document_id: str = "quickbi_whitepaper",
) -> Path:
    return data_root() / stage / document_id(default_document_id) / version_label()


def raw_pdf_path(
    *,
    default_document_id: str = "quickbi_whitepaper",
    fallback_env: str = "PDF_PATH",
) -> Path:
    explicit = os.getenv("RAG_PDF_PATH", "").strip()
    if explicit:
        return _resolve_path(explicit)
    directory = stage_dir("raw", default_document_id=default_document_id)
    pdfs = sorted(directory.glob("*.pdf")) if directory.is_dir() else []
    if len(pdfs) == 1:
        return pdfs[0]
    legacy = os.getenv(fallback_env, "").strip()
    if legacy:
        return _resolve_path(legacy)
    return directory / "document.pdf"

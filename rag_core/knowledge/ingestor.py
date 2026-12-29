"""多文档入库：解析 → VLM 增强 → 切块 → Embedding → staging → active。"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import build_vector_index as vector_builder
import query_rag as legacy
from storage_layout import raw_pdf_path

from ..config import CoreConfig
from ..storage import Database
from .store import KnowledgeBaseStore


SUPPORTED_SUFFIXES = {
    ".pdf", ".doc", ".docx", ".ppt", ".pptx", ".xls", ".xlsx",
    ".png", ".jpg", ".jpeg",
}


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class DocumentIngestor:
    def __init__(
        self,
        *,
        core_config: CoreConfig | None = None,
        rag_config: legacy.Config | None = None,
        vector_config: Any | None = None,
    ):
        self.core = core_config or CoreConfig.load()
        self.rag = rag_config or legacy.Config.load()
        self.project_root = Path(__file__).resolve().parents[2]
        self.store = KnowledgeBaseStore(Database(self.core.db_path), self.core.kb_id)
        self.store.register_kb(
            name="Quick BI 知识库",
            chroma_collection=self.rag.collection_name,
            embedding_model=self.rag.embedding_model,
            embedding_dimension=self.rag.embedding_dimension,
        )
        legacy_pdf = raw_pdf_path()
        self.store.import_legacy_if_empty(
            chunks_path=self.rag.chunks_path,
            source_path=legacy_pdf if legacy_pdf.is_file() else None,
        )
        self.vector_config = vector_config or vector_builder.Config.load()

    @contextmanager
    def _lock(self) -> Iterator[None]:
        lock_path = self.core.db_path.parent / ".kb_ingest.lock"
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            descriptor = os.open(
                str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY
            )
            os.write(descriptor, f"{os.getpid()} {datetime.now(timezone.utc).isoformat()}".encode())
            os.close(descriptor)
        except FileExistsError as exc:
            raise RuntimeError(f"已有入库任务正在运行（锁文件：{lock_path}）") from exc
        try:
            yield
        finally:
            lock_path.unlink(missing_ok=True)

    def _run_script(
        self,
        script: str,
        overrides: dict[str, str],
        *,
        log_path: Path,
    ) -> None:
        env = os.environ.copy()
        env.update(overrides)
        env["PYTHONUTF8"] = "1"
        env["PYTHONUNBUFFERED"] = "1"
        command = [sys.executable, str(self.project_root / script)]
        completed = subprocess.run(
            command,
            cwd=self.project_root,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(completed.stdout, encoding="utf-8")
        if completed.returncode != 0:
            tail = "\n".join(completed.stdout.splitlines()[-20:])
            raise RuntimeError(f"{script} 失败（退出码 {completed.returncode}）：\n{tail}")

    @staticmethod
    def _validate_document_id(value: str) -> str:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{1,100}", value):
            raise ValueError("document_id 只能包含字母、数字、下划线、点和短横线")
        return value

    def ingest(
        self,
        file_path: str | Path,
        *,
        document_id: str | None = None,
        title: str | None = None,
        force: bool = False,
        job_id: str | None = None,
    ) -> dict[str, Any]:
        source = Path(file_path).expanduser().resolve()
        if not source.is_file():
            raise FileNotFoundError(f"文档不存在：{source}")
        if source.suffix.lower() not in SUPPORTED_SUFFIXES:
            raise ValueError(f"暂不支持的文档类型：{source.suffix}")
        sha256 = _sha256_file(source)

        if document_id is None:
            duplicate = self.store.find_active_by_sha(sha256)
            if duplicate and not force:
                if job_id:
                    self.store.finish_skipped_job(
                        job_id,
                        document_id=duplicate["id"],
                        revision_id=duplicate["active_revision_id"],
                    )
                return {
                    "status": "skipped", "reason": "duplicate_content",
                    "document_id": duplicate["id"],
                    "revision_id": duplicate["active_revision_id"],
                }
            document_id = f"doc_{uuid.uuid4().hex[:12]}"
            existing_doc = None
            operation = "add"
        else:
            document_id = self._validate_document_id(document_id)
            existing_doc = self.store.get_document(document_id)
            duplicate = self.store.find_active_by_sha(sha256)
            if (
                existing_doc and duplicate
                and duplicate["id"] == document_id and not force
            ):
                if job_id:
                    self.store.finish_skipped_job(
                        job_id,
                        document_id=document_id,
                        revision_id=existing_doc["active_revision_id"],
                    )
                return {
                    "status": "skipped", "reason": "unchanged_content",
                    "document_id": document_id,
                    "revision_id": existing_doc["active_revision_id"],
                }
            operation = "update" if existing_doc else "add"

        with self._lock():
            return self._ingest_locked(
                source, document_id=document_id,
                title=title or source.stem, sha256=sha256,
                operation=operation, existing_doc=existing_doc,
                job_id=job_id,
            )

    def _ingest_locked(
        self,
        source: Path,
        *,
        document_id: str,
        title: str,
        sha256: str,
        operation: str,
        existing_doc: dict[str, Any] | None,
        job_id: str | None,
    ) -> dict[str, Any]:
        revision_id = (
            datetime.now(timezone.utc).strftime("rev_%Y%m%d%H%M%S_")
            + uuid.uuid4().hex[:6]
        )
        expected_revision_no = self.store.next_revision_no(document_id)
        version_label = f"v{expected_revision_no}"
        data_root = self.core.kb_data_dir
        source_dir = data_root / "raw" / document_id / version_label
        mineru_dir = data_root / "mineru" / document_id / version_label
        processed_dir = data_root / "processed" / document_id / version_label
        logs_dir = data_root / "logs" / document_id / version_label
        source_dir.mkdir(parents=True, exist_ok=False)
        copied_source = source_dir / source.name
        shutil.copy2(source, copied_source)

        revision_id, revision_no = self.store.create_revision(
            document_id=document_id, title=title, filename=source.name,
            sha256=sha256, source_path=copied_source,
            mineru_output_dir=mineru_dir, processed_dir=processed_dir,
            revision_id=revision_id,
        )
        if revision_no != expected_revision_no:
            raise RuntimeError(
                f"revision 编号发生变化：预期 v{expected_revision_no}，实际 v{revision_no}"
            )
        if job_id:
            self.store.start_job(
                job_id,
                document_id=document_id,
                revision_id=revision_id,
                operation=operation,
                stage="created",
            )
        else:
            job_id = self.store.create_job(
                document_id,
                revision_id,
                operation,
                "created",
                title=title,
                filename=source.name,
            )
        collection = vector_builder.open_collection(
            self.vector_config, rebuild=False
        )
        uploaded_ids: list[str] = []
        old_revision_id = (
            existing_doc.get("active_revision_id") if existing_doc else None
        )
        old_ids = (
            self.store.get_revision_chunk_ids(old_revision_id)
            if old_revision_id else []
        )

        try:
            print(f"[{revision_id}] MinerU + VLM 图片增强…", flush=True)
            self.store.update_job(job_id, status="running", stage="mineru_and_vlm")
            self._run_script(
                "enrich_content_list_v2.py",
                {
                    "RAG_PDF_PATH": str(copied_source),
                    "RAG_MINERU_OUTPUT_DIR": str(mineru_dir),
                    "MINERU_DATA_ID": f"{document_id}:{revision_id}",
                    "MINERU_V2_JSON_PATH": "",
                },
                log_path=logs_dir / "parse_and_vlm.log",
            )

            print(f"[{revision_id}] 标准化与切块…", flush=True)
            self.store.update_job(job_id, status="running", stage="chunking")
            composite_id = f"{document_id}__{revision_id}"
            self._run_script(
                "build_chunks.py",
                {
                    "RAG_MINERU_OUTPUT_DIR": str(mineru_dir),
                    "MINERU_V2_JSON_PATH": "",
                    "RAG_PROCESSED_OUTPUT_DIR": str(processed_dir),
                    "DOCUMENT_ID": composite_id,
                    "DOCUMENT_TITLE": title,
                    "CORPUS_VERSION": str(revision_no),
                },
                log_path=logs_dir / "chunking.log",
            )
            chunks_path = processed_dir / "chunks.jsonl"
            chunks = [
                json.loads(line)
                for line in chunks_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            if not chunks:
                raise RuntimeError("切块结果为空")
            for chunk in chunks:
                chunk["kb_id"] = self.core.kb_id
                chunk["document_id"] = document_id
                chunk["revision_id"] = revision_id
                chunk["document_version"] = revision_no
                chunk["document_title"] = title
            self.store.stage_chunks(revision_id, document_id, chunks)

            print(f"[{revision_id}] 写入共享向量库（{len(chunks)} 条）…", flush=True)
            self.store.update_job(job_id, status="running", stage="embedding")
            for start in range(0, len(chunks), self.vector_config.batch_size):
                batch = chunks[start : start + self.vector_config.batch_size]
                vectors, _tokens = vector_builder.request_embeddings(
                    self.vector_config,
                    [str(chunk["embedding_text"]) for chunk in batch],
                )
                collection.upsert(
                    ids=[str(chunk["chunk_id"]) for chunk in batch],
                    embeddings=vectors,
                    metadatas=[self._chroma_metadata(chunk) for chunk in batch],
                )
                uploaded_ids.extend(str(chunk["chunk_id"]) for chunk in batch)
                print(
                    f"[{revision_id}] 向量化 {min(start + len(batch), len(chunks))}/{len(chunks)}",
                    flush=True,
                )

            self.store.activate_revision(
                document_id=document_id, revision_id=revision_id,
                chunk_count=len(chunks),
            )
            self.store.update_job(job_id, status="succeeded", stage="active")
            if old_ids and old_revision_id != revision_id:
                collection.delete(ids=old_ids)
            return {
                "status": "succeeded", "operation": operation, "job_id": job_id,
                "kb_id": self.core.kb_id, "document_id": document_id,
                "revision_id": revision_id, "revision_no": revision_no,
                "chunks": len(chunks), "processed_dir": str(processed_dir),
                "replaced_revision_id": old_revision_id,
            }
        except Exception as exc:
            if uploaded_ids:
                try:
                    collection.delete(ids=uploaded_ids)
                except Exception:
                    pass
            self.store.fail_revision(revision_id, str(exc))
            self.store.update_job(
                job_id, status="failed", stage="failed", error=str(exc)
            )
            raise

    def _chroma_metadata(self, chunk: dict[str, Any]) -> dict[str, Any]:
        pages = chunk.get("pages") or [chunk.get("page_start")]
        return {
            "kb_id": self.core.kb_id,
            "document_id": str(chunk["document_id"]),
            "revision_id": str(chunk["revision_id"]),
            "document_version": int(chunk.get("document_version") or 1),
            "document_title": str(chunk.get("document_title") or ""),
            "content_type": str(chunk.get("content_type") or "text"),
            "page_start": int(chunk.get("page_start") or 0),
            "page_end": int(chunk.get("page_end") or chunk.get("page_start") or 0),
            "pages_json": json.dumps(pages, ensure_ascii=False),
            "chunk_hash": str(chunk.get("chunk_hash") or ""),
            "embedding_input_hash": hashlib.sha256(
                str(chunk.get("embedding_text") or "").encode()
            ).hexdigest(),
            "embedding_model": self.rag.embedding_model,
            "embedding_dimension": self.rag.embedding_dimension,
            "chunker_version": str(chunk.get("chunker_version") or ""),
        }

    def delete(self, document_id: str) -> dict[str, Any]:
        with self._lock():
            document = self.store.get_document(document_id)
            if document is None:
                raise ValueError(f"文档不存在：{document_id}")
            old_revision = document.get("active_revision_id")
            collection = vector_builder.open_collection(
                self.vector_config, rebuild=False
            )
            ids = self.store.delete_document(document_id)
            if ids:
                collection.delete(ids=ids)
            return {
                "status": "deleted", "document_id": document_id,
                "revision_id": old_revision, "vectors_deleted": len(ids),
            }

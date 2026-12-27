"""网页端持久知识库上传：校验文件、登记任务并交给单个后台 worker。"""

from __future__ import annotations

import os
import queue
import re
import shutil
import threading
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from fastapi import UploadFile

from rag_core.config import CoreConfig
from rag_core.knowledge.ingestor import DocumentIngestor
from rag_core.knowledge.store import KnowledgeBaseStore
from rag_core.storage.database import Database


ALLOWED_UPLOAD_SUFFIXES = {".pdf"}
MAX_TITLE_CHARS = 120
UPLOAD_CHUNK_BYTES = 1024 * 1024
WINDOWS_RESERVED_NAMES = {
    "CON", "PRN", "AUX", "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
}


class UploadError(Exception):
    def __init__(self, status_code: int, detail: str):
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


@dataclass(frozen=True)
class _UploadTask:
    job_id: str
    job_dir: Path
    source_path: Path
    title: str
    document_id: str | None


class KnowledgeUploadManager:
    """本地单管理员模式下的上传队列。

    该队列只在当前 Web 进程内串行消费任务；知识库原有文件锁继续负责
    防止网页 worker 与 CLI 入库并发修改同一向量集合。
    """

    def __init__(
        self,
        *,
        core_config: CoreConfig | None = None,
        ingestor_factory: Callable[[], DocumentIngestor] | None = None,
        max_upload_bytes: int | None = None,
        max_pending_jobs: int = 5,
    ):
        self.core = core_config or CoreConfig.load()
        self.database = Database(self.core.db_path)
        self.database.initialize()
        self.store = KnowledgeBaseStore(self.database, self.core.kb_id)
        self.upload_root = (
            self.core.kb_data_dir.parent / "kb_uploads" / self.core.kb_id
        ).resolve()
        self.max_upload_bytes = (
            max_upload_bytes
            if max_upload_bytes is not None
            else self._load_max_upload_bytes()
        )
        self.max_pending_jobs = max(1, int(max_pending_jobs))
        self._ingestor_factory = ingestor_factory or (
            lambda: DocumentIngestor(core_config=self.core)
        )
        self._ingestor: DocumentIngestor | None = None
        self._ingestor_lock = threading.Lock()
        self._submit_lock = threading.Lock()
        self._queue: queue.Queue[_UploadTask | None] = queue.Queue()
        self._closed = False
        self.store.fail_interrupted_queued_jobs()
        self._worker = threading.Thread(
            target=self._worker_loop,
            name="kb-upload-worker",
            daemon=True,
        )
        self._worker.start()

    @staticmethod
    def _load_max_upload_bytes() -> int:
        raw = os.getenv("KB_UPLOAD_MAX_MB", "50").strip()
        try:
            megabytes = int(raw)
        except ValueError as exc:
            raise ValueError("KB_UPLOAD_MAX_MB 必须是整数") from exc
        if not 1 <= megabytes <= 1024:
            raise ValueError("KB_UPLOAD_MAX_MB 必须在 1 到 1024 之间")
        return megabytes * 1024 * 1024

    @property
    def max_upload_mb(self) -> int:
        return max(1, self.max_upload_bytes // (1024 * 1024))

    def _get_ingestor(self) -> DocumentIngestor:
        with self._ingestor_lock:
            if self._ingestor is None:
                self._ingestor = self._ingestor_factory()
            return self._ingestor

    @staticmethod
    def _safe_filename(raw_filename: str | None) -> str:
        # 同时兼容 Windows 反斜杠与 POSIX 斜杠，只保留最后一段文件名。
        name = (raw_filename or "").replace("\\", "/").split("/")[-1].strip()
        if not name or name in {".", ".."} or "\x00" in name:
            raise UploadError(400, "文件名不合法")
        name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name).rstrip(" .")
        if not name:
            raise UploadError(400, "文件名不合法")
        suffix = Path(name).suffix.lower()
        if suffix not in ALLOWED_UPLOAD_SUFFIXES:
            raise UploadError(415, "网页上传当前只支持 PDF 文件")
        stem = name[: -len(suffix)].strip(" .") or "document"
        if stem.upper() in WINDOWS_RESERVED_NAMES:
            stem = f"_{stem}"
        if len(stem) > 150:
            stem = stem[:150].rstrip(" .")
        return f"{stem}{suffix}"

    @staticmethod
    def _clean_title(title: str | None, filename: str) -> str:
        cleaned = " ".join((title or "").strip().split())
        if not cleaned:
            cleaned = Path(filename).stem
        if len(cleaned) > MAX_TITLE_CHARS:
            raise UploadError(400, f"文档标题不能超过 {MAX_TITLE_CHARS} 个字符")
        return cleaned

    @staticmethod
    def _validate_document_id(document_id: str | None) -> str | None:
        cleaned = (document_id or "").strip()
        if not cleaned:
            return None
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{1,100}", cleaned):
            raise UploadError(
                400, "document_id 只能包含字母、数字、下划线、点和短横线"
            )
        return cleaned

    async def submit(
        self,
        upload: UploadFile,
        *,
        title: str = "",
        document_id: str = "",
    ) -> dict[str, Any]:
        safe_name = self._safe_filename(upload.filename)
        clean_title = self._clean_title(title, safe_name)
        target_document_id = self._validate_document_id(document_id)
        if target_document_id:
            document = self.store.get_document(target_document_id)
            if document is None or document.get("status") == "deleted":
                raise UploadError(404, f"要更新的文档不存在：{target_document_id}")
            operation = "update"
        else:
            operation = "add"

        upload_root = self.upload_root.resolve()
        temporary_id = uuid.uuid4().hex
        job_dir = (upload_root / temporary_id).resolve()
        if job_dir.parent != upload_root:
            raise UploadError(400, "上传目录不合法")
        job_dir.mkdir(parents=True, exist_ok=False)
        source_path = job_dir / safe_name
        total = 0
        header_sample = b""
        try:
            try:
                with source_path.open("xb") as handle:
                    while True:
                        chunk = await upload.read(UPLOAD_CHUNK_BYTES)
                        if not chunk:
                            break
                        total += len(chunk)
                        if total > self.max_upload_bytes:
                            raise UploadError(
                                413,
                                f"文件超过上限 {self.max_upload_mb} MB",
                            )
                        if len(header_sample) < 1024:
                            header_sample += chunk[: 1024 - len(header_sample)]
                        handle.write(chunk)
            finally:
                await upload.close()

            if total == 0:
                raise UploadError(400, "上传文件为空")
            if b"%PDF-" not in header_sample:
                raise UploadError(400, "文件内容不是有效的 PDF")

            with self._submit_lock:
                if self.store.count_pending_jobs() >= self.max_pending_jobs:
                    raise UploadError(
                        429,
                        f"已有 {self.max_pending_jobs} 个任务在排队或处理中，请稍后再试",
                    )
                job_id = self.store.create_queued_job(
                    document_id=target_document_id,
                    operation=operation,
                    title=clean_title,
                    filename=safe_name,
                )
                task = _UploadTask(
                    job_id=job_id,
                    job_dir=job_dir,
                    source_path=source_path,
                    title=clean_title,
                    document_id=target_document_id,
                )
                self._queue.put(task)
        except Exception:
            shutil.rmtree(job_dir, ignore_errors=True)
            raise

        return {
            "job": self.store.get_job(job_id),
            "message": "已加入解析队列",
        }

    def snapshot(self) -> dict[str, Any]:
        try:
            kb = self.store.get_kb()
        except RuntimeError:
            kb = None
        documents = [
            item
            for item in self.store.list_documents()
            if item.get("status") != "deleted"
        ]
        jobs = self.store.list_jobs(limit=20)
        return {
            "kb": kb,
            "documents": documents,
            "jobs": jobs,
            "active_chunks": len(self.store.get_active_chunks()),
            "mode": "local",
            "limits": {
                "max_upload_mb": self.max_upload_mb,
                "max_pending_jobs": self.max_pending_jobs,
                "read_only": False,
            },
        }

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        return self.store.get_job(job_id)

    def delete_document(self, document_id: str) -> dict[str, Any]:
        document = self.store.get_document(document_id)
        if document is None or document.get("status") == "deleted":
            raise UploadError(404, f"文档不存在：{document_id}")
        for job in self.store.list_jobs(limit=100):
            if (
                job.get("document_id") == document_id
                and job.get("status") in {"queued", "running"}
            ):
                raise UploadError(409, "该文档有入库任务正在排队或处理，请稍后再删除")
        try:
            return self._get_ingestor().delete(document_id)
        except RuntimeError as exc:
            if "已有入库任务正在运行" in str(exc):
                raise UploadError(409, "当前有其他入库任务正在运行，请稍后再删除") from exc
            raise
        except ValueError as exc:
            raise UploadError(404, str(exc)) from exc

    def _worker_loop(self) -> None:
        while True:
            task = self._queue.get()
            if task is None:
                self._queue.task_done()
                return
            try:
                ingestor = self._get_ingestor()
                ingestor.ingest(
                    task.source_path,
                    document_id=task.document_id,
                    title=task.title,
                    job_id=task.job_id,
                )
            except Exception as exc:
                message = str(exc).strip() or type(exc).__name__
                try:
                    self.store.update_job(
                        task.job_id,
                        status="failed",
                        stage="failed",
                        error=message,
                    )
                except Exception:
                    pass
            finally:
                shutil.rmtree(task.job_dir, ignore_errors=True)
                self._queue.task_done()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._queue.put(None)


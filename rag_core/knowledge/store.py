"""SQLite 中的知识库、文档版本、任务与 active Chunks。"""

from __future__ import annotations

import hashlib
import json
import uuid
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..storage.database import Database


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class KnowledgeBaseStore:
    def __init__(self, database: Database, kb_id: str):
        self.database = database
        self.kb_id = kb_id
        database.initialize()

    def register_kb(
        self,
        *,
        name: str,
        chroma_collection: str,
        embedding_model: str,
        embedding_dimension: int,
    ) -> dict[str, Any]:
        now = _now()
        with closing(self.database.connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT * FROM knowledge_bases WHERE id=?", (self.kb_id,)
            ).fetchone()
            if row is None:
                conn.execute(
                    """INSERT INTO knowledge_bases
                       (id,name,chroma_collection,embedding_model,embedding_dimension,
                        generation,created_at,updated_at)
                       VALUES(?,?,?,?,?,1,?,?)""",
                    (
                        self.kb_id,
                        name,
                        chroma_collection,
                        embedding_model,
                        embedding_dimension,
                        now,
                        now,
                    ),
                )
            else:
                if (
                    row["chroma_collection"] != chroma_collection
                    or row["embedding_model"] != embedding_model
                    or int(row["embedding_dimension"]) != embedding_dimension
                ):
                    raise RuntimeError("现有知识库的向量模型/collection 配置与当前配置不一致")
            conn.execute("COMMIT")
        return self.get_kb()

    def get_kb(self) -> dict[str, Any]:
        with closing(self.database.connect()) as conn:
            row = conn.execute(
                "SELECT * FROM knowledge_bases WHERE id=?", (self.kb_id,)
            ).fetchone()
        if row is None:
            raise RuntimeError(f"知识库尚未注册：{self.kb_id}")
        return dict(row)

    def get_generation(self) -> int:
        return int(self.get_kb()["generation"])

    def import_legacy_if_empty(
        self,
        *,
        chunks_path: Path,
        source_path: Path | None,
    ) -> bool:
        """把改造前的单文档 chunks.jsonl 登记为 revision 1，不重写向量。"""
        with closing(self.database.connect()) as conn:
            count = conn.execute(
                "SELECT COUNT(*) FROM kb_documents WHERE kb_id=?", (self.kb_id,)
            ).fetchone()[0]
        if count:
            return False
        if not chunks_path.is_file():
            return False
        chunks = [
            json.loads(line)
            for line in chunks_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if not chunks:
            return False
        first = chunks[0]
        document_id = str(first.get("document_id") or "quickbi_whitepaper")
        # 面向用户的文档名优先使用原文件名；V2 的第一个一级标题可能是封面宣传语。
        title = (
            source_path.stem
            if source_path is not None
            else str(first.get("document_title") or document_id)
        )
        sha = None
        if source_path and source_path.is_file():
            sha = hashlib.sha256(source_path.read_bytes()).hexdigest()
        revision_id = f"rev_legacy_{document_id}"
        now = _now()
        with closing(self.database.connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            existing = conn.execute(
                "SELECT id FROM kb_documents WHERE id=?", (document_id,)
            ).fetchone()
            if existing:
                conn.execute("COMMIT")
                return False
            conn.execute(
                """INSERT INTO kb_documents
                   (id,kb_id,title,source_filename,active_revision_id,status,created_at,updated_at)
                   VALUES(?,?,?,?,?,?,?,?)""",
                (
                    document_id,
                    self.kb_id,
                    title,
                    source_path.name if source_path else chunks_path.name,
                    revision_id,
                    "active",
                    now,
                    now,
                ),
            )
            conn.execute(
                """INSERT INTO kb_document_revisions
                   (id,document_id,kb_id,revision_no,sha256,status,source_path,
                    processed_dir,chunk_count,created_at,activated_at)
                   VALUES(?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    revision_id,
                    document_id,
                    self.kb_id,
                    1,
                    sha,
                    "active",
                    str(source_path) if source_path else None,
                    str(chunks_path.parent),
                    len(chunks),
                    now,
                    now,
                ),
            )
            for index, chunk in enumerate(chunks):
                normalized = dict(chunk)
                normalized["kb_id"] = self.kb_id
                normalized["document_id"] = document_id
                normalized["revision_id"] = revision_id
                normalized["document_title"] = title
                conn.execute(
                    """INSERT INTO kb_chunks
                       (chunk_id,kb_id,document_id,revision_id,ordinal,chunk_json)
                       VALUES(?,?,?,?,?,?)""",
                    (
                        str(chunk["chunk_id"]),
                        self.kb_id,
                        document_id,
                        revision_id,
                        index,
                        json.dumps(normalized, ensure_ascii=False),
                    ),
                )
            conn.execute("COMMIT")
        return True

    def repair_legacy_titles_from_source(self) -> list[dict[str, str]]:
        """修正旧单文档迁移：展示名用原文件名，向量 embedding_text 保持不变。"""
        repaired: list[dict[str, str]] = []
        with closing(self.database.connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            rows = conn.execute(
                """SELECT d.id,d.title,d.source_filename,d.active_revision_id
                   FROM kb_documents d
                   WHERE d.kb_id=? AND d.active_revision_id LIKE 'rev_legacy_%'
                     AND d.source_filename IS NOT NULL""",
                (self.kb_id,),
            ).fetchall()
            for row in rows:
                wanted = Path(row["source_filename"]).stem
                if not wanted or wanted == row["title"]:
                    continue
                conn.execute(
                    "UPDATE kb_documents SET title=?,updated_at=? WHERE id=?",
                    (wanted, _now(), row["id"]),
                )
                chunk_rows = conn.execute(
                    "SELECT chunk_id,chunk_json FROM kb_chunks WHERE document_id=? AND revision_id=?",
                    (row["id"], row["active_revision_id"]),
                ).fetchall()
                for chunk_row in chunk_rows:
                    chunk = json.loads(chunk_row["chunk_json"])
                    chunk["document_title"] = wanted
                    conn.execute(
                        "UPDATE kb_chunks SET chunk_json=? WHERE chunk_id=?",
                        (json.dumps(chunk, ensure_ascii=False), chunk_row["chunk_id"]),
                    )
                conn.execute(
                    "UPDATE message_sources SET document_title=? WHERE document_id=?",
                    (wanted, row["id"]),
                )
                # 旧缓存来源里保存了旧展示名，直接失效等待重建。
                conn.execute("UPDATE answer_cache SET invalidated=1")
                repaired.append(
                    {"document_id": row["id"], "old_title": row["title"], "new_title": wanted}
                )
            conn.execute("COMMIT")
        return repaired

    def get_active_chunks(self) -> dict[str, dict[str, Any]]:
        with closing(self.database.connect()) as conn:
            rows = conn.execute(
                """SELECT c.chunk_id,c.chunk_json
                   FROM kb_chunks c
                   JOIN kb_documents d
                     ON d.id=c.document_id AND d.active_revision_id=c.revision_id
                   WHERE c.kb_id=? AND d.status='active'
                   ORDER BY c.document_id,c.ordinal""",
                (self.kb_id,),
            ).fetchall()
        return {
            row["chunk_id"]: json.loads(row["chunk_json"]) for row in rows
        }

    def get_document(self, document_id: str) -> dict[str, Any] | None:
        with closing(self.database.connect()) as conn:
            row = conn.execute(
                "SELECT * FROM kb_documents WHERE id=? AND kb_id=?",
                (document_id, self.kb_id),
            ).fetchone()
        return dict(row) if row else None

    def find_active_by_sha(self, sha256: str) -> dict[str, Any] | None:
        with closing(self.database.connect()) as conn:
            row = conn.execute(
                """SELECT d.*,r.sha256,r.chunk_count
                   FROM kb_documents d
                   JOIN kb_document_revisions r ON r.id=d.active_revision_id
                   WHERE d.kb_id=? AND d.status='active' AND r.sha256=?
                   LIMIT 1""",
                (self.kb_id, sha256),
            ).fetchone()
        return dict(row) if row else None

    def list_documents(self) -> list[dict[str, Any]]:
        with closing(self.database.connect()) as conn:
            rows = conn.execute(
                """SELECT d.id,d.title,d.status,d.active_revision_id,d.updated_at,
                          r.revision_no,r.sha256,r.chunk_count,r.activated_at
                   FROM kb_documents d
                   LEFT JOIN kb_document_revisions r ON r.id=d.active_revision_id
                   WHERE d.kb_id=?
                   ORDER BY d.created_at""",
                (self.kb_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def create_revision(
        self,
        *,
        document_id: str,
        title: str,
        filename: str,
        sha256: str,
        source_path: Path,
        mineru_output_dir: Path,
        processed_dir: Path,
        revision_id: str | None = None,
    ) -> tuple[str, int]:
        revision_id = revision_id or (
            datetime.now(timezone.utc).strftime("rev_%Y%m%d%H%M%S_")
            + uuid.uuid4().hex[:6]
        )
        now = _now()
        with closing(self.database.connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            doc = conn.execute(
                "SELECT id FROM kb_documents WHERE id=?", (document_id,)
            ).fetchone()
            if doc is None:
                conn.execute(
                    """INSERT INTO kb_documents
                       (id,kb_id,title,source_filename,active_revision_id,status,created_at,updated_at)
                       VALUES(?,?,?,?,NULL,'indexing',?,?)""",
                    (document_id, self.kb_id, title, filename, now, now),
                )
            else:
                conn.execute(
                    """UPDATE kb_documents
                       SET title=?,source_filename=?,
                           status=CASE WHEN active_revision_id IS NULL THEN 'indexing' ELSE status END,
                           updated_at=?
                       WHERE id=?""",
                    (title, filename, now, document_id),
                )
            revision_no = int(
                conn.execute(
                    "SELECT COALESCE(MAX(revision_no),0)+1 FROM kb_document_revisions WHERE document_id=?",
                    (document_id,),
                ).fetchone()[0]
            )
            conn.execute(
                """INSERT INTO kb_document_revisions
                   (id,document_id,kb_id,revision_no,sha256,status,source_path,
                    mineru_output_dir,processed_dir,chunk_count,created_at)
                   VALUES(?,?,?,?,?,?,?,?,?,0,?)""",
                (
                    revision_id,
                    document_id,
                    self.kb_id,
                    revision_no,
                    sha256,
                    "building",
                    str(source_path),
                    str(mineru_output_dir),
                    str(processed_dir),
                    now,
                ),
            )
            conn.execute("COMMIT")
        return revision_id, revision_no

    def next_revision_no(self, document_id: str) -> int:
        with closing(self.database.connect()) as conn:
            row = conn.execute(
                """SELECT COALESCE(MAX(revision_no),0)+1
                   FROM kb_document_revisions WHERE document_id=?""",
                (document_id,),
            ).fetchone()
        return int(row[0])

    def stage_chunks(
        self, revision_id: str, document_id: str, chunks: list[dict[str, Any]]
    ) -> None:
        with closing(self.database.connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute("DELETE FROM kb_chunks WHERE revision_id=?", (revision_id,))
            for index, chunk in enumerate(chunks):
                normalized = dict(chunk)
                normalized["kb_id"] = self.kb_id
                normalized["document_id"] = document_id
                normalized["revision_id"] = revision_id
                conn.execute(
                    """INSERT INTO kb_chunks
                       (chunk_id,kb_id,document_id,revision_id,ordinal,chunk_json)
                       VALUES(?,?,?,?,?,?)""",
                    (
                        str(chunk["chunk_id"]),
                        self.kb_id,
                        document_id,
                        revision_id,
                        index,
                        json.dumps(normalized, ensure_ascii=False),
                    ),
                )
            conn.execute(
                "UPDATE kb_document_revisions SET chunk_count=? WHERE id=?",
                (len(chunks), revision_id),
            )
            conn.execute("COMMIT")

    def get_revision_chunk_ids(self, revision_id: str) -> list[str]:
        with closing(self.database.connect()) as conn:
            rows = conn.execute(
                "SELECT chunk_id FROM kb_chunks WHERE revision_id=? ORDER BY ordinal",
                (revision_id,),
            ).fetchall()
        return [row["chunk_id"] for row in rows]

    def activate_revision(
        self, *, document_id: str, revision_id: str, chunk_count: int
    ) -> None:
        now = _now()
        with closing(self.database.connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            doc = conn.execute(
                "SELECT active_revision_id FROM kb_documents WHERE id=?",
                (document_id,),
            ).fetchone()
            old_revision = doc["active_revision_id"] if doc else None
            if old_revision and old_revision != revision_id:
                conn.execute(
                    "UPDATE kb_document_revisions SET status='superseded' WHERE id=?",
                    (old_revision,),
                )
            conn.execute(
                """UPDATE kb_document_revisions
                   SET status='active',chunk_count=?,activated_at=?,error=NULL
                   WHERE id=?""",
                (chunk_count, now, revision_id),
            )
            conn.execute(
                """UPDATE kb_documents
                   SET active_revision_id=?,status='active',updated_at=?
                   WHERE id=?""",
                (revision_id, now, document_id),
            )
            conn.execute(
                "UPDATE knowledge_bases SET generation=generation+1,updated_at=? WHERE id=?",
                (now, self.kb_id),
            )
            conn.execute("COMMIT")

    def fail_revision(self, revision_id: str, error: str) -> None:
        with closing(self.database.connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT document_id FROM kb_document_revisions WHERE id=?",
                (revision_id,),
            ).fetchone()
            conn.execute(
                "UPDATE kb_document_revisions SET status='failed',error=? WHERE id=?",
                (error[:4000], revision_id),
            )
            if row:
                active = conn.execute(
                    "SELECT active_revision_id FROM kb_documents WHERE id=?",
                    (row["document_id"],),
                ).fetchone()
                if active and active["active_revision_id"] is None:
                    conn.execute(
                        "UPDATE kb_documents SET status='failed',updated_at=? WHERE id=?",
                        (_now(), row["document_id"]),
                    )
            conn.execute("COMMIT")

    def delete_document(self, document_id: str) -> list[str]:
        with closing(self.database.connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            doc = conn.execute(
                "SELECT active_revision_id FROM kb_documents WHERE id=? AND kb_id=?",
                (document_id, self.kb_id),
            ).fetchone()
            if doc is None:
                conn.execute("COMMIT")
                raise ValueError(f"文档不存在：{document_id}")
            revision_id = doc["active_revision_id"]
            ids = []
            if revision_id:
                ids = [
                    row["chunk_id"]
                    for row in conn.execute(
                        "SELECT chunk_id FROM kb_chunks WHERE revision_id=?",
                        (revision_id,),
                    )
                ]
                conn.execute(
                    "UPDATE kb_document_revisions SET status='deleted' WHERE id=?",
                    (revision_id,),
                )
            conn.execute(
                "UPDATE kb_documents SET active_revision_id=NULL,status='deleted',updated_at=? WHERE id=?",
                (_now(), document_id),
            )
            conn.execute(
                "UPDATE knowledge_bases SET generation=generation+1,updated_at=? WHERE id=?",
                (_now(), self.kb_id),
            )
            conn.execute("COMMIT")
        return ids

    def create_job(
        self,
        document_id: str,
        revision_id: str,
        operation: str,
        stage: str,
        *,
        title: str | None = None,
        filename: str | None = None,
    ) -> str:
        job_id = str(uuid.uuid4())
        now = _now()
        with closing(self.database.connect()) as conn:
            conn.execute(
                """INSERT INTO kb_ingestion_jobs
                   (id,kb_id,document_id,revision_id,operation,status,stage,
                    title,filename,created_at,updated_at)
                   VALUES(?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    job_id,
                    self.kb_id,
                    document_id,
                    revision_id,
                    operation,
                    "running",
                    stage,
                    title,
                    filename,
                    now,
                    now,
                ),
            )
        return job_id

    def create_queued_job(
        self,
        *,
        document_id: str | None,
        operation: str,
        title: str,
        filename: str,
    ) -> str:
        """登记网页上传任务；document_id 为空时由入库器稍后确定。"""
        job_id = str(uuid.uuid4())
        now = _now()
        with closing(self.database.connect()) as conn:
            conn.execute(
                """INSERT INTO kb_ingestion_jobs
                   (id,kb_id,document_id,revision_id,operation,status,stage,
                    title,filename,created_at,updated_at)
                   VALUES(?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    job_id,
                    self.kb_id,
                    document_id or "",
                    "",
                    operation,
                    "queued",
                    "queued",
                    title,
                    filename,
                    now,
                    now,
                ),
            )
        return job_id

    def start_job(
        self,
        job_id: str,
        *,
        document_id: str,
        revision_id: str,
        operation: str,
        stage: str = "created",
    ) -> None:
        now = _now()
        with closing(self.database.connect()) as conn:
            cursor = conn.execute(
                """UPDATE kb_ingestion_jobs
                   SET document_id=?,revision_id=?,operation=?,status='running',
                       stage=?,error=NULL,updated_at=?
                   WHERE id=? AND kb_id=?""",
                (
                    document_id,
                    revision_id,
                    operation,
                    stage,
                    now,
                    job_id,
                    self.kb_id,
                ),
            )
            if cursor.rowcount != 1:
                raise ValueError(f"入库任务不存在：{job_id}")

    def finish_skipped_job(
        self,
        job_id: str,
        *,
        document_id: str,
        revision_id: str | None,
    ) -> None:
        with closing(self.database.connect()) as conn:
            conn.execute(
                """UPDATE kb_ingestion_jobs
                   SET document_id=?,revision_id=?,status='skipped',
                       stage='skipped',error=NULL,updated_at=?
                   WHERE id=? AND kb_id=?""",
                (
                    document_id,
                    revision_id or "",
                    _now(),
                    job_id,
                    self.kb_id,
                ),
            )

    def list_jobs(self, limit: int = 30) -> list[dict[str, Any]]:
        safe_limit = max(1, min(int(limit), 100))
        with closing(self.database.connect()) as conn:
            rows = conn.execute(
                """SELECT * FROM kb_ingestion_jobs
                   WHERE kb_id=?
                   ORDER BY created_at DESC, rowid DESC
                   LIMIT ?""",
                (self.kb_id, safe_limit),
            ).fetchall()
        return [dict(row) for row in rows]

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with closing(self.database.connect()) as conn:
            row = conn.execute(
                "SELECT * FROM kb_ingestion_jobs WHERE id=? AND kb_id=?",
                (job_id, self.kb_id),
            ).fetchone()
        return dict(row) if row else None

    def count_pending_jobs(self) -> int:
        with closing(self.database.connect()) as conn:
            row = conn.execute(
                """SELECT COUNT(*) FROM kb_ingestion_jobs
                   WHERE kb_id=? AND status IN ('queued','running')""",
                (self.kb_id,),
            ).fetchone()
        return int(row[0])

    def fail_interrupted_queued_jobs(self) -> int:
        """进程重启后，尚未开始的网页任务已不在内存队列中。"""
        with closing(self.database.connect()) as conn:
            cursor = conn.execute(
                """UPDATE kb_ingestion_jobs
                   SET status='failed',stage='failed',
                       error='服务重启，排队中的上传任务未完成，请重新上传',
                       updated_at=?
                   WHERE kb_id=? AND status='queued'""",
                (_now(), self.kb_id),
            )
        return int(cursor.rowcount)

    def update_job(self, job_id: str, *, status: str, stage: str, error: str | None = None) -> None:
        with closing(self.database.connect()) as conn:
            conn.execute(
                "UPDATE kb_ingestion_jobs SET status=?,stage=?,error=?,updated_at=? WHERE id=?",
                (status, stage, error[:4000] if error else None, _now(), job_id),
            )

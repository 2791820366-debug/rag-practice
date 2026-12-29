from __future__ import annotations

import json
import tempfile
import time
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient

import query_rag
from rag_core.knowledge import ingestor as ingestor_module
from rag_core.knowledge.ingestor import DocumentIngestor
from tests.test_rag_core import core_config
from webapp.kb_upload import KnowledgeUploadManager
from webapp.main import app, get_optional_upload_manager, get_service


class FakeCollection:
    def __init__(self):
        self.vectors: dict[str, list[float]] = {}
        self.deleted: list[str] = []

    def upsert(self, ids, embeddings, metadatas):
        del metadatas
        for chunk_id, vector in zip(ids, embeddings):
            self.vectors[chunk_id] = vector

    def delete(self, ids):
        for chunk_id in ids:
            self.deleted.append(chunk_id)
            self.vectors.pop(chunk_id, None)


class KnowledgeUploadTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        self.root = root
        core = replace(
            core_config(root / "app.db"),
            kb_id="test_kb",
            kb_data_dir=root / "kb_data",
        )
        self.rag_config = query_rag.Config(
            rag_output_dir=root / "rag_output",
            chunks_path=root / "no-legacy-chunks.jsonl",
            chroma_dir=root / "chroma",
            collection_name="test_collection_v1",
            query_api_key="",
            query_base_url="http://unused.invalid",
            embedding_model="test-embedding",
            embedding_dimension=4,
            embedding_max_retries=1,
            embedding_timeout=10,
            top_k=5,
            max_context_chunks=5,
            max_context_chars=1000,
            min_truncated_chars=50,
            max_distance=None,
            llm_api_key="",
            llm_base_url="http://unused.invalid",
            llm_model="test-llm",
            llm_max_tokens=128,
            llm_temperature=0.0,
            llm_thinking="disabled",
            llm_reasoning_effort="none",
            llm_max_retries=1,
            llm_timeout=10,
        )
        self.vector_config = ingestor_module.vector_builder.Config(
            rag_output_dir=root / "rag_output",
            chunks_path=root / "no-legacy-chunks.jsonl",
            manifest_path=root / "manifest.jsonl",
            report_path=root / "report.json",
            chroma_dir=root / "chroma",
            collection_name="test_collection_v1",
            api_key="",
            base_url="http://unused.invalid",
            model="test-embedding",
            dimension=4,
            batch_size=10,
            max_retries=1,
            timeout_seconds=10,
        )
        self.collection = FakeCollection()
        self.original_open = ingestor_module.vector_builder.open_collection
        self.original_embed = ingestor_module.vector_builder.request_embeddings
        ingestor_module.vector_builder.open_collection = (
            lambda cfg, rebuild=False: self.collection
        )
        ingestor_module.vector_builder.request_embeddings = lambda cfg, texts: (
            [[0.1] * int(cfg.dimension) for _ in texts],
            len(texts),
        )

        def ingestor_factory():
            ingestor = DocumentIngestor(
                core_config=core,
                rag_config=self.rag_config,
                vector_config=self.vector_config,
            )

            def fake_run(script, overrides, *, log_path):
                if script == "build_chunks.py":
                    out = Path(overrides["RAG_PROCESSED_OUTPUT_DIR"])
                    out.mkdir(parents=True, exist_ok=True)
                    chunk = {
                        "chunk_id": f"{overrides['DOCUMENT_ID']}_v1_00000",
                        "document_id": overrides["DOCUMENT_ID"],
                        "document_title": overrides["DOCUMENT_TITLE"],
                        "content_type": "text",
                        "page_start": 1,
                        "page_end": 1,
                        "pages": [1],
                        "text": overrides["DOCUMENT_TITLE"] + " 正文",
                        "embedding_text": overrides["DOCUMENT_TITLE"] + " 正文",
                        "chunk_hash": "hash",
                    }
                    (out / "chunks.jsonl").write_text(
                        json.dumps(chunk, ensure_ascii=False) + "\n",
                        encoding="utf-8",
                    )
                log_path.parent.mkdir(parents=True, exist_ok=True)
                log_path.write_text("ok", encoding="utf-8")

            ingestor._run_script = fake_run
            return ingestor

        self.manager = KnowledgeUploadManager(
            core_config=core,
            ingestor_factory=ingestor_factory,
            max_upload_bytes=1024 * 1024,
            max_pending_jobs=3,
        )
        app.dependency_overrides[get_service] = lambda: SimpleNamespace()
        app.dependency_overrides[get_optional_upload_manager] = lambda: self.manager
        self.client = TestClient(app)

    def tearDown(self):
        app.dependency_overrides.clear()
        self.manager.close()
        ingestor_module.vector_builder.open_collection = self.original_open
        ingestor_module.vector_builder.request_embeddings = self.original_embed
        self.temp.cleanup()

    def upload(self, content: bytes, *, name: str = "demo.pdf", title: str = "", document_id: str = ""):
        data = {"title": title}
        if document_id:
            data["document_id"] = document_id
        return self.client.post(
            "/api/v1/kb/documents",
            files={"file": (name, content, "application/pdf")},
            data=data,
        )

    def wait_job(self, job_id: str, timeout: float = 5.0) -> dict:
        deadline = time.monotonic() + timeout
        last = None
        while time.monotonic() < deadline:
            response = self.client.get(f"/api/v1/kb/jobs/{job_id}")
            self.assertEqual(response.status_code, 200)
            last = response.json()["job"]
            if last["status"] not in {"queued", "running"}:
                return last
            time.sleep(0.02)
        self.fail(f"入库任务未在 {timeout}s 内结束：{last}")

    def test_upload_add_duplicate_update_and_delete(self):
        empty = self.client.get("/api/v1/kb")
        self.assertEqual(empty.status_code, 200)
        self.assertEqual(empty.json()["documents"], [])

        first = self.upload(b"%PDF-1.4 first version", title="测试文档")
        self.assertEqual(first.status_code, 202)
        job_id = first.json()["job"]["id"]
        done = self.wait_job(job_id)
        self.assertEqual(done["status"], "succeeded")
        self.assertEqual(done["stage"], "active")
        document_id = done["document_id"]
        self.assertTrue(document_id.startswith("doc_"))

        state = self.client.get("/api/v1/kb").json()
        self.assertEqual(len(state["documents"]), 1)
        self.assertEqual(state["documents"][0]["title"], "测试文档")
        self.assertEqual(state["documents"][0]["chunk_count"], 1)
        self.assertEqual(state["active_chunks"], 1)
        self.assertTrue(state["jobs"][0]["title"] == "测试文档")

        duplicate = self.upload(b"%PDF-1.4 first version", title="重复文件")
        self.assertEqual(duplicate.status_code, 202)
        skipped = self.wait_job(duplicate.json()["job"]["id"])
        self.assertEqual(skipped["status"], "skipped")
        self.assertEqual(skipped["document_id"], document_id)
        self.assertEqual(len(self.client.get("/api/v1/kb").json()["documents"]), 1)

        updated = self.upload(
            b"%PDF-1.4 second version",
            title="测试文档新版",
            document_id=document_id,
        )
        self.assertEqual(updated.status_code, 202)
        updated_job = self.wait_job(updated.json()["job"]["id"])
        self.assertEqual(updated_job["status"], "succeeded")
        self.assertEqual(updated_job["operation"], "update")
        state = self.client.get("/api/v1/kb").json()
        self.assertEqual(len(state["documents"]), 1)
        self.assertEqual(state["documents"][0]["title"], "测试文档新版")
        self.assertEqual(state["documents"][0]["revision_no"], 2)
        self.assertEqual(len(self.collection.vectors), 1)
        self.assertTrue(self.collection.deleted)

        blocked = self.client.delete(
            f"/api/v1/kb/documents/{document_id}",
            headers={"Origin": "https://evil.example"},
        )
        self.assertEqual(blocked.status_code, 403)
        removed = self.client.delete(f"/api/v1/kb/documents/{document_id}")
        self.assertEqual(removed.status_code, 200)
        self.assertEqual(removed.json()["vectors_deleted"], 1)
        state = self.client.get("/api/v1/kb").json()
        self.assertEqual(state["documents"], [])
        self.assertEqual(state["active_chunks"], 0)

    def test_upload_validation_and_missing_update_target(self):
        self.assertEqual(self.upload(b"not pdf", name="note.txt").status_code, 415)
        self.assertEqual(self.upload(b"plain text pretending to be pdf").status_code, 400)
        too_large = b"%PDF-" + b"x" * (1024 * 1024)
        self.assertEqual(self.upload(too_large).status_code, 413)
        missing = self.upload(b"%PDF-1.4", document_id="missing_doc")
        self.assertEqual(missing.status_code, 404)
        cross_site = self.client.post(
            "/api/v1/kb/documents",
            headers={"Origin": "https://evil.example"},
            files={"file": ("demo.pdf", b"%PDF-1.4", "application/pdf")},
            data={"title": "跨站"},
        )
        self.assertEqual(cross_site.status_code, 403)
        self.assertEqual(self.client.get("/api/v1/kb").json()["documents"], [])
        self.assertEqual(self.client.get("/api/v1/kb/jobs/not-found").status_code, 404)


if __name__ == "__main__":
    unittest.main()

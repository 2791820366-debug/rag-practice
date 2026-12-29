from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import query_rag
from rag_core.config import CoreConfig
from rag_core.knowledge import ingestor as ingestor_module
from rag_core.knowledge.ingestor import DocumentIngestor
from tests.test_rag_core import core_config


class FakeCollection:
    def __init__(self):
        self.vectors: dict[str, list[float]] = {}
        self.deleted: list[str] = []

    def upsert(self, ids, embeddings, metadatas):
        for chunk_id, vector in zip(ids, embeddings):
            self.vectors[chunk_id] = vector

    def delete(self, ids):
        for chunk_id in ids:
            self.deleted.append(chunk_id)
            self.vectors.pop(chunk_id, None)


class DocumentIngestorTests(unittest.TestCase):
    def test_add_update_skip_and_delete_with_mocked_ai_dependencies(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            core = replace(
                core_config(root / "kb.db"),
                kb_id="test_kb",
                kb_data_dir=root / "kb_data",
            )
            config = query_rag.Config(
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
            vector_config = ingestor_module.vector_builder.Config(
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
            collection = FakeCollection()
            original_open = ingestor_module.vector_builder.open_collection
            original_embed = ingestor_module.vector_builder.request_embeddings
            ingestor_module.vector_builder.open_collection = lambda cfg, rebuild=False: collection
            ingestor_module.vector_builder.request_embeddings = lambda cfg, texts: (
                [[0.1] * int(cfg.dimension) for _ in texts],
                len(texts),
            )
            try:
                ingestor = DocumentIngestor(
                    core_config=core,
                    rag_config=config,
                    vector_config=vector_config,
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
                file_a = root / "a.pdf"
                file_a.write_bytes(b"%PDF fake a")
                first = ingestor.ingest(file_a, document_id="doc-a", title="文档A")
                self.assertEqual(first["status"], "succeeded")
                self.assertEqual(first["revision_no"], 1)
                self.assertEqual(
                    Path(first["processed_dir"]),
                    core.kb_data_dir / "processed" / "doc-a" / "v1",
                )
                self.assertTrue(
                    (
                        core.kb_data_dir / "raw" / "doc-a" / "v1" / "a.pdf"
                    ).is_file()
                )
                self.assertEqual(len(collection.vectors), 1)

                skipped = ingestor.ingest(file_a, document_id="doc-a", title="文档A")
                self.assertEqual(skipped["status"], "skipped")

                file_a.write_bytes(b"%PDF fake a updated")
                updated = ingestor.ingest(file_a, document_id="doc-a", title="文档A新版")
                self.assertEqual(updated["operation"], "update")
                self.assertEqual(updated["revision_no"], 2)
                self.assertEqual(
                    Path(updated["processed_dir"]),
                    core.kb_data_dir / "processed" / "doc-a" / "v2",
                )
                active = ingestor.store.get_active_chunks()
                self.assertEqual(len(active), 1)
                self.assertIn(updated["revision_id"], next(iter(active)))
                self.assertIn(first["revision_id"], next(iter(collection.deleted)))
                self.assertEqual(len(collection.vectors), 1)

                removed = ingestor.delete("doc-a")
                self.assertEqual(removed["status"], "deleted")
                self.assertEqual(collection.vectors, {})
                self.assertEqual(ingestor.store.get_active_chunks(), {})
            finally:
                ingestor_module.vector_builder.open_collection = original_open
                ingestor_module.vector_builder.request_embeddings = original_embed


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import tempfile
import unittest
import json
from pathlib import Path

from rag_core.knowledge import KnowledgeBaseStore
from rag_core.storage import Database


def revision(store, doc_id, sha, chunks):
    revision_id, number = store.create_revision(
        document_id=doc_id,
        title=doc_id,
        filename=f"{doc_id}.pdf",
        sha256=sha,
        source_path=Path("source.pdf"),
        mineru_output_dir=Path("mineru"),
        processed_dir=Path("processed"),
    )
    store.stage_chunks(
        revision_id,
        doc_id,
        [
            {
                "chunk_id": chunk_id,
                "document_id": doc_id,
                "document_title": doc_id,
                "text": text,
                "embedding_text": text,
            }
            for chunk_id, text in chunks
        ],
    )
    return revision_id, number


class KnowledgeStoreTests(unittest.TestCase):
    def test_multi_document_add_update_delete_and_generation(self):
        with tempfile.TemporaryDirectory() as td:
            store = KnowledgeBaseStore(Database(Path(td) / "kb.db"), "kb")
            store.register_kb(
                name="test",
                chroma_collection="test_collection",
                embedding_model="embed",
                embedding_dimension=4,
            )
            a1, n1 = revision(store, "doc-a", "sha-a1", [("a1", "A old")])
            self.assertEqual(n1, 1)
            store.activate_revision(document_id="doc-a", revision_id=a1, chunk_count=1)
            b1, _ = revision(store, "doc-b", "sha-b1", [("b1", "B value")])
            store.activate_revision(document_id="doc-b", revision_id=b1, chunk_count=1)
            self.assertEqual(
                set(store.get_active_chunks()), {"a1", "b1"}
            )

            a2, n2 = revision(
                store, "doc-a", "sha-a2", [("a2-1", "A new 1"), ("a2-2", "A new 2")]
            )
            self.assertEqual(n2, 2)
            # Staging a new revision must not remove the old active document.
            self.assertEqual(set(store.get_active_chunks()), {"a1", "b1"})
            store.activate_revision(document_id="doc-a", revision_id=a2, chunk_count=2)
            self.assertEqual(
                set(store.get_active_chunks()), {"a2-1", "a2-2", "b1"}
            )
            self.assertIsNone(store.find_active_by_sha("sha-a1"))
            self.assertEqual(store.find_active_by_sha("sha-a2")["id"], "doc-a")

            generation = store.get_generation()
            deleted_ids = store.delete_document("doc-b")
            self.assertEqual(deleted_ids, ["b1"])
            self.assertEqual(store.get_generation(), generation + 1)
            self.assertEqual(set(store.get_active_chunks()), {"a2-1", "a2-2"})
            self.assertEqual(store.get_document("doc-b")["status"], "deleted")

    def test_legacy_document_title_uses_source_filename(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            chunks = root / "chunks.jsonl"
            chunks.write_text(
                json.dumps(
                    {
                        "chunk_id": "c1",
                        "document_id": "whitepaper",
                        "document_title": "封面宣传语",
                        "text": "正文",
                        "embedding_text": "封面宣传语\n\n正文",
                    },
                    ensure_ascii=False,
                )
                + "\n",
                encoding="utf-8",
            )
            source = root / "Quick BI产品白皮书.pdf"
            source.write_bytes(b"pdf")
            store = KnowledgeBaseStore(Database(root / "kb.db"), "kb")
            store.register_kb(
                name="test",
                chroma_collection="test_collection",
                embedding_model="embed",
                embedding_dimension=4,
            )
            self.assertTrue(
                store.import_legacy_if_empty(chunks_path=chunks, source_path=source)
            )
            self.assertEqual(store.get_document("whitepaper")["title"], "Quick BI产品白皮书")
            active = store.get_active_chunks()
            self.assertEqual(active["c1"]["document_title"], "Quick BI产品白皮书")
            # 只修展示名，不改用于既有向量的 embedding_text。
            self.assertTrue(active["c1"]["embedding_text"].startswith("封面宣传语"))


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from rag_core.schemas import RouterDecision
from tests.test_rag_core import (
    FakeBackend,
    FakeRouter,
    core_config,
    rag_config,
    retrieval_decision,
)
from rag_core.service import RagService
from webapp.main import app, get_service


class WebAppTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.service = RagService(
            core_config(Path(self.temp.name) / "app.db"),
            rag_config(),
            backend=FakeBackend(),
            router=FakeRouter(
                [
                    retrieval_decision("retrieve", "测试问题", "测试正常检索"),
                    RouterDecision(action="direct_answer", reason="测试问候"),
                ]
            ),
        )
        app.dependency_overrides[get_service] = lambda: self.service
        self.client = TestClient(app)

    def tearDown(self):
        app.dependency_overrides.clear()
        self.temp.cleanup()

    def test_home_assets_and_health(self):
        home = self.client.get("/")
        self.assertEqual(home.status_code, 200)
        self.assertIn("文档问答助手", home.text)
        self.assertEqual(self.client.get("/static/app.js").status_code, 200)
        self.assertEqual(self.client.get("/static/styles.css").status_code, 200)
        health = self.client.get("/api/v1/health")
        self.assertEqual(health.status_code, 200)
        self.assertEqual(health.json()["status"], "ok")
        self.assertEqual(health.json()["collection_count"], 1)

    def test_chat_history_and_feedback(self):
        response = self.client.post(
            "/api/v1/chat",
            json={
                "question": "测试问题",
                "top_k": 10,
                "force_retrieve": False,
                "negative_feedback": False,
            },
        )
        self.assertEqual(response.status_code, 200)
        result = response.json()
        self.assertIn("[来源1]", result["answer"])
        self.assertEqual(result["route"]["action"], "retrieve")
        conversation_id = result["conversation_id"]
        assistant_id = result["assistant_message_id"]

        conversations = self.client.get("/api/v1/conversations").json()["items"]
        self.assertEqual(conversations[0]["id"], conversation_id)
        history = self.client.get(
            f"/api/v1/conversations/{conversation_id}/messages"
        ).json()["messages"]
        self.assertEqual([item["role"] for item in history], ["user", "assistant"])
        self.assertEqual(history[1]["sources"][0]["pages"], [3])
        self.assertTrue(history[1]["sources"][0]["cited"])

        feedback = self.client.post(
            "/api/v1/feedback",
            json={"message_id": assistant_id, "rating": "bad", "reason": "测试点踩"},
        )
        self.assertEqual(feedback.status_code, 200)
        self.assertTrue(feedback.json()["cache_invalidated"])
        self.assertTrue(feedback.json()["retry_next"])
        self.assertEqual(
            len(self.service.history.list_feedback(assistant_id)), 1
        )

    def test_missing_conversation_returns_404(self):
        response = self.client.get("/api/v1/conversations/not-found/messages")
        self.assertEqual(response.status_code, 404)

    def test_delete_one_conversation_and_clear_all(self):
        first = self.service.history.create_conversation("test_kb", "会话一")
        second = self.service.history.create_conversation("test_kb", "会话二")
        self.service.history.add_message(first, "user", "问题", "received")
        self.service.history.add_message(second, "user", "问题二", "received")

        deleted = self.client.delete(f"/api/v1/conversations/{first}")
        self.assertEqual(deleted.status_code, 200)
        self.assertEqual(deleted.json()["deleted"], 1)
        items = self.client.get("/api/v1/conversations").json()["items"]
        self.assertEqual([item["id"] for item in items], [second])
        self.assertEqual(
            self.client.get(f"/api/v1/conversations/{first}/messages").status_code,
            404,
        )

        cleared = self.client.delete("/api/v1/conversations")
        self.assertEqual(cleared.status_code, 200)
        self.assertEqual(cleared.json()["deleted"], 1)
        self.assertEqual(
            self.client.get("/api/v1/conversations").json()["items"], []
        )

    def test_rename_conversation(self):
        conversation = self.service.history.create_conversation("test_kb", "旧标题")
        response = self.client.patch(
            f"/api/v1/conversations/{conversation}",
            json={"title": "  新  标题  "},
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["title"], "新 标题")
        self.assertEqual(
            self.service.history.get_conversation(conversation)["title"],
            "新 标题",
        )
        missing = self.client.patch(
            "/api/v1/conversations/not-found", json={"title": "x"}
        )
        self.assertEqual(missing.status_code, 404)


if __name__ == "__main__":
    unittest.main()

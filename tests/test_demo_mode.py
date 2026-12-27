from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from rag_core.schemas import RouterDecision
from rag_core.service import RagService
from tests.test_rag_core import (
    FakeBackend,
    FakeRouter,
    core_config,
    rag_config,
)
from webapp import main as main_module
from webapp.demo import get_demo_rate_limiter, get_demo_settings
from webapp.main import app, get_optional_upload_manager, get_service


DEMO_ENV = {
    "DEMO_READ_ONLY": "true",
    "DEMO_COOKIE_SECRET": "unit-test-cookie-secret",
    "DEMO_COOKIE_SECURE": "false",
    "DEMO_TRUST_PROXY_HEADERS": "false",
    "DEMO_RATE_PER_MINUTE": "20",
    "DEMO_VISITOR_DAILY_LIMIT": "20",
    "DEMO_IP_PER_MINUTE": "50",
    "DEMO_IP_DAILY_LIMIT": "100",
    "DEMO_GLOBAL_DAILY_LIMIT": "100",
    "DEMO_MAX_QUESTION_CHARS": "500",
    "DEMO_MAX_TOP_K": "20",
    "DEMO_HISTORY_TTL_HOURS": "24",
}


def direct_decisions(count: int = 20) -> list[RouterDecision]:
    return [
        RouterDecision(action="direct_answer", reason="公开 Demo 测试问候")
        for _ in range(count)
    ]


class DemoModeTests(unittest.TestCase):
    def setUp(self):
        self.previous_env = {key: os.environ.get(key) for key in DEMO_ENV}
        os.environ.update(DEMO_ENV)
        get_demo_settings.cache_clear()
        get_demo_rate_limiter.cache_clear()
        main_module.LAST_DEMO_CLEANUP = 0.0
        self.temp = tempfile.TemporaryDirectory()
        self.service = RagService(
            core_config(Path(self.temp.name) / "app.db"),
            rag_config(),
            backend=FakeBackend(),
            router=FakeRouter(direct_decisions()),
        )
        app.dependency_overrides[get_service] = lambda: self.service
        app.dependency_overrides[get_optional_upload_manager] = lambda: None
        self.client_a = TestClient(app)
        self.client_b = TestClient(app)

    def tearDown(self):
        self.client_a.close()
        self.client_b.close()
        app.dependency_overrides.clear()
        for key, value in self.previous_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        get_demo_settings.cache_clear()
        get_demo_rate_limiter.cache_clear()
        self.temp.cleanup()

    def test_demo_is_read_only_and_issues_visitor_cookie(self):
        health = self.client_a.get("/api/v1/health")
        self.assertEqual(health.status_code, 200)
        self.assertTrue(health.json()["demo_mode"])
        self.assertTrue(health.json()["read_only"])
        self.assertIn("rag_demo_visitor", self.client_a.cookies)
        home = self.client_a.get("/")
        self.assertIn('id="kb-readonly-banner"', home.text)
        self.assertIn('id="kb-entry-label"', home.text)
        script = self.client_a.get("/static/app.js").text
        self.assertIn("公开 Demo 为只读模式，不能更新文档", script)
        self.assertIn("公开 Demo 为只读模式，不能删除文档", script)

        state = self.client_a.get("/api/v1/kb")
        self.assertEqual(state.status_code, 200)
        self.assertEqual(state.json()["mode"], "read_only")
        self.assertEqual(state.json()["jobs"], [])
        self.assertTrue(state.json()["limits"]["read_only"])

        uploaded = self.client_a.post(
            "/api/v1/kb/documents",
            files={"file": ("demo.pdf", b"%PDF-1.4 demo", "application/pdf")},
            data={"title": "不允许上传"},
        )
        self.assertEqual(uploaded.status_code, 403)
        self.assertEqual(
            self.client_a.delete("/api/v1/kb/documents/quickbi_whitepaper").status_code,
            403,
        )
        self.assertEqual(
            self.client_a.get("/api/v1/kb/jobs/not-found").status_code,
            403,
        )

    def test_visitor_conversations_are_isolated(self):
        self.assertEqual(self.client_a.get("/api/v1/conversations").json()["items"], [])
        self.assertEqual(self.client_b.get("/api/v1/conversations").json()["items"], [])
        self.assertNotEqual(
            self.client_a.cookies.get("rag_demo_visitor"),
            self.client_b.cookies.get("rag_demo_visitor"),
        )

        first = self.client_a.post(
            "/api/v1/chat",
            json={
                "question": "访客 A 的问候",
                "top_k": 50,
                "force_retrieve": True,
                "negative_feedback": True,
            },
        )
        self.assertEqual(first.status_code, 200)
        result = first.json()
        # Demo 保留强制重查/负反馈，并把 Top-K 收敛到上限 20。
        self.assertEqual(result["route"]["action"], "retry_retrieve")
        self.assertTrue(result["route"]["expanded"])
        self.assertEqual(self.service.backend.retrieve_calls[-1][1], 20)
        conversation_id = result["conversation_id"]
        assistant_id = result["assistant_message_id"]

        a_items = self.client_a.get("/api/v1/conversations").json()["items"]
        self.assertEqual([item["id"] for item in a_items], [conversation_id])
        self.assertEqual(self.client_b.get("/api/v1/conversations").json()["items"], [])
        self.assertEqual(
            self.client_b.get(
                f"/api/v1/conversations/{conversation_id}/messages"
            ).status_code,
            404,
        )
        self.assertEqual(
            self.client_b.patch(
                f"/api/v1/conversations/{conversation_id}",
                json={"title": "越权改名"},
            ).status_code,
            404,
        )
        self.assertEqual(
            self.client_b.delete(
                f"/api/v1/conversations/{conversation_id}"
            ).status_code,
            404,
        )

        second = self.client_b.post(
            "/api/v1/chat",
            json={"question": "访客 B 的问候", "top_k": 10},
        )
        self.assertEqual(second.status_code, 200)
        b_conversation_id = second.json()["conversation_id"]
        self.assertNotEqual(conversation_id, b_conversation_id)
        self.assertEqual(
            [item["id"] for item in self.client_b.get("/api/v1/conversations").json()["items"]],
            [b_conversation_id],
        )

        foreign_feedback = self.client_b.post(
            "/api/v1/feedback",
            json={"message_id": assistant_id, "rating": "bad", "reason": "测试"},
        )
        self.assertEqual(foreign_feedback.status_code, 400)
        feedback = self.client_a.post(
            "/api/v1/feedback",
            json={"message_id": assistant_id, "rating": "bad", "reason": "测试"},
        )
        self.assertEqual(feedback.status_code, 200)
        self.assertTrue(feedback.json()["cache_invalidated"])
        self.assertTrue(feedback.json()["retry_next"])

        renamed = self.client_a.patch(
            f"/api/v1/conversations/{conversation_id}",
            json={"title": "A 的新标题"},
        )
        self.assertEqual(renamed.status_code, 200)
        cleared = self.client_a.delete("/api/v1/conversations")
        self.assertEqual(cleared.status_code, 200)
        self.assertEqual(cleared.json()["deleted"], 1)
        self.assertEqual(self.client_a.get("/api/v1/conversations").json()["items"], [])
        self.assertEqual(
            [item["id"] for item in self.client_b.get("/api/v1/conversations").json()["items"]],
            [b_conversation_id],
        )

    def test_visitor_minute_and_global_daily_limits(self):
        os.environ["DEMO_RATE_PER_MINUTE"] = "2"
        os.environ["DEMO_VISITOR_DAILY_LIMIT"] = "2"
        get_demo_settings.cache_clear()
        get_demo_rate_limiter.cache_clear()
        for index in range(2):
            response = self.client_a.post(
                "/api/v1/chat",
                json={"question": f"你好 {index}", "top_k": 10},
            )
            self.assertEqual(response.status_code, 200)
        limited = self.client_a.post(
            "/api/v1/chat",
            json={"question": "你好 3", "top_k": 10},
        )
        self.assertEqual(limited.status_code, 429)
        self.assertIn("频繁", limited.json()["detail"])
        self.assertGreaterEqual(int(limited.headers["Retry-After"]), 1)

        os.environ["DEMO_RATE_PER_MINUTE"] = "20"
        os.environ["DEMO_VISITOR_DAILY_LIMIT"] = "20"
        os.environ["DEMO_GLOBAL_DAILY_LIMIT"] = "1"
        get_demo_settings.cache_clear()
        get_demo_rate_limiter.cache_clear()
        self.client_a.cookies.clear()
        self.client_b.cookies.clear()
        first = self.client_a.post(
            "/api/v1/chat",
            json={"question": "全局额度一", "top_k": 10},
        )
        self.assertEqual(first.status_code, 200)
        blocked = self.client_b.post(
            "/api/v1/chat",
            json={"question": "全局额度二", "top_k": 10},
        )
        self.assertEqual(blocked.status_code, 429)
        self.assertIn("今日体验额度已用完", blocked.json()["detail"])

    def test_demo_question_length_limit(self):
        response = self.client_a.post(
            "/api/v1/chat",
            json={"question": "长" * 501, "top_k": 10},
        )
        self.assertEqual(response.status_code, 400)
        self.assertIn("不能超过 500", response.json()["detail"])


if __name__ == "__main__":
    unittest.main()

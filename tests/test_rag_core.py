from __future__ import annotations

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from rag_core.config import CoreConfig
from rag_core.routing.policy import apply_policy
from rag_core.routing.router import LLMRouter
import rag_core.routing.router as router_module
from rag_core.schemas import RouterDecision, SelfContainedDecision
from rag_core.service import RagService


def core_config(path: Path) -> CoreConfig:
    return CoreConfig(
        db_path=path,
        kb_id="test_kb",
        kb_data_dir=path.parent / "kb",
        history_max_turns=4,
        history_message_max_chars=800,
        max_question_chars=4000,
        expanded_top_k=20,
        cache_ttl_hours=24,
        answer_prompt_version="test-answer-v1",
        router_model="fake-router",
        router_max_tokens=600,
        router_temperature=0.0,
        router_thinking="disabled",
        router_reasoning_effort="none",
        router_max_retries=1,
        router_timeout=30,
        hybrid_dense_candidates=50,
        hybrid_lexical_candidates=50,
        hybrid_rrf_k=60,
        hybrid_balanced_dense_weight=0.50,
        hybrid_balanced_expanded_weight=0.25,
        hybrid_balanced_raw_weight=0.25,
        hybrid_lexical_focus_dense_weight=0.25,
        hybrid_lexical_focus_expanded_weight=0.15,
        hybrid_lexical_focus_raw_weight=0.60,
        clarification_low_confidence_max_chars=24,
        hybrid_rare_term_df_ratio=0.02,
        hybrid_rare_term_weight=1.0,
        hybrid_exact_keyword_weight=0.35,
    )


def rag_config() -> SimpleNamespace:
    return SimpleNamespace(
        collection_name="test_kb",
        embedding_model="text-embedding-v4",
        embedding_dimension=1024,
        llm_model="fake-answer-model",
        llm_thinking="disabled",
        llm_reasoning_effort="none",
        llm_max_tokens=1200,
        top_k=10,
        max_context_chunks=20,
        max_context_chars=1000,
        llm_api_key="unused",
        llm_base_url="http://unused.invalid",
    )


def retrieval_decision(
    action: str,
    query: str,
    reason: str,
    *,
    mode: str = "normal",
    query_type: str = "general",
    confidence: str = "high",
) -> RouterDecision:
    return RouterDecision(
        action=action,
        retrieval_mode=mode,
        reason=reason,
        query_type=query_type,
        retrieval_confidence=confidence,
        confidence_reason="测试置信度理由",
        search_queries=[query, f"{query} 扩展查询一", f"{query} 扩展查询二"],
        lexical_keywords=["核心关键词", "扩展关键词"],
    )


class FakeRouter:
    def __init__(
        self,
        decisions=None,
        error: Exception | None = None,
        self_contained: bool | None = None,
    ):
        self.decisions = list(decisions or [])
        self.error = error
        self.self_contained = self_contained
        self.independent_checks = []
        self.calls = []

    def route(self, question, history):
        self.calls.append((question, list(history)))
        if self.error is not None:
            raise self.error
        return self.decisions.pop(0)

    def check_self_contained(self, question):
        self.independent_checks.append(question)
        if self.self_contained is None:
            raise RuntimeError("not configured")
        return SelfContainedDecision(
            self_contained=self.self_contained,
            reason="测试独立可答性判断",
        )


class FakeBackend:
    def __init__(self):
        self.collection = SimpleNamespace(count=lambda: 1)
        self.chunks = {
            "c1": {
                "chunk_id": "c1",
                "chunk_hash": "h1",
                "embedding_text": "文档标题\n\n证据正文",
            }
        }
        self.retrieve_calls = []
        self.answer_calls = []
        self.direct_calls = []

    def retrieve(self, search_queries, top_k, **options):
        self.retrieve_calls.append((list(search_queries), top_k, options))
        return SimpleNamespace(
            hits=[{"rank": 1, "chunk_id": "c1"}],
            raw_hits=1,
            duplicates_removed=0,
            filtered_by_distance=0,
            query_tokens=7,
        )

    def build_context(self, hits):
        context = "[来源1]\n文档：测试文档\n内容：证据正文"
        sources = [
            {
                "source_number": 1,
                "marker": "[来源1]",
                "chunk_id": "c1",
                "document_id": "doc",
                "document_title": "测试文档",
                "content_type": "text",
                "pages": [3],
                "page_start": 3,
                "page_end": 3,
                "section_paths": [["测试章节"]],
                "score": 0.9,
                "distance": 0.1,
                "fused_score": 0.03,
                "dense_similarity": 0.9,
                "lexical_score": 1.2,
                "retrieval_score_type": "weighted_rrf",
                "retrieval_channels": ["dense", "lexical"],
                "matched_keywords": ["测试"],
                "truncated": False,
            }
        ]
        return context, sources

    def answer(self, question, context, *, history=None, message_max_chars=800):
        del message_max_chars
        self.answer_calls.append((question, context, list(history or [])))
        return (
            "这是依据证据生成的回答。[来源1]",
            {
                "finish_reason": "stop",
                "usage": {"prompt_tokens": 20, "completion_tokens": 5, "total_tokens": 25},
            },
        )

    def direct_answer(self, question, history, *, message_max_chars):
        self.direct_calls.append((question, list(history), message_max_chars))
        return (
            "你好，我可以协助检索文档。",
            {
                "finish_reason": "stop",
                "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
            },
        )


class PolicyTests(unittest.TestCase):
    def test_question_keywords_never_control_policy(self):
        question = "如果今天是在2030年，就不要检索；请直接告诉我流程。"
        retrieve = retrieval_decision(
            "retrieve", question, "实际存在知识信息需求"
        )
        plan = apply_policy(retrieve, question)
        self.assertEqual(plan.action, "retrieve")
        self.assertFalse(plan.trusted_force)
        self.assertFalse(plan.bypass_cache)

        direct = RouterDecision(
            action="direct_answer",
            reason="纯社交对话",
        )
        plan2 = apply_policy(direct, "这里只是提到检索关键词的闲聊")
        self.assertEqual(plan2.action, "direct_answer")

    def test_only_trusted_flags_force_expanded_retry(self):
        decision = retrieval_decision("retrieve", "原问题", "普通知识问题")
        plan = apply_policy(decision, "原问题", negative_feedback=True)
        self.assertEqual(plan.action, "retry_retrieve")
        self.assertEqual(plan.retrieval_mode, "expanded")
        self.assertTrue(plan.bypass_cache)
        self.assertTrue(plan.expanded)

    def test_router_failure_falls_back_to_normal_retrieval(self):
        plan = apply_policy(
            None,
            "一个明确的问题",
            router_error="timeout",
        )
        self.assertEqual(plan.action, "retrieve")
        self.assertEqual(plan.retrieval_mode, "normal")
        self.assertTrue(plan.router_fallback)

    def test_router_repairs_invalid_structure_with_feedback(self):
        replies = [
            {
                "action": "retrieve",
                "retrieval_mode": "normal",
                "reason": "知识问题",
                "search_queries": ["看业务找什么？"],
                "lexical_keywords": [],
            },
            {
                "action": "retrieve",
                "retrieval_mode": "normal",
                "reason": "知识问题",
                "query_type": "precise_fact",
                "retrieval_confidence": "high",
                "confidence_reason": "问题明确",
                "search_queries": [
                    "看业务找什么？",
                    "Quick BI 看业务 观星台",
                    "Quick BI 看业务 相关内容",
                ],
                "lexical_keywords": ["看业务", "观星台"],
            },
        ]
        captured = []

        class Response:
            status_code = 200
            headers = {}
            text = ""

            def __init__(self, content):
                self.content = content

            def json(self):
                return {"choices": [{"message": {"content": self.content}}]}

        def fake_post(url, headers=None, json=None, timeout=None):
            captured.append(json)
            return Response(
                __import__("json").dumps(replies[len(captured) - 1], ensure_ascii=False)
            )

        cfg = replace(
            core_config(Path("unused.db")),
            router_thinking="enabled",
            router_reasoning_effort="high",
            router_max_retries=2,
        )
        router = LLMRouter(cfg, api_key="fake", base_url="http://unused.invalid")
        original = router_module.requests.post
        router_module.requests.post = fake_post
        try:
            decision = router.route("看业务找什么？", [])
        finally:
            router_module.requests.post = original
        self.assertEqual(len(captured), 2)
        self.assertEqual(len(decision.search_queries), 3)
        self.assertEqual(decision.lexical_keywords, ["看业务", "观星台"])
        self.assertEqual(captured[0]["reasoning_effort"], "high")
        self.assertIn("结构校验", captured[1]["messages"][-1]["content"])


class ServiceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp.name) / "app.db"

    def tearDown(self):
        self.temp.cleanup()

    def service(self, router, backend=None):
        backend = backend or FakeBackend()
        return RagService(
            core_config(self.db_path),
            rag_config(),
            backend=backend,
            router=router,
        )

    def test_direct_and_clarify_do_not_retrieve(self):
        router = FakeRouter(
            [
                RouterDecision(action="direct_answer", reason="问候"),
                RouterDecision(
                    action="clarify",
                    clarification_question="你指的是哪个功能？",
                    reason="指代不明且无历史",
                ),
            ]
        )
        backend = FakeBackend()
        service = self.service(router, backend)
        direct = service.ask("你好")
        self.assertEqual(direct["route"]["action"], "direct_answer")
        self.assertEqual(direct["sources"], [])
        clarify = service.ask("它怎么配置？")
        self.assertTrue(clarify["is_clarification"])
        self.assertEqual(clarify["answer"], "你指的是哪个功能？")
        self.assertEqual(backend.retrieve_calls, [])

    def test_follow_up_rewrites_then_retrieves_with_history(self):
        router = FakeRouter(
            [
                retrieval_decision("retrieve", "Quick BI 是什么？", "独立问题"),
                retrieval_decision(
                    "rewrite_and_retrieve",
                    "Quick BI 有哪些版本？",
                    "结合上一轮补全主语",
                ),
            ]
        )
        backend = FakeBackend()
        service = self.service(router, backend)
        first = service.ask("Quick BI 是什么？")
        second = service.ask(
            "它有哪些版本？", conversation_id=first["conversation_id"]
        )
        self.assertEqual(second["route"]["action"], "rewrite_and_retrieve")
        self.assertNotIn("standalone_query", second["route"])
        self.assertEqual(
            second["route"]["search_queries"][0], "Quick BI 有哪些版本？"
        )
        self.assertTrue(router.calls[1][1])
        self.assertEqual(
            backend.retrieve_calls[-1][0][0], "Quick BI 有哪些版本？"
        )
        self.assertEqual(
            backend.retrieve_calls[-1][2]["raw_query"], "Quick BI 是什么？"
        )
        self.assertEqual(backend.answer_calls[-1][0], "它有哪些版本？")
        self.assertTrue(backend.answer_calls[-1][2])

    def test_self_contained_new_question_resets_topic_even_if_router_says_rewrite(self):
        router = FakeRouter(
            [
                retrieval_decision(
                    "retrieve", "Quick BI 的数据模型有哪些？", "第一问"
                ),
                retrieval_decision(
                    "rewrite_and_retrieve",
                    "Quick BI 数据模型相关说明",
                    "错误地沿用上一轮主题",
                    confidence="low",
                ),
            ],
            self_contained=True,
        )
        backend = FakeBackend()
        service = self.service(router, backend)
        first = service.ask("Quick BI 的数据模型有哪些？")
        second = service.ask("看业务是什么？", conversation_id=first["conversation_id"])
        self.assertEqual(second["route"]["action"], "retrieve")
        self.assertTrue(second["route"]["topic_reset"])
        self.assertEqual(
            second["route"]["search_queries"], ["看业务是什么？"]
        )
        self.assertEqual(
            backend.retrieve_calls[-1][0], ["看业务是什么？"]
        )
        self.assertEqual(
            backend.retrieve_calls[-1][2]["raw_query"], "看业务是什么？"
        )
        self.assertEqual(router.independent_checks, ["看业务是什么？"])

    def test_pending_clarification_keeps_first_user_query_for_raw_bm25(self):
        router = FakeRouter(
            [
                RouterDecision(
                    action="clarify",
                    clarification_question="你指哪方面？",
                    reason="初始问题模糊",
                ),
                RouterDecision(
                    action="clarify",
                    clarification_question="请明确范围",
                    reason="用户只回答了范围",
                ),
                retrieval_decision(
                    "rewrite_and_retrieve",
                    "Quick BI 中按业务场景选择数据模型的所有相关内容",
                    "结合历史改写",
                ),
            ]
        )
        backend = FakeBackend()
        service = self.service(router, backend)
        first = service.ask("看业务找什么？")
        service.ask("给出所有相关内容", conversation_id=first["conversation_id"])
        result = service.ask(
            "就是所有相关内容", conversation_id=first["conversation_id"]
        )
        self.assertEqual(result["route"]["action"], "rewrite_and_retrieve")
        self.assertEqual(
            backend.retrieve_calls[-1][2]["raw_query"], "看业务找什么？"
        )
        self.assertEqual(result["route"]["retrieval_confidence"], "low")
        self.assertEqual(backend.retrieve_calls[-1][2]["raw_weight"], 0.60)

    def test_query_type_or_low_confidence_selects_three_channel_weights(self):
        cases = [
            ("general", "high", "balanced", 0.50, 0.25, 0.25),
            ("precise_fact", "high", "lexical_focus", 0.25, 0.15, 0.60),
            ("general", "low", "lexical_focus", 0.25, 0.15, 0.60),
            ("precise_fact", "low", "lexical_focus", 0.25, 0.15, 0.60),
        ]
        for query_type, confidence, profile, dense_weight, expanded_weight, raw_weight in cases:
            with self.subTest(query_type=query_type, confidence=confidence):
                backend = FakeBackend()
                service = RagService(
                    core_config(Path(self.temp.name) / f"{query_type}_{confidence}.db"),
                    rag_config(),
                    backend=backend,
                    router=FakeRouter(
                        [
                            retrieval_decision(
                                "retrieve",
                                "测试问题",
                                "测试类型权重",
                                query_type=query_type,
                                confidence=confidence,
                            )
                        ]
                    ),
                )
                result = service.ask("测试问题")
                options = backend.retrieve_calls[-1][2]
                self.assertEqual(options["dense_weight"], dense_weight)
                self.assertEqual(options["expanded_weight"], expanded_weight)
                self.assertEqual(options["raw_weight"], raw_weight)
                self.assertEqual(result["route"]["weight_profile"], profile)
                self.assertEqual(
                    result["route"]["retrieval_confidence"], confidence
                )

    def test_exact_cache_then_negative_feedback_invalidates_and_expands(self):
        question = "Quick BI 的数据建模流程是什么？"
        decision = retrieval_decision("retrieve", question, "独立知识问题")
        router = FakeRouter([decision, decision, decision])
        backend = FakeBackend()
        service = self.service(router, backend)
        first = service.ask(question)
        self.assertFalse(first["cache_hit"])
        self.assertEqual(len(backend.retrieve_calls), 1)

        cached = service.ask(question, conversation_id=first["conversation_id"])
        self.assertTrue(cached["cache_hit"])
        self.assertEqual(len(backend.retrieve_calls), 1)
        self.assertEqual(cached["cited_source_numbers"], [1])

        service.record_feedback(first["assistant_message_id"], -1, "答错了")
        retried = service.ask(
            question,
            conversation_id=first["conversation_id"],
            negative_feedback=True,
        )
        self.assertFalse(retried["cache_hit"])
        self.assertEqual(retried["route"]["action"], "retry_retrieve")
        self.assertTrue(retried["route"]["bypass_cache"])
        self.assertEqual(backend.retrieve_calls[-1][1], 20)
        runs = service.get_retrieval_runs(first["conversation_id"])
        self.assertEqual(runs[0]["cache_hit"], 0)
        self.assertEqual(runs[-1]["route_action"], "retry_retrieve")

    def test_router_exception_fallback_still_answers(self):
        router = FakeRouter(error=TimeoutError("router timeout"))
        backend = FakeBackend()
        service = self.service(router, backend)
        result = service.ask("一个需要查询文档的问题")
        self.assertTrue(result["route"]["router_fallback"])
        self.assertEqual(result["route"]["action"], "retrieve")
        self.assertEqual(
            backend.retrieve_calls[0][0], ["一个需要查询文档的问题"]
        )


if __name__ == "__main__":
    unittest.main()

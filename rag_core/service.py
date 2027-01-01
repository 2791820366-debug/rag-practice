"""在线 RAG 总编排：路由、缓存、检索、回答、持久化。"""

from __future__ import annotations

import hashlib
import json
import time
import uuid
from dataclasses import replace
from datetime import datetime, timezone
from typing import Any

import query_rag as legacy

from .config import CoreConfig
from .providers import RagBackend
from .routing.router import ROUTER_SYSTEM_PROMPT
from .routing import LLMRouter, apply_policy, canonicalize_question
from .schemas import RouterDecision
from .storage import CacheRepository, Database, HistoryRepository


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class RagService:
    def __init__(
        self,
        core_config: CoreConfig | None = None,
        rag_config: legacy.Config | None = None,
        *,
        backend: RagBackend | None = None,
        router: LLMRouter | None = None,
        database: Database | None = None,
    ):
        self.core = core_config or CoreConfig.load()
        self.rag = rag_config or legacy.Config.load()
        self.backend = backend or RagBackend(self.rag, core_config=self.core)
        self.router = router or LLMRouter(
            self.core,
            api_key=self.rag.llm_api_key,
            base_url=self.rag.llm_base_url,
        )
        self.database = database or Database(self.core.db_path)
        self.database.initialize()
        self.history = HistoryRepository(self.database)
        self.cache = CacheRepository(self.database)
        self.kb_id = self.rag.collection_name
        self.answer_prompt_hash = _sha256(legacy.SYSTEM_PROMPT)
        self.corpus_fingerprint = self._compute_corpus_fingerprint()

    def _compute_corpus_fingerprint(self) -> str:
        digest = hashlib.sha256()
        meta = {
            "kb_id": self.kb_id,
            "embedding_model": self.rag.embedding_model,
            "embedding_dimension": self.rag.embedding_dimension,
            "llm_model": self.rag.llm_model,
            "llm_thinking": self.rag.llm_thinking,
            "llm_reasoning_effort": self.rag.llm_reasoning_effort,
            "llm_max_tokens": self.rag.llm_max_tokens,
            "answer_prompt_hash": self.answer_prompt_hash,
            "answer_prompt_version": self.core.answer_prompt_version,
            "retrieval_pipeline": "three-channel-weighted-rrf-v1",
            "router_prompt_hash": _sha256(ROUTER_SYSTEM_PROMPT),
            "hybrid": {
                "dense_candidates": self.core.hybrid_dense_candidates,
                "lexical_candidates": self.core.hybrid_lexical_candidates,
                "rrf_k": self.core.hybrid_rrf_k,
                "balanced_weights": [
                    self.core.hybrid_balanced_dense_weight,
                    self.core.hybrid_balanced_expanded_weight,
                    self.core.hybrid_balanced_raw_weight,
                ],
                "lexical_focus_weights": [
                    self.core.hybrid_lexical_focus_dense_weight,
                    self.core.hybrid_lexical_focus_expanded_weight,
                    self.core.hybrid_lexical_focus_raw_weight,
                ],
                "rare_term_df_ratio": self.core.hybrid_rare_term_df_ratio,
                "rare_term_weight": self.core.hybrid_rare_term_weight,
                "exact_keyword_weight": self.core.hybrid_exact_keyword_weight,
            },
            "context": {
                "max_chunks": self.rag.max_context_chunks,
                "max_chars": self.rag.max_context_chars,
            },
        }
        digest.update(
            json.dumps(meta, ensure_ascii=False, sort_keys=True).encode("utf-8")
        )
        for chunk_id in sorted(self.backend.chunks):
            chunk = self.backend.chunks[chunk_id]
            digest.update(chunk_id.encode("utf-8"))
            digest.update(_sha256(str(chunk.get("embedding_text") or "")).encode())
        return digest.hexdigest()

    def _weights_for(
        self, query_type: str | None, retrieval_confidence: str | None
    ) -> tuple[str, float, float, float]:
        if query_type == "precise_fact" or retrieval_confidence == "low":
            return (
                "lexical_focus",
                self.core.hybrid_lexical_focus_dense_weight,
                self.core.hybrid_lexical_focus_expanded_weight,
                self.core.hybrid_lexical_focus_raw_weight,
            )
        return (
            "balanced",
            self.core.hybrid_balanced_dense_weight,
            self.core.hybrid_balanced_expanded_weight,
            self.core.hybrid_balanced_raw_weight,
        )

    def _cache_key(
        self,
        normalized_question: str,
        *,
        query_type: str | None,
        retrieval_confidence: str | None,
        dense_weight: float,
        expanded_weight: float,
        raw_weight: float,
        top_k: int,
    ) -> str:
        material = {
            "question": normalized_question,
            "kb_id": self.kb_id,
            "corpus_fingerprint": self.corpus_fingerprint,
            "embedding_model": self.rag.embedding_model,
            "llm_model": self.rag.llm_model,
            "answer_prompt_hash": self.answer_prompt_hash,
            "query_type": query_type,
            "retrieval_confidence": retrieval_confidence,
            "dense_weight": dense_weight,
            "expanded_weight": expanded_weight,
            "raw_weight": raw_weight,
            "top_k": top_k,
        }
        return _sha256(
            json.dumps(material, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        )

    def _save_run(
        self,
        *,
        request_id: str,
        conversation_id: str,
        user_message_id: str,
        assistant_message_id: str | None,
        plan: Any,
        cache_hit: bool,
        cache_key: str | None,
        top_k: int | None,
        attempts: int,
        result_status: str,
        query_tokens: int = 0,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        elapsed_ms: int = 0,
        retrieval_channels: list[str] | None = None,
        raw_bm25_query: str | None = None,
    ) -> int:
        weight_profile, dense_weight, expanded_weight, raw_weight = (
            self._weights_for(plan.query_type, plan.retrieval_confidence)
            if plan.retrieval_confidence
            else (None, None, None, None)
        )
        return self.history.add_retrieval_run(
            {
                "request_id": request_id,
                "conversation_id": conversation_id,
                "user_message_id": user_message_id,
                "assistant_message_id": assistant_message_id,
                "route_action": plan.action,
                "retrieval_mode": plan.retrieval_mode,
                "query_type": plan.query_type,
                "retrieval_confidence": plan.retrieval_confidence,
                "dense_weight": dense_weight,
                "expanded_weight": expanded_weight,
                "raw_weight": raw_weight,
                "weight_profile": weight_profile,
                "router_reason": plan.reason,
                "router_fallback": int(plan.router_fallback),
                "trusted_force": int(plan.trusted_force),
                "negative_feedback": int(plan.negative_feedback),
                "cache_hit": int(cache_hit),
                "cache_key": cache_key,
                "top_k": top_k,
                "expanded": int(plan.expanded),
                "attempts": attempts,
                "result_status": result_status,
                "query_tokens": query_tokens,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "elapsed_ms": elapsed_ms,
                "search_queries_json": json.dumps(
                    list(plan.search_queries), ensure_ascii=False
                ),
                "lexical_keywords_json": json.dumps(
                    list(plan.lexical_keywords), ensure_ascii=False
                ),
                "raw_bm25_query": raw_bm25_query,
                "retrieval_channels_json": json.dumps(
                    retrieval_channels or [], ensure_ascii=False
                ),
                "created_at": _utc_now(),
            }
        )

    @staticmethod
    def _usage(llm_meta: dict[str, Any] | None) -> tuple[int, int]:
        if not llm_meta:
            return 0, 0
        usage = llm_meta.get("usage") or {}
        return int(usage.get("prompt_tokens") or 0), int(usage.get("completion_tokens") or 0)

    def ask(
        self,
        question: str,
        *,
        conversation_id: str | None = None,
        force_retrieve: bool = False,
        negative_feedback: bool = False,
        top_k: int | None = None,
        visitor_id: str | None = None,
    ) -> dict[str, Any]:
        """执行一轮在线问答。

        force_retrieve / negative_feedback 是可信的结构化输入，不由问题文本推断。
        """
        started = time.monotonic()
        refresh = getattr(self.backend, "refresh_if_needed", None)
        if callable(refresh):
            try:
                if refresh():
                    self.corpus_fingerprint = self._compute_corpus_fingerprint()
            except Exception:
                pass
        request_id = str(uuid.uuid4())
        if not isinstance(question, str) or not question.strip():
            raise ValueError("问题不能为空")
        question = question.strip()
        if len(question) > self.core.max_question_chars:
            raise ValueError(f"问题超过 {self.core.max_question_chars} 字符限制")
        if top_k is not None and not 1 <= top_k <= 50:
            raise ValueError("top_k 必须在 1 到 50 之间")

        if conversation_id:
            conversation = self.history.get_conversation(
                conversation_id, visitor_id=visitor_id
            )
            if conversation is None:
                raise ValueError(f"conversation_id 不存在：{conversation_id}")
            if conversation["kb_id"] != self.kb_id:
                raise ValueError("会话绑定的知识库与当前知识库不一致")
            active_root_query = conversation.get("active_root_query")
            pending_clarification = bool(conversation.get("pending_clarification"))
        else:
            conversation_id = self.history.create_conversation(
                self.kb_id, question, visitor_id=visitor_id
            )
            active_root_query = None
            pending_clarification = False

        prior_history = self.history.get_recent_messages(
            conversation_id, self.core.history_max_turns
        )
        user_message_id = self.history.add_message(
            conversation_id,
            "user",
            question,
            "received",
            request_id=request_id,
        )

        decision: RouterDecision | None = None
        router_error: str | None = None
        try:
            decision = self.router.route(question, prior_history)
        except Exception as exc:
            router_error = f"{type(exc).__name__}: {exc}"
        plan = apply_policy(
            decision,
            question,
            force_retrieve=force_retrieve,
            negative_feedback=negative_feedback,
            router_error=router_error,
        )
        if plan.action == "rewrite_and_retrieve" and hasattr(
            self.router, "check_self_contained"
        ):
            try:
                independent = self.router.check_self_contained(question)
            except Exception:
                independent = None
            if independent is not None and independent.self_contained:
                current_query = canonicalize_question(question)
                plan = replace(
                    plan,
                    action="retrieve",
                    retrieval_mode="normal",
                    search_queries=(current_query,),
                    lexical_keywords=(),
                    query_type="general",
                    retrieval_confidence="low",
                    confidence_reason=(
                        "不带历史的独立可答性检查判定当前问题可独立检索，"
                        "丢弃依赖历史生成的查询并使用原问题直接检索"
                    ),
                    topic_reset=True,
                    reason=(
                        f"{plan.reason}；不带历史的独立可答性检查判定当前问题"
                        f"可独立检索（{independent.reason}），因此重置主题"
                    ),
                )
        if (
            plan.action in {"retrieve", "rewrite_and_retrieve", "retry_retrieve"}
            and pending_clarification
            and plan.retrieval_confidence == "high"
            and len(canonicalize_question(question))
            <= self.core.clarification_low_confidence_max_chars
        ):
            plan = replace(
                plan,
                retrieval_confidence="low",
                confidence_reason=(
                    (plan.confidence_reason or "")
                    + "；程序检测到这是待澄清后的短回复，强制使用低把握保护策略"
                ).strip("；"),
            )
        normalized_question = canonicalize_question(question)
        # 原始主题锚点仅由用户原话确定；助手澄清中的候选主题不会写入这里。
        if plan.action == "clarify":
            if pending_clarification and active_root_query:
                raw_topic_query = active_root_query
            else:
                raw_topic_query = question
            topic_pending = True
        elif plan.action in {"rewrite_and_retrieve", "retry_retrieve"}:
            raw_topic_query = active_root_query or question
            topic_pending = False
        elif plan.action == "retrieve":
            if pending_clarification and active_root_query and not plan.topic_reset:
                raw_topic_query = active_root_query
            else:
                raw_topic_query = question
            topic_pending = False
        else:
            raw_topic_query = active_root_query
            topic_pending = pending_clarification
        self.history.update_topic_state(
            conversation_id,
            active_root_query=raw_topic_query,
            pending_clarification=topic_pending,
        )
        elapsed_ms = lambda: round((time.monotonic() - started) * 1000)

        # 1. 纯社交/非事实对话：不检索。
        if plan.action == "direct_answer":
            answer, llm_meta = self.backend.direct_answer(
                question,
                prior_history,
                message_max_chars=self.core.history_message_max_chars,
            )
            assistant_id = self.history.add_message(
                conversation_id,
                "assistant",
                answer,
                "direct",
                request_id=request_id,
            )
            prompt_tokens, completion_tokens = self._usage(llm_meta)
            self._save_run(
                request_id=request_id,
                conversation_id=conversation_id,
                user_message_id=user_message_id,
                assistant_message_id=assistant_id,
                plan=plan,
                cache_hit=False,
                cache_key=None,
                top_k=None,
                attempts=0,
                result_status="direct",
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                elapsed_ms=elapsed_ms(),
                raw_bm25_query=raw_topic_query,
            )
            return {
                "conversation_id": conversation_id,
                "user_message_id": user_message_id,
                "assistant_message_id": assistant_id,
                "request_id": request_id,
                "answer": answer,
                "is_refusal": False,
                "cited_source_numbers": [],
                "cited_sources": [],
                "sources": [],
                "warnings": [],
                "route": self._public_plan(plan),
                "cache_hit": False,
                "retrieval": None,
                "llm": {"model": self.rag.llm_model, **(llm_meta or {})},
                "elapsed_seconds": round(time.monotonic() - started, 2),
            }

        # 2. 澄清：向用户提问，不检索。
        if plan.action == "clarify":
            answer = str(plan.clarification_question)
            assistant_id = self.history.add_message(
                conversation_id,
                "assistant",
                answer,
                "clarification",
                request_id=request_id,
            )
            self._save_run(
                request_id=request_id,
                conversation_id=conversation_id,
                user_message_id=user_message_id,
                assistant_message_id=assistant_id,
                plan=plan,
                cache_hit=False,
                cache_key=None,
                top_k=None,
                attempts=0,
                result_status="clarification",
                elapsed_ms=elapsed_ms(),
                raw_bm25_query=raw_topic_query,
            )
            return {
                "conversation_id": conversation_id,
                "user_message_id": user_message_id,
                "assistant_message_id": assistant_id,
                "request_id": request_id,
                "answer": answer,
                "is_refusal": False,
                "is_clarification": True,
                "cited_source_numbers": [],
                "cited_sources": [],
                "sources": [],
                "warnings": [],
                "route": self._public_plan(plan),
                "cache_hit": False,
                "retrieval": None,
                "llm": None,
                "elapsed_seconds": round(time.monotonic() - started, 2),
            }

        requested_top_k = top_k if top_k is not None else self.rag.top_k
        effective_top_k = (
            max(requested_top_k, self.core.expanded_top_k)
            if plan.expanded
            else requested_top_k
        )
        weight_profile, dense_weight, expanded_weight, raw_weight = self._weights_for(
            plan.query_type, plan.retrieval_confidence
        )

        # 3. 只有原始问题本身被判定为独立 retrieve，且未绕过缓存时才查缓存。
        cache_key: str | None = None
        cache_candidate = (
            plan.action == "retrieve"
            and not plan.bypass_cache
            and bool(plan.search_queries)
        )
        if cache_candidate:
            cache_key = self._cache_key(
                normalized_question,
                query_type=plan.query_type,
                retrieval_confidence=plan.retrieval_confidence,
                dense_weight=dense_weight,
                expanded_weight=expanded_weight,
                raw_weight=raw_weight,
                top_k=effective_top_k,
            )
            cached = self.cache.get(cache_key)
            if cached is not None:
                sources = cached["sources"]
                cited_numbers = [
                    int(source["source_number"])
                    for source in sources
                    if source.get("cited")
                ]
                cited_sources = [
                    source for source in sources if source.get("cited")
                ]
                warnings = cached["warnings"]
                assistant_id = self.history.add_message(
                    conversation_id,
                    "assistant",
                    cached["answer"],
                    "cached",
                    request_id=request_id,
                    cache_key=cache_key,
                )
                self.history.replace_message_sources(assistant_id, sources)
                self._save_run(
                    request_id=request_id,
                    conversation_id=conversation_id,
                    user_message_id=user_message_id,
                    assistant_message_id=assistant_id,
                    plan=plan,
                    cache_hit=True,
                    cache_key=cache_key,
                    top_k=effective_top_k,
                    attempts=0,
                    result_status="cached",
                    elapsed_ms=elapsed_ms(),
                    raw_bm25_query=raw_topic_query,
                )
                return {
                    "conversation_id": conversation_id,
                    "user_message_id": user_message_id,
                    "assistant_message_id": assistant_id,
                    "request_id": request_id,
                    "answer": cached["answer"],
                    "is_refusal": legacy.is_refusal_answer(cached["answer"]),
                    "cited_source_numbers": cited_numbers,
                    "cited_sources": cited_sources,
                    "sources": sources,
                    "warnings": warnings,
                    "route": self._public_plan(plan),
                    "cache_hit": True,
                    "retrieval": {
                        "top_k": effective_top_k,
                        "reused": True,
                        "query_tokens": 0,
                        "search_queries": list(plan.search_queries),
                        "lexical_keywords": list(plan.lexical_keywords),
                        "dense_ranking_count": len(plan.search_queries),
                        "lexical_ranking_count": 2,
                        "raw_bm25_query": raw_topic_query,
                        "query_type": plan.query_type,
                        "dense_weight": dense_weight,
                        "expanded_weight": expanded_weight,
                        "raw_weight": raw_weight,
                        "retrieval_confidence": plan.retrieval_confidence,
                        "weight_profile": weight_profile,
                    },
                    "llm": {"model": self.rag.llm_model, "cached": True},
                    "elapsed_seconds": round(time.monotonic() - started, 2),
                }

        # 4. 向量检索、证据组装、最终回答。
        assert plan.search_queries
        retrieval = self.backend.retrieve(
            list(plan.search_queries),
            effective_top_k,
            lexical_keywords=list(plan.lexical_keywords),
            raw_query=raw_topic_query,
            dense_candidates=self.core.hybrid_dense_candidates,
            lexical_candidates=self.core.hybrid_lexical_candidates,
            rrf_k=self.core.hybrid_rrf_k,
            dense_weight=dense_weight,
            expanded_weight=expanded_weight,
            raw_weight=raw_weight,
            rare_df_ratio=self.core.hybrid_rare_term_df_ratio,
            rare_term_weight=self.core.hybrid_rare_term_weight,
            exact_keyword_weight=self.core.hybrid_exact_keyword_weight,
        )
        context, sources = self.backend.build_context(retrieval.hits)
        used_channels = sorted(
            {
                channel
                for hit in retrieval.hits
                for channel in (hit.get("retrieval_channels") or [])
            }
        )
        warnings: list[str] = []
        llm_meta: dict[str, Any] | None = None
        valid_cited: list[int] = []
        invalid_cited: list[int] = []

        if not context or not sources:
            answer = legacy.NO_ANSWER_TEXT
            is_refusal = True
            warnings.append("没有可用检索上下文，未调用最终回答模型")
        else:
            answer, llm_meta = self.backend.answer(
                question,
                context,
                history=prior_history,
                message_max_chars=self.core.history_message_max_chars,
            )
            cited = sorted({int(value) for value in legacy.CITATION_RE.findall(answer)})
            valid_numbers = {int(source["source_number"]) for source in sources}
            valid_cited = [value for value in cited if value in valid_numbers]
            invalid_cited = [value for value in cited if value not in valid_numbers]
            is_refusal = legacy.is_refusal_answer(answer)
            if llm_meta.get("finish_reason") == "length":
                warnings.append("LLM 输出达到 max_tokens，回答可能被截断")
            if invalid_cited:
                warnings.append(f"回答包含不存在的来源编号：{invalid_cited}")
            if not is_refusal and not valid_cited:
                warnings.append("回答未包含有效的 [来源N] 引用")
            for source in sources:
                source["cited"] = int(source["source_number"]) in set(valid_cited)

        cited_sources = [source for source in sources if source.get("cited")]
        cited_numbers = [int(source["source_number"]) for source in cited_sources]
        result_status = "refused" if is_refusal else "answered"
        cacheable = (
            cache_candidate
            and cache_key is not None
            and not warnings
            and not force_retrieve
            and not negative_feedback
            and result_status in {"answered", "refused"}
        )
        if cacheable:
            self.cache.put(
                cache_key=cache_key,
                question_normalized=normalized_question,
                answer=answer,
                sources=sources,
                warnings=warnings,
                kb_id=self.kb_id,
                corpus_fingerprint=self.corpus_fingerprint,
                answer_prompt_hash=self.answer_prompt_hash,
                embedding_model=self.rag.embedding_model,
                llm_model=self.rag.llm_model,
                ttl_hours=self.core.cache_ttl_hours,
            )
        assistant_id = self.history.add_message(
            conversation_id,
            "assistant",
            answer,
            result_status,
            request_id=request_id,
            cache_key=cache_key if cacheable else None,
        )
        self.history.replace_message_sources(assistant_id, sources)
        prompt_tokens, completion_tokens = self._usage(llm_meta)
        self._save_run(
            request_id=request_id,
            conversation_id=conversation_id,
            user_message_id=user_message_id,
            assistant_message_id=assistant_id,
            plan=plan,
            cache_hit=False,
            cache_key=cache_key,
            top_k=effective_top_k,
            attempts=1,
            result_status=result_status,
            query_tokens=retrieval.query_tokens,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            elapsed_ms=elapsed_ms(),
            retrieval_channels=used_channels,
            raw_bm25_query=raw_topic_query,
        )
        return {
            "conversation_id": conversation_id,
            "user_message_id": user_message_id,
            "assistant_message_id": assistant_id,
            "request_id": request_id,
            "answer": answer,
            "is_refusal": is_refusal,
            "cited_source_numbers": cited_numbers,
            "invalid_source_numbers": invalid_cited,
            "cited_sources": cited_sources,
            "sources": sources,
            "warnings": warnings,
            "route": self._public_plan(plan),
            "cache_hit": False,
            "retrieval": {
                "search_queries": list(plan.search_queries),
                "lexical_keywords": list(plan.lexical_keywords),
                "lexical_queries": list(
                    getattr(retrieval, "lexical_queries", [])
                ),
                "raw_bm25_query": raw_topic_query,
                "dense_ranking_count": len(plan.search_queries),
                "lexical_ranking_count": len(
                    getattr(retrieval, "lexical_queries", [])
                ),
                "top_k_requested": effective_top_k,
                "raw_hits": retrieval.raw_hits,
                "duplicates_removed": retrieval.duplicates_removed,
                "filtered_by_distance": retrieval.filtered_by_distance,
                "query_tokens": retrieval.query_tokens,
                "context_chunks": len(sources),
                "context_chars": len(context),
                "max_context_chars": self.rag.max_context_chars,
                "channels_used": used_channels,
                "rrf_k": self.core.hybrid_rrf_k,
                "dense_weight": dense_weight,
                "expanded_weight": expanded_weight,
                "raw_weight": raw_weight,
                "query_type": plan.query_type,
                "retrieval_confidence": plan.retrieval_confidence,
                "weight_profile": weight_profile,
                "rare_term_df_ratio": self.core.hybrid_rare_term_df_ratio,
                "rare_term_weight": self.core.hybrid_rare_term_weight,
                "exact_keyword_weight": self.core.hybrid_exact_keyword_weight,
            },
            "llm": {"model": self.rag.llm_model, **(llm_meta or {})},
            "elapsed_seconds": round(time.monotonic() - started, 2),
        }

    def _public_plan(self, plan: Any) -> dict[str, Any]:
        weight_profile, dense_weight, expanded_weight, raw_weight = (
            self._weights_for(plan.query_type, plan.retrieval_confidence)
            if plan.retrieval_confidence
            else (None, None, None, None)
        )
        return {
            "action": plan.action,
            "retrieval_mode": plan.retrieval_mode,
            "clarification_question": plan.clarification_question,
            "reason": plan.reason,
            "bypass_cache": plan.bypass_cache,
            "expanded": plan.expanded,
            "router_fallback": plan.router_fallback,
            "trusted_force": plan.trusted_force,
            "negative_feedback": plan.negative_feedback,
            "search_queries": list(plan.search_queries),
            "lexical_keywords": list(plan.lexical_keywords),
            "query_type": plan.query_type,
            "retrieval_confidence": plan.retrieval_confidence,
            "confidence_reason": plan.confidence_reason,
            "weight_profile": weight_profile,
            "topic_reset": plan.topic_reset,
            "dense_weight": dense_weight,
            "expanded_weight": expanded_weight,
            "raw_weight": raw_weight,
        }

    def record_feedback(
        self,
        message_id: str,
        rating: int,
        reason: str | None = None,
        *,
        visitor_id: str | None = None,
    ) -> None:
        """rating=1 点赞，rating=-1 点踩；负反馈会立即使相关回答缓存失效。"""
        self.history.record_feedback(
            message_id, rating, reason, visitor_id=visitor_id
        )

    def get_recent_history(
        self, conversation_id: str, max_turns: int | None = None
    ) -> list[dict[str, Any]]:
        return self.history.get_recent_messages(
            conversation_id, max_turns or self.core.history_max_turns
        )

    def get_retrieval_runs(self, conversation_id: str) -> list[dict[str, Any]]:
        return self.history.list_retrieval_runs(conversation_id)

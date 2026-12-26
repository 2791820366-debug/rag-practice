"""路由结果的确定性校验与可信标志覆盖。

这里绝不根据自然语言中的“检索、重查、不要搜索”等关键词决定动作；
只有调用方明确传入的布尔/反馈标志才属于可信控制信号。
"""

from __future__ import annotations

from dataclasses import dataclass

from ..schemas import RouterDecision


@dataclass(frozen=True)
class ExecutionPlan:
    action: str
    standalone_query: str | None
    retrieval_mode: str | None
    clarification_question: str | None
    reason: str
    bypass_cache: bool = False
    expanded: bool = False
    router_fallback: bool = False
    trusted_force: bool = False
    negative_feedback: bool = False
    search_queries: tuple[str, ...] = ()
    lexical_keywords: tuple[str, ...] = ()
    query_type: str | None = None
    retrieval_confidence: str | None = None
    confidence_reason: str | None = None
    topic_reset: bool = False


def canonicalize_question(text: str) -> str:
    """仅做无损的空白规范化，不删标点、否定词或改变大小写。"""
    return " ".join(text.strip().split())


def fallback_plan(question: str, reason: str) -> ExecutionPlan:
    query = canonicalize_question(question)
    return ExecutionPlan(
        action="retrieve",
        standalone_query=query,
        retrieval_mode="normal",
        clarification_question=None,
        reason=reason,
        bypass_cache=False,
        expanded=False,
        router_fallback=True,
        search_queries=(query,),
        query_type="general",
        retrieval_confidence="low",
        confidence_reason="路由失败或类型不明，使用低把握保护策略",
    )


def apply_policy(
    decision: RouterDecision | None,
    question: str,
    *,
    force_retrieve: bool = False,
    negative_feedback: bool = False,
    router_error: str | None = None,
) -> ExecutionPlan:
    """把模型语义判断约束为有限、安全的执行计划。"""
    trusted_force = bool(force_retrieve or negative_feedback)
    if decision is None:
        if trusted_force:
            query = canonicalize_question(question)
            return ExecutionPlan(
                action="retry_retrieve",
                standalone_query=query,
                retrieval_mode="expanded",
                clarification_question=None,
                reason=f"可信反馈要求重查；路由器不可用：{router_error or 'unknown'}",
                bypass_cache=True,
                expanded=True,
                trusted_force=bool(force_retrieve),
                negative_feedback=bool(negative_feedback),
                search_queries=(query,),
                query_type="general",
                retrieval_confidence="low",
                confidence_reason="可信反馈强制重查，使用低把握保护策略",
            )
        return fallback_plan(
            question, f"路由失败，安全回退正常检索：{router_error or 'unknown'}"
        )

    if trusted_force:
        rewritten = decision.standalone_query and decision.standalone_query.strip()
        query = rewritten or canonicalize_question(question)
        queries = list(decision.search_queries) if decision.search_queries else [query]
        if query not in queries:
            queries.insert(0, query)
        return ExecutionPlan(
            action="retry_retrieve",
            standalone_query=query,
            retrieval_mode="expanded",
            clarification_question=None,
            reason=(
                f"可信反馈强制重查；原路由={decision.action}；"
                f"路由理由={decision.reason}"
            ),
            bypass_cache=True,
            expanded=True,
            trusted_force=bool(force_retrieve),
            negative_feedback=bool(negative_feedback),
            search_queries=tuple(queries[:4]),
            lexical_keywords=tuple(decision.lexical_keywords),
            query_type=decision.query_type or "general",
            retrieval_confidence="low",
            confidence_reason="可信反馈强制重查，使用低把握保护策略",
        )

    action = decision.action
    if action == "direct_answer":
        return ExecutionPlan(
            action=action,
            standalone_query=None,
            retrieval_mode=None,
            clarification_question=None,
            reason=decision.reason,
            search_queries=(),
            lexical_keywords=(),
            query_type=None,
            retrieval_confidence=None,
            confidence_reason=None,
        )
    if action == "clarify":
        return ExecutionPlan(
            action=action,
            standalone_query=None,
            retrieval_mode=None,
            clarification_question=decision.clarification_question.strip(),
            reason=decision.reason,
            search_queries=(),
            lexical_keywords=(),
            query_type=None,
            retrieval_confidence=None,
            confidence_reason=None,
        )

    rewritten = canonicalize_question(decision.standalone_query or "")
    if not rewritten:
        return fallback_plan(question, "路由缺少有效改写问题，安全回退正常检索")

    if action == "rewrite_and_retrieve":
        if canonicalize_question(rewritten) == canonicalize_question(question):
            action = "retrieve"
        return ExecutionPlan(
            action=action,
            standalone_query=rewritten,
            retrieval_mode="normal",
            clarification_question=None,
            reason=decision.reason,
            search_queries=tuple(decision.search_queries),
            lexical_keywords=tuple(decision.lexical_keywords),
            query_type=decision.query_type,
            retrieval_confidence=decision.retrieval_confidence,
            confidence_reason=decision.confidence_reason,
        )
    if action == "retrieve":
        return ExecutionPlan(
            action="retrieve",
            standalone_query=rewritten,
            retrieval_mode="normal",
            clarification_question=None,
            reason=decision.reason,
            search_queries=tuple(decision.search_queries),
            lexical_keywords=tuple(decision.lexical_keywords),
            query_type=decision.query_type,
            retrieval_confidence=decision.retrieval_confidence,
            confidence_reason=decision.confidence_reason,
        )
    if action == "retry_retrieve":
        return ExecutionPlan(
            action="retry_retrieve",
            standalone_query=rewritten,
            retrieval_mode="expanded",
            clarification_question=None,
            reason=decision.reason,
            bypass_cache=True,
            expanded=True,
            search_queries=tuple(decision.search_queries),
            lexical_keywords=tuple(decision.lexical_keywords),
            query_type=decision.query_type,
            retrieval_confidence=decision.retrieval_confidence,
            confidence_reason=decision.confidence_reason,
        )
    return fallback_plan(question, f"未知 action={action}，安全回退正常检索")

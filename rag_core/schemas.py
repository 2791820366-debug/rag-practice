"""路由器与在线服务的结构化数据模型。"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


RouteAction = Literal[
    "direct_answer",
    "clarify",
    "retrieve",
    "rewrite_and_retrieve",
    "retry_retrieve",
]
RetrievalMode = Literal["normal", "expanded"]
QueryType = Literal["precise_fact", "general"]
RetrievalConfidence = Literal["high", "low"]


class RouterDecision(BaseModel):
    """LLM 路由器唯一允许输出的结构。"""

    model_config = ConfigDict(extra="forbid")

    action: RouteAction
    standalone_query: str | None = None
    retrieval_mode: RetrievalMode | None = None
    clarification_question: str | None = None
    reason: str = Field(min_length=1, max_length=1000)
    query_type: QueryType | None = None
    retrieval_confidence: RetrievalConfidence | None = None
    confidence_reason: str | None = Field(default=None, max_length=500)
    search_queries: list[str] = Field(default_factory=list, max_length=4)
    lexical_keywords: list[str] = Field(default_factory=list, max_length=8)

    @field_validator("search_queries", "lexical_keywords")
    @classmethod
    def clean_terms(cls, values: list[str]) -> list[str]:
        cleaned: list[str] = []
        for value in values:
            text = " ".join(str(value).strip().split())
            if text and text not in cleaned:
                cleaned.append(text)
        return cleaned

    @model_validator(mode="after")
    def validate_action_fields(self) -> "RouterDecision":
        if self.action in {"retrieve", "rewrite_and_retrieve", "retry_retrieve"}:
            if not self.standalone_query or not self.standalone_query.strip():
                raise ValueError("检索动作必须提供 standalone_query")
            if self.clarification_question:
                raise ValueError("检索动作不能同时提供 clarification_question")
            if self.action == "retrieve" and self.retrieval_mode not in {None, "normal"}:
                raise ValueError("retrieve 的 retrieval_mode 必须是 normal")
            if self.action == "retry_retrieve" and self.retrieval_mode != "expanded":
                raise ValueError("retry_retrieve 必须使用 expanded")
            if self.query_type not in {"precise_fact", "general"}:
                raise ValueError(
                    "检索动作必须标记 query_type 为 precise_fact 或 general"
                )
            if self.retrieval_confidence not in {"high", "low"}:
                raise ValueError(
                    "检索动作必须标记 retrieval_confidence 为 high 或 low"
                )
            if not self.confidence_reason or not self.confidence_reason.strip():
                raise ValueError("检索动作必须提供 confidence_reason")
            query = self.standalone_query.strip()
            if not self.search_queries:
                self.search_queries = [query]
            elif query not in self.search_queries:
                self.search_queries.insert(0, query)
            if len(self.search_queries) != 3:
                raise ValueError("检索动作必须提供恰好 3 条唯一的 search_queries")
            if not 2 <= len(self.lexical_keywords) <= 8:
                raise ValueError("检索动作必须提供 2～8 个唯一的 lexical_keywords")
            if any(len(item) > 300 for item in self.search_queries):
                raise ValueError("单条 search_query 不能超过 300 字符")
            if any(len(item) > 80 for item in self.lexical_keywords):
                raise ValueError("单个 lexical_keyword 不能超过 80 字符")
        elif self.action == "clarify":
            if not self.clarification_question or not self.clarification_question.strip():
                raise ValueError("clarify 必须提供 clarification_question")
            if self.standalone_query or self.retrieval_mode:
                raise ValueError("clarify 不能同时提供检索字段")
            if self.search_queries or self.lexical_keywords:
                raise ValueError("clarify 不能提供检索查询或关键词")
            if self.query_type is not None:
                raise ValueError("clarify 不能提供 query_type")
            if self.retrieval_confidence is not None or self.confidence_reason is not None:
                raise ValueError("clarify 不能提供置信度字段")
        elif self.action == "direct_answer":
            if self.standalone_query or self.retrieval_mode or self.clarification_question:
                raise ValueError("direct_answer 不能携带检索或澄清字段")
            if self.search_queries or self.lexical_keywords:
                raise ValueError("direct_answer 不能提供检索查询或关键词")
            if self.query_type is not None:
                raise ValueError("direct_answer 不能提供 query_type")
            if self.retrieval_confidence is not None or self.confidence_reason is not None:
                raise ValueError("direct_answer 不能提供置信度字段")
        return self


class SelfContainedDecision(BaseModel):
    """不看聊天历史时，当前问题是否能独立成为一个检索主题。"""

    model_config = ConfigDict(extra="forbid")

    self_contained: bool
    reason: str = Field(min_length=1, max_length=500)

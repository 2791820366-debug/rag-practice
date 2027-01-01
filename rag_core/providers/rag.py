"""复用 query_rag 的 Embedding、Chroma 与最终回答能力。"""

from __future__ import annotations

import time
from typing import Any

import query_rag as legacy
import requests
from storage_layout import raw_pdf_path

from ..retrieval import HybridRetrievalOutput, HybridRetriever
from ..config import CoreConfig
from ..knowledge import KnowledgeBaseStore
from ..storage import Database


DIRECT_SYSTEM_PROMPT = """你是文档问答助手的对话层，本轮被判定为无需检索的社交/非事实对话。
请简短、自然、礼貌地回应。不要声称读过知识库或文档，不要编造产品事实、数字、网址、价格或操作步骤。
如果用户实际上提出了需要事实依据的问题，应说明这需要查询知识库，不要凭记忆猜测。"""


class RagBackend:
    def __init__(
        self,
        config: legacy.Config,
        core_config: CoreConfig | None = None,
    ):
        self.config = config
        self.core = core_config or CoreConfig.load()
        self.collection = legacy.get_collection(config)
        self.store = KnowledgeBaseStore(Database(self.core.db_path), self.core.kb_id)
        self.store.register_kb(
            name="Quick BI 知识库",
            chroma_collection=config.collection_name,
            embedding_model=config.embedding_model,
            embedding_dimension=config.embedding_dimension,
        )
        legacy_pdf = raw_pdf_path()
        self.store.import_legacy_if_empty(
            chunks_path=config.chunks_path,
            source_path=legacy_pdf if legacy_pdf.is_file() else None,
        )
        self.chunks: dict[str, dict[str, Any]] = {}
        self.hybrid: HybridRetriever | None = None
        self.generation = -1
        self.refresh_if_needed()

    def refresh_if_needed(self) -> bool:
        generation = self.store.get_generation()
        if generation == self.generation and self.hybrid is not None:
            return False
        self.chunks = self.store.get_active_chunks()
        self.hybrid = HybridRetriever(self.chunks)
        self.generation = generation
        return True

    def _embed_queries(self, texts: list[str]) -> tuple[list[list[float]], int]:
        if not self.config.query_api_key:
            raise RuntimeError("未配置 DASHSCOPE_API_KEY")
        payload = {
            "model": self.config.embedding_model,
            "input": texts,
            "dimensions": self.config.embedding_dimension,
            "encoding_format": "float",
        }
        headers = {
            "Authorization": f"Bearer {self.config.query_api_key}",
            "Content-Type": "application/json",
        }
        url = f"{self.config.query_base_url}/embeddings"
        last_error = "未知错误"
        for attempt in range(1, self.config.embedding_max_retries + 1):
            retry_after: float | None = None
            try:
                response = requests.post(
                    url,
                    headers=headers,
                    json=payload,
                    timeout=(15, self.config.embedding_timeout),
                )
            except requests.RequestException as exc:
                last_error = f"{type(exc).__name__}: {exc}"
            else:
                if response.status_code == 200:
                    try:
                        result = response.json()
                        items = sorted(result["data"], key=lambda item: item["index"])
                        if len(items) != len(texts):
                            raise ValueError("返回向量数量与查询数量不一致")
                        vectors = []
                        for expected, item in enumerate(items):
                            if int(item["index"]) != expected:
                                raise ValueError("Embedding index 不连续")
                            vector = [float(value) for value in item["embedding"]]
                            if len(vector) != self.config.embedding_dimension:
                                raise ValueError("查询向量维度与索引不一致")
                            vectors.append(vector)
                        usage = result.get("usage") or {}
                        return vectors, int(usage.get("total_tokens") or 0)
                    except (KeyError, TypeError, ValueError, IndexError, ValueError) as exc:
                        last_error = f"响应解析失败：{exc}"
                elif response.status_code in legacy.RETRYABLE_HTTP_STATUS:
                    last_error = f"HTTP {response.status_code}: {response.text[:500]}"
                    retry_after = legacy.parse_retry_after(
                        response.headers.get("Retry-After")
                    )
                else:
                    raise RuntimeError(
                        f"查询 Embedding API 返回 HTTP {response.status_code}: "
                        f"{response.text[:800]}"
                    )
            if attempt < self.config.embedding_max_retries:
                time.sleep(legacy.retry_delay(attempt, retry_after))
        raise RuntimeError(f"查询向量化失败：{last_error}")

    def retrieve(
        self,
        search_queries: list[str] | tuple[str, ...],
        top_k: int,
        *,
        lexical_keywords: list[str] | tuple[str, ...] | None = None,
        raw_query: str | None = None,
        dense_candidates: int | None = None,
        lexical_candidates: int | None = None,
        rrf_k: int | None = None,
        dense_weight: float | None = None,
        expanded_weight: float | None = None,
        raw_weight: float | None = None,
        rare_df_ratio: float | None = None,
        rare_term_weight: float | None = None,
        exact_keyword_weight: float | None = None,
    ) -> HybridRetrievalOutput:
        queries: list[str] = []
        for item in search_queries:
            cleaned = " ".join(str(item).strip().split())
            if cleaned and cleaned not in queries:
                queries.append(cleaned)
        queries = queries[:4]
        if not queries:
            raise ValueError("检索查询不能为空")
        keywords: list[str] = []
        for item in lexical_keywords or []:
            cleaned = " ".join(str(item).strip().split())
            if cleaned and cleaned not in keywords:
                keywords.append(cleaned)
        keywords = keywords[:8]
        vectors, tokens = self._embed_queries(queries)
        assert self.hybrid is not None
        result = self.hybrid.search(
            self.collection,
            vectors,
            queries,
            keywords,
            raw_query=raw_query or query,
            top_k=top_k,
            dense_candidates=dense_candidates or 50,
            lexical_candidates=lexical_candidates or 50,
            rrf_k=rrf_k or 60,
            dense_weight=dense_weight if dense_weight is not None else 0.50,
            expanded_weight=expanded_weight if expanded_weight is not None else 0.25,
            raw_weight=raw_weight if raw_weight is not None else 0.25,
            rare_df_ratio=rare_df_ratio if rare_df_ratio is not None else 0.02,
            rare_term_weight=rare_term_weight if rare_term_weight is not None else 1.0,
            exact_keyword_weight=(
                exact_keyword_weight if exact_keyword_weight is not None else 0.35
            ),
            max_distance=self.config.max_distance,
        )
        result.query_tokens = tokens  # type: ignore[attr-defined]
        return result

    def build_context(
        self, hits: list[dict[str, Any]]
    ) -> tuple[str, list[dict[str, Any]]]:
        context, sources = legacy.build_prompt_context(self.config, hits)
        by_id = {hit["chunk_id"]: hit for hit in hits}
        for source in sources:
            hit = by_id.get(source["chunk_id"])
            if not hit:
                continue
            source.update(
                {
                    "retrieval_score_type": hit.get(
                        "retrieval_score_type", "cosine_similarity"
                    ),
                    "fused_score": hit.get("score"),
                    "dense_similarity": hit.get("dense_similarity"),
                    "lexical_score": hit.get("lexical_score"),
                    "retrieval_channels": hit.get("retrieval_channels") or [],
                    "matched_keywords": hit.get("matched_keywords") or [],
                    "matched_rare_terms": hit.get("matched_rare_terms") or [],
                    "dense_channel_rank": hit.get("dense_channel_rank"),
                    "expanded_channel_rank": hit.get("expanded_channel_rank"),
                    "raw_channel_rank": hit.get("raw_channel_rank"),
                    "fusion_method": hit.get("fusion_method"),
                }
            )
        return context, sources

    def answer(
        self,
        question: str,
        context: str,
        *,
        history: list[dict[str, Any]] | None = None,
        message_max_chars: int = 800,
    ) -> tuple[str, dict[str, Any]]:
        messages = legacy.build_messages(
            context,
            question,
            history=history,
            history_message_max_chars=message_max_chars,
        )
        return legacy.call_llm(self.config, messages)

    def direct_answer(
        self,
        question: str,
        history: list[dict[str, Any]],
        *,
        message_max_chars: int,
    ) -> tuple[str, dict[str, Any]]:
        messages: list[dict[str, str]] = [
            {"role": "system", "content": DIRECT_SYSTEM_PROMPT}
        ]
        for item in history[-8:]:
            role = item.get("role")
            if role not in {"user", "assistant"}:
                continue
            content = str(item.get("content") or "").strip()
            if len(content) > message_max_chars:
                content = content[: message_max_chars - 1] + "…"
            messages.append({"role": role, "content": content})
        messages.append({"role": "user", "content": question})
        return legacy.call_llm(self.config, messages)

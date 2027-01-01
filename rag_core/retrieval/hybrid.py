"""本地混合检索，不依赖外部搜索引擎。"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from typing import Any


ALNUM_RE = re.compile(r"[a-z0-9]+(?:[._+-][a-z0-9]+)*(?:\+\+)?")
CJK_CHAR_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")


def normalize_for_search(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).lower().split())


def _is_cjk_unit(unit: str) -> bool:
    return len(unit) == 1 and bool(CJK_CHAR_RE.fullmatch(unit))


def _join_units(units: tuple[str, ...]) -> str:
    """纯中文直接拼接；只要包含英文/数字单位，就用 | 明确标出边界。"""
    if all(_is_cjk_unit(unit) for unit in units):
        return "".join(units)
    parts: list[str] = []
    cjk_buffer = ""
    for unit in units:
        if _is_cjk_unit(unit):
            cjk_buffer += unit
            continue
        if cjk_buffer:
            parts.append(cjk_buffer)
            cjk_buffer = ""
        parts.append(unit)
    if cjk_buffer:
        parts.append(cjk_buffer)
    return "|".join(parts)


def tokenize(text: str) -> list[str]:
    """中文单字与完整英文/数字词统一成单位，再生成 bigram 与 trigram。"""
    normalized = unicodedata.normalize("NFKC", text).lower()
    segments: list[list[str]] = []
    current: list[str] = []
    index = 0
    while index < len(normalized):
        char = normalized[index]
        if char in "\r\n":
            if current:
                segments.append(current)
                current = []
            index += 1
            continue
        if char.isspace():
            index += 1
            continue
        if CJK_CHAR_RE.fullmatch(char):
            current.append(char)
            index += 1
            continue
        match = ALNUM_RE.match(normalized, index)
        if match:
            current.append(match.group(0))
            index = match.end()
            continue
        if current:
            segments.append(current)
            current = []
        index += 1
    if current:
        segments.append(current)

    tokens: list[str] = []
    for units in segments:
        for unit in units:
            if not _is_cjk_unit(unit):
                tokens.append(unit)
        if len(units) == 1 and _is_cjk_unit(units[0]):
            tokens.append(units[0])
        for size in (2, 3):
            for start in range(0, len(units) - size + 1):
                tokens.append(_join_units(tuple(units[start : start + size])))
    return tokens


@dataclass(frozen=True)
class BM25Hit:
    chunk_id: str
    score: float
    matched_keywords: tuple[str, ...]
    matched_rare_terms: tuple[str, ...]


class BM25Index:
    def __init__(self, chunks: dict[str, dict[str, Any]], *, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.chunk_ids = sorted(chunks)
        self.term_frequencies: dict[str, Counter[str]] = {}
        self.lengths: dict[str, int] = {}
        self.normalized_texts: dict[str, str] = {}
        document_frequency: Counter[str] = Counter()
        for chunk_id in self.chunk_ids:
            chunk = chunks[chunk_id]
            searchable = str(chunk.get("embedding_text") or chunk.get("text") or "")
            tokens = tokenize(searchable)
            frequencies = Counter(tokens)
            self.term_frequencies[chunk_id] = frequencies
            self.lengths[chunk_id] = len(tokens)
            self.normalized_texts[chunk_id] = normalize_for_search(searchable)
            document_frequency.update(frequencies.keys())
        self.document_count = len(self.chunk_ids)
        self.document_frequency = document_frequency
        self.average_length = (
            sum(self.lengths.values()) / self.document_count
            if self.document_count
            else 0.0
        )
        self.idf = {
            term: math.log(
                1.0
                + (self.document_count - frequency + 0.5) / (frequency + 0.5)
            )
            for term, frequency in document_frequency.items()
        }
    def keyword_idf(self, keyword: str) -> float:
        if self.document_count == 0:
            return 0.0
        normalized = normalize_for_search(keyword)
        frequency = 0
        for text in self.normalized_texts.values():
            if normalized and normalized in text:
                frequency += 1
        return math.log(1.0 + (self.document_count - frequency + 0.5) / (frequency + 0.5))

    def search(
        self,
        query: str,
        *,
        keywords: tuple[str, ...] | list[str] = (),
        limit: int = 50,
        rare_df_ratio: float = 0.02,
        rare_term_weight: float = 1.0,
        exact_keyword_weight: float = 0.35,
    ) -> list[BM25Hit]:
        query_tokens = tokenize(query)
        clean_keywords = [
            normalize_for_search(keyword)
            for keyword in keywords
            if normalize_for_search(keyword)
        ]
        keyword_stats = {}
        for keyword in clean_keywords:
            frequency = sum(
                1 for text in self.normalized_texts.values() if keyword in text
            )
            ratio = frequency / max(self.document_count, 1)
            idf = math.log(
                1.0
                + (self.document_count - frequency + 0.5) / (frequency + 0.5)
            )
            keyword_stats[keyword] = (idf, ratio)
        results: list[BM25Hit] = []
        for chunk_id in self.chunk_ids:
            frequencies = self.term_frequencies[chunk_id]
            doc_length = self.lengths[chunk_id]
            score = 0.0
            rare_contribution = 0.0
            matched_rare: set[str] = set()
            denominator_base = self.k1 * (
                1.0 - self.b + self.b * doc_length / max(self.average_length, 1e-9)
            )
            for term in query_tokens:
                term_frequency = frequencies.get(term, 0)
                if not term_frequency:
                    continue
                contribution = self.idf.get(term, 0.0) * (
                    term_frequency * (self.k1 + 1.0)
                    / (term_frequency + denominator_base)
                )
                score += contribution
                ratio = self.document_frequency.get(term, 0) / max(
                    self.document_count, 1
                )
                if ratio <= rare_df_ratio:
                    rare_contribution += contribution
                    matched_rare.add(term)
            # 罕见查询词在标准 BM25 之外再获得一份可配置增益。
            score += rare_term_weight * rare_contribution
            matched: list[str] = []
            normalized_text = self.normalized_texts[chunk_id]
            for keyword in clean_keywords:
                if keyword in normalized_text:
                    matched.append(keyword)
                    # 精确关键词只做温和加权，避免压过 BM25 主体。
                    keyword_idf, keyword_ratio = keyword_stats[keyword]
                    exact_contribution = exact_keyword_weight * keyword_idf
                    score += exact_contribution
                    if keyword_ratio <= rare_df_ratio:
                        score += rare_term_weight * exact_contribution
                        matched_rare.add(keyword)
            if score > 0:
                results.append(
                    BM25Hit(
                        chunk_id,
                        score,
                        tuple(matched),
                        tuple(sorted(matched_rare)),
                    )
                )
        results.sort(key=lambda item: (-item.score, item.chunk_id))
        return results[: max(limit, 0)]


@dataclass
class HybridRetrievalOutput:
    hits: list[dict[str, Any]]
    raw_hits: int
    duplicates_removed: int
    filtered_by_distance: int
    search_queries: list[str]
    lexical_keywords: list[str]
    lexical_queries: list[str]
    rrf_k: int
    raw_bm25_query: str = ""


class HybridRetriever:
    def __init__(self, chunks: dict[str, dict[str, Any]]):
        self.chunks = chunks
        self.bm25 = BM25Index(chunks)

    def search(
        self,
        collection: Any,
        vectors: list[list[float]],
        search_queries: list[str],
        lexical_keywords: list[str],
        *,
        raw_query: str | None = None,
        top_k: int,
        dense_candidates: int,
        lexical_candidates: int,
        rrf_k: int,
        dense_weight: float,
        expanded_weight: float,
        raw_weight: float,
        rare_df_ratio: float = 0.02,
        rare_term_weight: float = 1.0,
        exact_keyword_weight: float = 0.35,
        max_distance: float | None = None,
    ) -> HybridRetrievalOutput:
        count = collection.count()
        raw_topic_query = " ".join(
            (raw_query or (search_queries[0] if search_queries else "")).strip().split()
        )
        if count == 0:
            return HybridRetrievalOutput(
                hits=[],
                raw_hits=0,
                duplicates_removed=0,
                filtered_by_distance=0,
                search_queries=search_queries,
                lexical_keywords=lexical_keywords,
                lexical_queries=[],
                rrf_k=rrf_k,
                raw_bm25_query=raw_topic_query,
            )
        if len(vectors) != len(search_queries):
            raise ValueError("查询向量数量与 search_queries 数量不一致")
        dense_n = min(max(dense_candidates, top_k), count)
        dense_result = collection.query(
            query_embeddings=vectors,
            n_results=dense_n,
            include=["distances", "metadatas"],
        )
        dense_ids = dense_result.get("ids") or []
        dense_distances = dense_result.get("distances") or []

        candidates: dict[str, dict[str, Any]] = {}

        def candidate(chunk_id: str) -> dict[str, Any]:
            return candidates.setdefault(
                chunk_id,
                {
                    "fused": 0.0,
                    "dense_channel_score": 0.0,
                    "dense_channel_rank": None,
                    "expanded_channel_rank": None,
                    "raw_channel_rank": None,
                    "dense_similarities": [],
                    "dense_ranks": [],
                    "lexical_scores": [],
                    "lexical_ranks": [],
                    "matched_keywords": set(),
                    "matched_rare_terms": set(),
                    "channels": set(),
                },
            )

        for query_index, (ids, distances) in enumerate(zip(dense_ids, dense_distances)):
            for rank, (chunk_id, distance) in enumerate(zip(ids, distances), start=1):
                chunk_id = str(chunk_id)
                if chunk_id not in self.chunks:
                    continue
                state = candidate(chunk_id)
                similarity = 1.0 - float(distance)
                # 第一阶段：仅在 Dense 通道内部聚合多条查询排名。
                state["dense_channel_score"] += 1.0 / (rrf_k + rank)
                state["dense_similarities"].append((float(similarity), query_index))
                state["dense_ranks"].append({"query_index": query_index, "rank": rank})
                state["channels"].add("dense")

        dense_channel = sorted(
            (
                (chunk_id, state["dense_channel_score"])
                for chunk_id, state in candidates.items()
                if state["dense_channel_score"] > 0
            ),
            key=lambda item: (-item[1], item[0]),
        )
        for rank, (chunk_id, _) in enumerate(dense_channel, start=1):
            candidates[chunk_id]["dense_channel_rank"] = rank

        # 两个独立精确通道：
        # 1) Expanded BM25：Router 联想关键词（带精确关键词权重）；
        # 2) Raw BM25：原始主题问题（确定性分词，保持纯 BM25）。
        expanded_query = " ".join(lexical_keywords).strip() or search_queries[0]
        lexical_queries = [expanded_query, raw_topic_query]
        for query_index, lexical_query in enumerate(lexical_queries):
            lexical_hits = self.bm25.search(
                lexical_query,
                keywords=tuple(lexical_keywords) if query_index == 0 else (),
                limit=lexical_candidates,
                rare_df_ratio=rare_df_ratio,
                rare_term_weight=rare_term_weight,
                exact_keyword_weight=exact_keyword_weight,
            )
            for rank, hit in enumerate(lexical_hits, start=1):
                state = candidate(hit.chunk_id)
                if query_index == 0:
                    state["expanded_channel_rank"] = rank
                else:
                    state["raw_channel_rank"] = rank
                state["lexical_scores"].append((hit.score, query_index))
                state["lexical_ranks"].append({"query_index": query_index, "rank": rank})
                state["matched_keywords"].update(hit.matched_keywords)
                state["matched_rare_terms"].update(hit.matched_rare_terms)
                state["channels"].add(
                    "bm25_expanded" if query_index == 0 else "bm25_raw"
                )

        ordered: list[dict[str, Any]] = []
        filtered = 0
        for chunk_id, state in candidates.items():
            dense_channel_rank = state["dense_channel_rank"]
            expanded_channel_rank = state["expanded_channel_rank"]
            raw_channel_rank = state["raw_channel_rank"]
            # 三通道直接加权：Dense / Expanded BM25 / Raw BM25。
            state["fused"] = (
                dense_weight / (rrf_k + dense_channel_rank)
                if dense_channel_rank is not None
                else 0.0
            ) + (
                expanded_weight / (rrf_k + expanded_channel_rank)
                if expanded_channel_rank is not None
                else 0.0
            ) + (
                raw_weight / (rrf_k + raw_channel_rank)
                if raw_channel_rank is not None
                else 0.0
            )
            dense_similarities = state["dense_similarities"]
            best_similarity = (
                max(item[0] for item in dense_similarities)
                if dense_similarities
                else None
            )
            # 距离阈值只过滤已有 dense 分数的候选；纯关键词召回不受影响。
            if (
                max_distance is not None
                and best_similarity is not None
                and (1.0 - best_similarity) > max_distance
            ):
                filtered += 1
                continue
            best_lexical = (
                max(item[0] for item in state["lexical_scores"])
                if state["lexical_scores"]
                else 0.0
            )
            hit = dict(self.chunks[chunk_id])
            hit.update(
                {
                    "score": round(state["fused"], 8),
                    "distance": round(1.0 - best_similarity, 8)
                    if best_similarity is not None
                    else None,
                    "dense_similarity": round(best_similarity, 8)
                    if best_similarity is not None
                    else None,
                    "lexical_score": round(best_lexical, 8),
                    "retrieval_score_type": "weighted_rrf",
                    "retrieval_channels": sorted(state["channels"]),
                    "matched_keywords": sorted(state["matched_keywords"]),
                    "matched_rare_terms": sorted(state["matched_rare_terms"]),
                    "dense_ranks": state["dense_ranks"],
                    "lexical_ranks": state["lexical_ranks"],
                    "dense_channel_rank": state["dense_channel_rank"],
                    "expanded_channel_rank": state["expanded_channel_rank"],
                    "raw_channel_rank": state["raw_channel_rank"],
                    "fusion_method": "three_channel_weighted_rrf",
                }
            )
            ordered.append(hit)
        ordered.sort(
            key=lambda hit: (
                -float(hit["score"]),
                -float(hit.get("dense_similarity") or -1.0),
                hit["chunk_id"],
            )
        )
        selected = ordered[:top_k]
        for rank, hit in enumerate(selected, start=1):
            hit["rank"] = rank
        return HybridRetrievalOutput(
            hits=selected,
            raw_hits=len(candidates),
            duplicates_removed=0,
            filtered_by_distance=filtered,
            search_queries=search_queries,
            lexical_keywords=lexical_keywords,
            lexical_queries=lexical_queries,
            rrf_k=rrf_k,
            raw_bm25_query=raw_topic_query,
        )

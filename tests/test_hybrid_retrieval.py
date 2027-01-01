from __future__ import annotations

import unittest

from rag_core.retrieval.hybrid import BM25Index, HybridRetriever, tokenize


class FakeCollection:
    def __init__(self, responses):
        self.responses = responses

    def count(self):
        return 3

    def query(self, **kwargs):
        return self.responses


class HybridRetrievalTests(unittest.TestCase):
    def setUp(self):
        self.chunks = {
            "target": {
                "chunk_id": "target",
                "text": "数据模型包括关系模型和物理模型，并展示字段配置。",
                "embedding_text": "Quick BI 数据建模\n数据模型 关系模型 物理模型 字段配置",
                "content_type": "image",
                "page_start": 64,
                "page_end": 64,
            },
            "noise1": {
                "chunk_id": "noise1",
                "text": "Quick BI 是企业的数据分析平台。",
                "embedding_text": "Quick BI 数据分析平台",
                "content_type": "text",
                "page_start": 8,
                "page_end": 8,
            },
            "noise2": {
                "chunk_id": "noise2",
                "text": "图表类型包括柱状图和折线图。",
                "embedding_text": "丰富的图表类型",
                "content_type": "text",
                "page_start": 71,
                "page_end": 71,
            },
        }

    def test_bm25_and_keyword_match_rank_target_first(self):
        index = BM25Index(self.chunks)
        hits = index.search(
            "Quick BI 数据模型有哪些类型 关系模型 物理模型",
            keywords=["数据模型", "关系模型", "物理模型"],
            limit=3,
        )
        self.assertEqual(hits[0].chunk_id, "target")
        self.assertIn("关系模型", hits[0].matched_keywords)
        self.assertIn("物理模型", hits[0].matched_keywords)

    def test_rrf_fuses_dense_and_lexical_channels(self):
        responses = {
            "ids": [["target", "noise1", "noise2"], ["target", "noise2", "noise1"]],
            "distances": [[0.2, 0.3, 0.4], [0.22, 0.4, 0.35]],
            "metadatas": [[{}, {}, {}], [{}, {}, {}]],
        }
        retriever = HybridRetriever(self.chunks)
        result = retriever.search(
            FakeCollection(responses),
            [[1.0, 0.0], [0.0, 1.0]],
            ["Quick BI 数据模型有哪些类型", "Quick BI 数据建模 关系模型 物理模型"],
            ["数据模型", "关系模型", "物理模型"],
            top_k=2,
            dense_candidates=3,
            lexical_candidates=3,
            rrf_k=60,
            dense_weight=1.0,
            expanded_weight=0.3,
            raw_weight=0.2,
        )
        self.assertEqual(result.hits[0]["chunk_id"], "target")
        self.assertIn("dense", result.hits[0]["retrieval_channels"])
        self.assertTrue(
            {"bm25_expanded", "bm25_raw"}
            & set(result.hits[0]["retrieval_channels"])
        )
        self.assertGreater(result.hits[0]["dense_similarity"], 0)
        self.assertGreater(result.hits[0]["lexical_score"], 0)
        self.assertEqual(len(result.search_queries), 2)
        self.assertEqual(len(result.search_queries), 2)
        self.assertEqual(len(result.lexical_queries), 2)

    def test_rare_term_boost_is_configurable_and_explainable(self):
        index = BM25Index(self.chunks)
        baseline = index.search(
            "数据模型 关系模型 物理模型",
            keywords=["关系模型", "物理模型"],
            limit=3,
            rare_df_ratio=0.5,
            rare_term_weight=0.0,
            exact_keyword_weight=0.0,
        )
        boosted = index.search(
            "数据模型 关系模型 物理模型",
            keywords=["关系模型", "物理模型"],
            limit=3,
            rare_df_ratio=0.5,
            rare_term_weight=1.0,
            exact_keyword_weight=0.0,
        )
        base_score = next(hit.score for hit in baseline if hit.chunk_id == "target")
        boosted_hit = next(hit for hit in boosted if hit.chunk_id == "target")
        self.assertGreater(boosted_hit.score, base_score)
        self.assertTrue(boosted_hit.matched_rare_terms)

    def test_unified_unit_ngrams_cover_mixed_script_compounds(self):
        tokens = tokenize("Quick BI 开放API支持哪些管理类别")
        self.assertIn("quick", tokens)
        self.assertIn("bi", tokens)
        self.assertIn("api", tokens)
        self.assertIn("quick|bi", tokens)
        self.assertIn("开放", tokens)
        self.assertIn("放|api", tokens)
        self.assertIn("开放|api", tokens)
        self.assertIn("api|支持", tokens)

        # 空格不影响组合；标点/换行是边界。
        self.assertEqual(tokenize("开放API"), tokenize("开放 API"))
        self.assertNotIn("开放|api", tokenize("开放，API"))
        self.assertNotIn("开放|api", tokenize("开放\nAPI"))
        self.assertIn("小|q", tokenize("智能小Q"))
        self.assertIn("第|2|步", tokenize("第2步"))
        self.assertIn("text-embedding-v4", tokenize("调用 text-embedding-v4。"))

    def test_mixed_script_title_phrase_outranks_scattered_terms(self):
        chunks = {
            "title": {
                "chunk_id": "title",
                "embedding_text": "开放API支持哪些管理类别",
            },
            "scattered": {
                "chunk_id": "scattered",
                "embedding_text": "开放平台可以接入多个系统，API 提供管理能力与类别说明。",
            },
        }
        hits = BM25Index(chunks).search("开放API支持哪些管理类别", limit=2)
        self.assertEqual(hits[0].chunk_id, "title")
        self.assertGreater(hits[0].score, hits[1].score)


if __name__ == "__main__":
    unittest.main()

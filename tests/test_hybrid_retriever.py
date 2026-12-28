"""Tests for HybridRetriever and Reciprocal Rank Fusion (RRF)."""

from __future__ import annotations

import unittest
from unittest.mock import MagicMock

from retrieval.hybrid_retriever import (
    HybridRetriever,
    HybridSearchConfig,
    reciprocal_rank_fusion,
)


class TestHybridRetriever(unittest.TestCase):
    """Verify RRF ranking, deduplication, metadata filtering, and result schema."""

    def test_reciprocal_rank_fusion_deduplicates_and_ranks(self) -> None:
        vec_hits = [
            {"chunk_id": "a", "rank": 1, "similarity": 0.92, "record": {"content_type": "concept", "source_pdf_pages": [1]}},
            {"chunk_id": "b", "rank": 2, "similarity": 0.85, "record": {"content_type": "code_example", "source_pdf_pages": [2]}},
        ]
        bm25_hits = [
            {"chunk_id": "b", "rank": 1, "bm25_score": 14.2, "record": {"content_type": "code_example", "source_pdf_pages": [2]}},
            {"chunk_id": "c", "rank": 2, "bm25_score": 9.1, "record": {"content_type": "syntax", "source_pdf_pages": [3]}},
        ]
        fused = reciprocal_rank_fusion(vec_hits, bm25_hits, rrf_k=60, final_top_k=5)
        self.assertEqual(len(fused), 3)
        # Chunk 'b' appears in both lists (rank 2 + rank 1) so it must rank #1.
        self.assertEqual(fused[0]["chunk_id"], "b")
        self.assertEqual(fused[0]["vector_rank"], 2)
        self.assertEqual(fused[0]["bm25_rank"], 1)
        expected_score = round((1 / 62) + (1 / 61), 6)
        self.assertAlmostEqual(fused[0]["fused_score"], expected_score, places=6)

    def test_hybrid_retriever_passes_filters_and_formats_traceability(self) -> None:
        mock_embedder = MagicMock()
        mock_embedder.embed_query.return_value = [0.1, 0.2, 0.3]

        mock_store = MagicMock()
        mock_store.query.return_value = [
            {
                "chunk_id": "con_1",
                "rank": 1,
                "similarity": 0.88,
                "record": {
                    "chunk_id": "con_1",
                    "content_type": "concept",
                    "normalized_content": "Collection explanation",
                    "raw_content": "Collection explanation",
                    "section_id": "sec_0081",
                    "section_title": "2. Collections",
                    "parent_section_id": "sec_0077",
                    "source_pdf_pages": [80],
                    "source_printed_pages": ["69"],
                    "source_block_references": ["p80:b4"],
                    "example_id": None,
                    "code_id": None,
                    "needs_manual_review": False,
                },
            }
        ]

        mock_bm25 = MagicMock()
        mock_bm25.search.return_value = [
            {
                "chunk_id": "con_1",
                "rank": 1,
                "bm25_score": 11.5,
                "record": mock_store.query.return_value[0]["record"],
            }
        ]

        retriever = HybridRetriever(
            vector_store=mock_store,
            keyword_search=mock_bm25,
            embedder=mock_embedder,
        )
        cfg = HybridSearchConfig(
            content_types=["concept"],
            section_ids=["sec_0081"],
            include_manual_review=False,
        )
        res = retriever.search("Explain collections", config=cfg, return_components=True)
        self.assertEqual(len(res["hybrid_results"]), 1)
        hit = res["hybrid_results"][0]
        self.assertEqual(hit["source_pdf_pages"], [80])
        self.assertEqual(hit["source_printed_pages"], ["69"])
        mock_store.query.assert_called_once()
        self.assertFalse(mock_store.query.call_args.kwargs["include_manual_review"])


if __name__ == "__main__":
    unittest.main()

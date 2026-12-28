"""Tests for retrieval evaluation metrics and dataset integrity."""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from unittest.mock import MagicMock

from evaluation.evaluate_retrieval import evaluate_retriever
from evaluation.metrics import (
    hit_rate_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)


class TestEvaluationMetrics(unittest.TestCase):
    """Verify Recall@K, Precision@K, HitRate@K, MRR, and curated dataset validity."""

    def test_metric_calculations(self) -> None:
        retrieved = ["d1", "d2", "d3", "d4", "d5"]
        relevant = ["d2", "d5", "d9"]
        self.assertAlmostEqual(recall_at_k(retrieved, relevant, 5), 2 / 3)
        self.assertAlmostEqual(precision_at_k(retrieved, relevant, 5), 2 / 5)
        self.assertEqual(hit_rate_at_k(retrieved, relevant, 5), 1.0)
        self.assertAlmostEqual(reciprocal_rank(retrieved, relevant), 0.5)
        self.assertEqual(hit_rate_at_k(["x", "y"], relevant, 5), 0.0)
        self.assertEqual(reciprocal_rank(["x", "y"], relevant), 0.0)

    def test_curated_questions_reference_real_kb_ids(self) -> None:
        q_path = Path("evaluation/tdl_retrieval_questions.json")
        questions = json.loads(q_path.read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(questions), 30)

        struct_path = Path("knowledge_base/metadata/document_structure.json")
        chunks_path = Path("knowledge_base/chunks/all_chunks.jsonl")
        if struct_path.exists() and chunks_path.exists():
            valid_secs = {
                s["section_id"]
                for s in json.loads(struct_path.read_text(encoding="utf-8"))["sections"]
            }
            valid_chunks = {
                json.loads(ln)["chunk_id"]
                for ln in chunks_path.read_text(encoding="utf-8").splitlines()
                if ln.strip()
            }
            for q in questions:
                for sid in q["expected_section_ids"]:
                    self.assertIn(sid, valid_secs, f"Unknown section_id {sid} in {q['question_id']}")
                for cid in q.get("expected_chunk_ids", []):
                    self.assertIn(cid, valid_chunks, f"Unknown chunk_id {cid} in {q['question_id']}")

    def test_evaluate_retriever_runner(self) -> None:
        mock_retriever = MagicMock()
        mock_retriever.search.return_value = {
            "query": "q",
            "vector_results": [{"chunk_id": "c1", "section_id": "s1"}],
            "bm25_results": [{"chunk_id": "c2", "section_id": "s2"}],
            "hybrid_results": [{"chunk_id": "c1", "section_id": "s1"}, {"chunk_id": "c2", "section_id": "s2"}],
        }
        questions = [
            {
                "question_id": "q1",
                "query": "test",
                "expected_section_ids": ["s1"],
                "expected_chunk_ids": ["c1"],
                "query_type": "conceptual",
            }
        ]
        report = evaluate_retriever(mock_retriever, questions)
        self.assertEqual(report["section_level_summary"]["hybrid"]["mrr"], 1.0)
        self.assertEqual(report["section_level_summary"]["bm25"]["mrr"], 0.0)


if __name__ == "__main__":
    unittest.main()

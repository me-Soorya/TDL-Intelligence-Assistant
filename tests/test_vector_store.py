"""Tests for persistent ChromaDB vector store."""

from __future__ import annotations

import gc
import json
import tempfile
import unittest
from pathlib import Path

from retrieval.vector_store import ChromaVectorStore


class TestChromaVectorStore(unittest.TestCase):
    """Verify persistence, deduplication via upsert, metadata filtering, and reset."""

    def test_persistence_upsert_dedup_filtering_and_reset(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
            tmp = Path(tmpdir)
            db_dir = tmp / "vector_db"
            chunks_path = tmp / "all_chunks.jsonl"
            sample_chunks = [
                {
                    "chunk_id": "con_00001",
                    "document_id": "tdl_ref",
                    "product_scope": "Tally.ERP 9",
                    "section_id": "sec_0010",
                    "section_title": "TDL Components",
                    "parent_section_id": "sec_0003",
                    "content_type": "concept",
                    "source_pdf_pages": [22],
                    "source_printed_pages": ["9"],
                    "source_block_references": ["p22:b1"],
                    "raw_content": "A Report uses a Form.",
                    "normalized_content": "A Report uses a Form.",
                    "needs_manual_review": False,
                },
                {
                    "chunk_id": "code_00001",
                    "document_id": "tdl_ref",
                    "product_scope": "Tally.ERP 9",
                    "section_id": "sec_0016",
                    "section_title": "Hello TDL",
                    "parent_section_id": "sec_0010",
                    "content_type": "code_example",
                    "source_pdf_pages": [25],
                    "source_printed_pages": ["12"],
                    "source_block_references": ["p25:b8"],
                    "code_id": "code_00001",
                    "example_id": "ex_00001",
                    "raw_content": "[Report : First TDL Report]\n   Form : First TDL Form",
                    "normalized_content": "[Report : First TDL Report]\n   Form : First TDL Form",
                    "needs_manual_review": True,
                },
            ]
            chunks_path.write_text(
                "\n".join(json.dumps(c) for c in sample_chunks) + "\n",
                encoding="utf-8",
            )

            store = ChromaVectorStore(
                db_dir=db_dir,
                collection_name="test_tdl_col",
                chunks_path=chunks_path,
            )
            store.upsert_chunks(sample_chunks, [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
            # Upserting same chunk_ids again must NOT create duplicates.
            store.upsert_chunks(sample_chunks, [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
            self.assertEqual(store.get_stats()["total_records"], 2)

            # Re-open PersistentClient from disk to verify persistence.
            store2 = ChromaVectorStore(
                db_dir=db_dir,
                collection_name="test_tdl_col",
                chunks_path=chunks_path,
            )
            self.assertEqual(store2.get_stats()["total_records"], 2)

            hits = store2.query([0.0, 0.99, 0.01], top_k=2)
            self.assertEqual(hits[0]["chunk_id"], "code_00001")
            self.assertEqual(hits[0]["record"]["source_pdf_pages"], [25])
            self.assertEqual(hits[0]["record"]["example_id"], "ex_00001")

            # Metadata filtering: exclude manual review and filter content_type
            filtered = store2.query(
                [0.5, 0.5, 0.0],
                top_k=5,
                content_types=["concept"],
                include_manual_review=False,
            )
            self.assertEqual([h["chunk_id"] for h in filtered], ["con_00001"])

            store2.reset_collection()
            self.assertEqual(store2.get_stats()["total_records"], 0)
            del store, store2
            gc.collect()


if __name__ == "__main__":
    unittest.main()

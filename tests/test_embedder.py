"""Tests for local Ollama embedding engine and resumable ingestion manifest."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ingestion.embedder import (
    EmbedderConfig,
    EmbeddingDimensionError,
    OllamaEmbedder,
    OllamaUnavailableError,
    load_and_validate_chunks,
    run_embedding_ingestion,
)


class TestOllamaEmbedder(unittest.TestCase):
    """Unit tests covering batching, dimension checks, prefixes, and failure recovery."""

    def test_document_and_query_prefixes_and_dimensions(self) -> None:
        captured_payloads: list[dict] = []

        def fake_http(url: str, payload=None, timeout: float = 15.0):
            if url.endswith("/api/tags"):
                return {"models": [{"name": "nomic-embed-text:latest", "digest": "abc123", "details": {"embedding_length": 4}}]}
            captured_payloads.append(payload)
            inputs = payload["input"]
            return {"embeddings": [[0.1, 0.2, 0.3, 0.4] for _ in inputs]}

        with patch("ingestion.embedder._http_json", side_effect=fake_http):
            embedder = OllamaEmbedder(EmbedderConfig(model="nomic-embed-text", batch_size=2))
            doc_vecs = embedder.embed_documents(["[Report : My Report]", "Form : My Form"])
            q_vec = embedder.embed_query("Find Report")

        self.assertEqual(len(doc_vecs), 2)
        self.assertEqual(len(doc_vecs[0]), 4)
        self.assertEqual(len(q_vec), 4)
        self.assertEqual(embedder.detected_dimension, 4)
        self.assertTrue(captured_payloads[0]["input"][0].startswith("search_document: "))
        self.assertTrue(captured_payloads[1]["input"][0].startswith("search_query: "))

    def test_dimension_mismatch_raises(self) -> None:
        def fake_http(url: str, payload=None, timeout: float = 15.0):
            if url.endswith("/api/tags"):
                return {"models": []}
            if len(payload["input"]) == 1 and "first" in payload["input"][0]:
                return {"embeddings": [[0.1, 0.2, 0.3]]}
            return {"embeddings": [[0.1, 0.2]]}

        with patch("ingestion.embedder._http_json", side_effect=fake_http):
            embedder = OllamaEmbedder(EmbedderConfig())
            embedder.embed_documents(["first"])
            with self.assertRaises(EmbeddingDimensionError):
                embedder.embed_documents(["second"])

    def test_resumable_batch_ingestion_and_oversized_flagging(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            chunks_path = tmp / "chunks.jsonl"
            manifest_path = tmp / "manifest.json"
            records = [
                {"chunk_id": "c1", "normalized_content": "First TDL chunk"},
                {"chunk_id": "c2", "normalized_content": "Second TDL chunk"},
                {"chunk_id": "c2", "normalized_content": "Duplicate ID ignored"},
                {"chunk_id": "c3", "normalized_content": "X" * 100},
            ]
            chunks_path.write_text(
                "\n".join(json.dumps(r) for r in records) + "\n",
                encoding="utf-8",
            )

            _, val = load_and_validate_chunks(chunks_path, max_input_length=50)
            self.assertEqual(val["total_valid_chunks"], 3)
            self.assertEqual(val["duplicate_chunk_ids"], ["c2"])
            self.assertEqual(len(val["oversized_chunks"]), 1)
            self.assertEqual(val["oversized_chunks"][0]["chunk_id"], "c3")

            stored: dict[str, list[float]] = {}

            def upsert_fn(batch, vecs):
                for item, v in zip(batch, vecs):
                    stored[item["chunk_id"]] = v

            call_count = {"n": 0}

            def flaky_http(url: str, payload=None, timeout: float = 15.0):
                if url.endswith("/api/tags"):
                    return {"models": [{"name": "nomic-embed-text:latest", "digest": "d1", "details": {}}]}
                call_count["n"] += 1
                # Fail on the 2nd batch during the first run
                if call_count["n"] == 2:
                    raise OllamaUnavailableError("Simulated connection drop")
                return {"embeddings": [[float(i), 1.0, 2.0] for i, _ in enumerate(payload["input"])]}

            cfg = EmbedderConfig(batch_size=2, retry_count=1, max_input_length=50)
            with patch("ingestion.embedder._http_json", side_effect=flaky_http):
                summary1 = run_embedding_ingestion(
                    chunks_path=chunks_path,
                    manifest_path=manifest_path,
                    upsert_batch_fn=upsert_fn,
                    existing_ids_fn=lambda: set(stored.keys()),
                    config=cfg,
                )
            self.assertEqual(summary1["status"], "partial")
            self.assertEqual(summary1["newly_embedded"], 2)
            self.assertEqual(summary1["failed_count"], 1)

            # Second run should resume and only embed c3, skipping c1 & c2
            def ok_http(url: str, payload=None, timeout: float = 15.0):
                if url.endswith("/api/tags"):
                    return {"models": [{"name": "nomic-embed-text:latest", "digest": "d1", "details": {}}]}
                return {"embeddings": [[9.0, 1.0, 2.0] for _ in payload["input"]]}

            with patch("ingestion.embedder._http_json", side_effect=ok_http):
                summary2 = run_embedding_ingestion(
                    chunks_path=chunks_path,
                    manifest_path=manifest_path,
                    upsert_batch_fn=upsert_fn,
                    existing_ids_fn=lambda: set(stored.keys()),
                    config=cfg,
                )
            self.assertEqual(summary2["status"], "success")
            self.assertEqual(summary2["skipped_existing"], 2)
            self.assertEqual(summary2["newly_embedded"], 1)
            self.assertEqual(summary2["failed_count"], 0)
            self.assertEqual(set(stored.keys()), {"c1", "c2", "c3"})


if __name__ == "__main__":
    unittest.main()

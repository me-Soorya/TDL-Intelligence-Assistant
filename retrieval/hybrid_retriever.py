"""Hybrid retrieval engine combining ChromaDB vector search and TDL-aware BM25 via RRF."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ingestion.embedder import EmbedderConfig, OllamaEmbedder
from retrieval.keyword_search import TDLKeywordSearch
from retrieval.vector_store import ChromaVectorStore


@dataclass
class HybridSearchConfig:
    """Configurable hybrid retrieval and Reciprocal Rank Fusion parameters."""

    vector_top_k: int = 20
    bm25_top_k: int = 20
    final_top_k: int = 10
    rrf_k: int = 60
    vector_weight: float = 1.0
    bm25_weight: float = 1.0
    content_types: list[str] | None = None
    section_ids: list[str] | None = None
    include_manual_review: bool = True


def reciprocal_rank_fusion(
    vector_hits: list[dict[str, Any]],
    bm25_hits: list[dict[str, Any]],
    *,
    rrf_k: int = 60,
    final_top_k: int = 10,
    vector_weight: float = 1.0,
    bm25_weight: float = 1.0,
) -> list[dict[str, Any]]:
    """Fuse vector and BM25 ranked lists using Reciprocal Rank Fusion (RRF).

    RRF_score(d) = sum(weight_i / (k + rank_i(d)))
    """
    fused: dict[str, dict[str, Any]] = {}

    for hit in vector_hits:
        cid = hit["chunk_id"]
        rank = int(hit["rank"])
        entry = fused.setdefault(
            cid,
            {
                "chunk_id": cid,
                "fused_score": 0.0,
                "vector_rank": None,
                "bm25_rank": None,
                "vector_similarity": None,
                "bm25_score": None,
                "record": hit["record"],
            },
        )
        entry["vector_rank"] = rank
        entry["vector_similarity"] = hit.get("similarity")
        entry["fused_score"] += vector_weight / (rrf_k + rank)

    for hit in bm25_hits:
        cid = hit["chunk_id"]
        rank = int(hit["rank"])
        entry = fused.setdefault(
            cid,
            {
                "chunk_id": cid,
                "fused_score": 0.0,
                "vector_rank": None,
                "bm25_rank": None,
                "vector_similarity": None,
                "bm25_score": None,
                "record": hit["record"],
            },
        )
        entry["bm25_rank"] = rank
        entry["bm25_score"] = hit.get("bm25_score")
        entry["fused_score"] += bm25_weight / (rrf_k + rank)

    ranked_entries = sorted(
        fused.values(),
        key=lambda e: (
            -e["fused_score"],
            e["vector_rank"] if e["vector_rank"] is not None else 10**6,
            e["bm25_rank"] if e["bm25_rank"] is not None else 10**6,
            e["chunk_id"],
        ),
    )

    results: list[dict[str, Any]] = []
    for final_rank, entry in enumerate(ranked_entries[:final_top_k], start=1):
        rec = entry["record"]
        results.append(
            {
                "chunk_id": entry["chunk_id"],
                "rank": final_rank,
                "fused_score": round(entry["fused_score"], 6),
                "vector_rank": entry["vector_rank"],
                "bm25_rank": entry["bm25_rank"],
                "vector_similarity": entry["vector_similarity"],
                "bm25_score": entry["bm25_score"],
                "content_type": rec.get("content_type"),
                "normalized_content": rec.get("normalized_content", ""),
                "raw_content": rec.get("raw_content", ""),
                "section_id": rec.get("section_id"),
                "section_title": rec.get("section_title"),
                "parent_section_id": rec.get("parent_section_id"),
                "source_pdf_pages": rec.get("source_pdf_pages", []),
                "source_printed_pages": rec.get("source_printed_pages", []),
                "source_block_references": rec.get("source_block_references", []),
                "example_id": rec.get("example_id"),
                "code_id": rec.get("code_id"),
                "needs_manual_review": bool(rec.get("needs_manual_review", False)),
            }
        )
    return results


def _format_single_method_results(
    hits: list[dict[str, Any]],
    *,
    method: str,
) -> list[dict[str, Any]]:
    """Format vector-only or bm25-only hits using the unified retrieval schema."""
    results: list[dict[str, Any]] = []
    for hit in hits:
        rec = hit["record"]
        results.append(
            {
                "chunk_id": hit["chunk_id"],
                "rank": hit["rank"],
                "fused_score": hit.get("similarity") if method == "vector" else hit.get("bm25_score"),
                "vector_rank": hit["rank"] if method == "vector" else None,
                "bm25_rank": hit["rank"] if method == "bm25" else None,
                "vector_similarity": hit.get("similarity") if method == "vector" else None,
                "bm25_score": hit.get("bm25_score") if method == "bm25" else None,
                "content_type": rec.get("content_type"),
                "normalized_content": rec.get("normalized_content", ""),
                "raw_content": rec.get("raw_content", ""),
                "section_id": rec.get("section_id"),
                "section_title": rec.get("section_title"),
                "parent_section_id": rec.get("parent_section_id"),
                "source_pdf_pages": rec.get("source_pdf_pages", []),
                "source_printed_pages": rec.get("source_printed_pages", []),
                "source_block_references": rec.get("source_block_references", []),
                "example_id": rec.get("example_id"),
                "code_id": rec.get("code_id"),
                "needs_manual_review": bool(rec.get("needs_manual_review", False)),
            }
        )
    return results


class HybridRetriever:
    """Combines local Ollama+ChromaDB semantic search and TDL-aware BM25 via RRF."""

    def __init__(
        self,
        *,
        vector_store: ChromaVectorStore | None = None,
        keyword_search: TDLKeywordSearch | None = None,
        embedder: OllamaEmbedder | None = None,
        default_config: HybridSearchConfig | None = None,
    ) -> None:
        self.vector_store = vector_store or ChromaVectorStore()
        self.keyword_search = keyword_search or TDLKeywordSearch()
        self.embedder = embedder or OllamaEmbedder(EmbedderConfig())
        self.default_config = default_config or HybridSearchConfig()

    def search_vector(
        self,
        query: str,
        *,
        config: HybridSearchConfig | None = None,
    ) -> list[dict[str, Any]]:
        cleaned = query.strip()
        if not cleaned:
            raise ValueError("Search query must not be empty.")
        cfg = config or self.default_config
        q_vec = self.embedder.embed_query(cleaned)
        hits = self.vector_store.query(
            q_vec,
            top_k=cfg.vector_top_k,
            content_types=cfg.content_types,
            section_ids=cfg.section_ids,
            include_manual_review=cfg.include_manual_review,
        )
        return _format_single_method_results(hits[: cfg.final_top_k], method="vector")

    def search_bm25(
        self,
        query: str,
        *,
        config: HybridSearchConfig | None = None,
    ) -> list[dict[str, Any]]:
        cleaned = query.strip()
        if not cleaned:
            raise ValueError("Search query must not be empty.")
        cfg = config or self.default_config
        hits = self.keyword_search.search(
            cleaned,
            top_k=cfg.bm25_top_k,
            content_types=cfg.content_types,
            section_ids=cfg.section_ids,
            include_manual_review=cfg.include_manual_review,
        )
        return _format_single_method_results(hits[: cfg.final_top_k], method="bm25")

    def search(
        self,
        query: str,
        *,
        config: HybridSearchConfig | None = None,
        return_components: bool = False,
    ) -> list[dict[str, Any]] | dict[str, Any]:
        """Run hybrid retrieval (vector + BM25 + RRF)."""
        cleaned = query.strip()
        if not cleaned:
            raise ValueError("Search query must not be empty.")
        cfg = config or self.default_config

        q_vec = self.embedder.embed_query(cleaned)
        vec_hits = self.vector_store.query(
            q_vec,
            top_k=cfg.vector_top_k,
            content_types=cfg.content_types,
            section_ids=cfg.section_ids,
            include_manual_review=cfg.include_manual_review,
        )
        bm25_hits = self.keyword_search.search(
            cleaned,
            top_k=cfg.bm25_top_k,
            content_types=cfg.content_types,
            section_ids=cfg.section_ids,
            include_manual_review=cfg.include_manual_review,
        )

        hybrid_hits = reciprocal_rank_fusion(
            vec_hits,
            bm25_hits,
            rrf_k=cfg.rrf_k,
            final_top_k=cfg.final_top_k,
            vector_weight=cfg.vector_weight,
            bm25_weight=cfg.bm25_weight,
        )

        if return_components:
            return {
                "query": cleaned,
                "vector_results": _format_single_method_results(
                    vec_hits[: cfg.final_top_k], method="vector"
                ),
                "bm25_results": _format_single_method_results(
                    bm25_hits[: cfg.final_top_k], method="bm25"
                ),
                "hybrid_results": hybrid_hits,
            }
        return hybrid_hits

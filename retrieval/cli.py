"""Terminal CLI for testing TIA Milestone 3 local hybrid retrieval."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from ingestion.embedder import (
    DEFAULT_CHUNKS_PATH,
    DEFAULT_MANIFEST_PATH,
    EmbedderConfig,
    OllamaUnavailableError,
    check_ollama_health,
    run_embedding_ingestion,
)
from retrieval.context_expander import ContextExpander, ExpansionConfig
from retrieval.hybrid_retriever import HybridRetriever, HybridSearchConfig
from retrieval.keyword_search import DEFAULT_BM25_DIR, TDLKeywordSearch
from retrieval.vector_store import DEFAULT_VECTOR_DB_DIR, ChromaVectorStore


def _print_hits(title: str, hits: list[dict[str, Any]], *, show_snippet: bool = True) -> None:
    print(f"\n=== {title} ({len(hits)}) ===")
    if not hits:
        print("  (no results)")
        return
    for h in hits:
        pages = h.get("source_pdf_pages", [])
        review_flag = " [MANUAL REVIEW]" if h.get("needs_manual_review") else ""
        score_parts = []
        if h.get("fused_score") is not None:
            score_parts.append(f"score={h['fused_score']}")
        if h.get("vector_rank") is not None:
            score_parts.append(f"vec_rank={h['vector_rank']}")
        if h.get("bm25_rank") is not None:
            score_parts.append(f"bm25_rank={h['bm25_rank']}")
        score_str = ", ".join(score_parts)
        print(
            f"  #{h['rank']} {h['chunk_id']} [{h.get('content_type')}] "
            f"sec={h.get('section_title')!r} pages={pages} ({score_str}){review_flag}"
        )
        if show_snippet:
            snippet = " ".join(str(h.get("normalized_content", "")).split())
            print(f"     {snippet[:160]}{'...' if len(snippet) > 160 else ''}")


def _cmd_search(args: argparse.Namespace) -> int:
    retriever = HybridRetriever()
    cfg = HybridSearchConfig(
        vector_top_k=args.vector_k,
        bm25_top_k=args.bm25_k,
        final_top_k=args.top_k,
        rrf_k=args.rrf_k,
        content_types=args.content_type,
        section_ids=args.section_id,
        include_manual_review=not args.exclude_manual_review,
    )
    try:
        comp = retriever.search(args.query, config=cfg, return_components=True)
    except OllamaUnavailableError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    assert isinstance(comp, dict)
    print(f"Query: {comp['query']}")
    _print_hits("Semantic Search Results (Vector / Ollama + ChromaDB)", comp["vector_results"])
    _print_hits("Keyword Search Results (TDL-aware BM25)", comp["bm25_results"])
    _print_hits("Final Hybrid Results (RRF)", comp["hybrid_results"])

    if args.expand:
        expander = ContextExpander()
        expanded = expander.expand(
            comp["hybrid_results"],
            config=ExpansionConfig(max_total_expanded=args.max_expanded),
        )
        print(f"\n=== Expanded Context ({len(expanded['expanded_context'])}) ===")
        for item in expanded["expanded_context"]:
            snippet = " ".join(str(item.get("normalized_content", "")).split())
            print(
                f"  + {item['chunk_id']} (from {item['expanded_from_chunk_id']} #{item['expanded_from_rank']}, "
                f"reason={item['expansion_reason']}) [{item['content_type']}] pages={item['source_pdf_pages']}"
            )
            print(f"     {snippet[:140]}{'...' if len(snippet) > 140 else ''}")
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    return _cmd_search(args)


def _cmd_stats(_: argparse.Namespace) -> int:
    store = ChromaVectorStore(db_dir=DEFAULT_VECTOR_DB_DIR)
    bm25 = TDLKeywordSearch(index_dir=DEFAULT_BM25_DIR)
    manifest: dict[str, Any] = {}
    if DEFAULT_MANIFEST_PATH.exists():
        manifest = json.loads(DEFAULT_MANIFEST_PATH.read_text(encoding="utf-8"))
    payload = {
        "vector_store": store.get_stats(),
        "bm25_index": bm25.get_stats(),
        "embedding_manifest": {
            "exists": DEFAULT_MANIFEST_PATH.exists(),
            "model": manifest.get("model"),
            "embedding_dimension": manifest.get("embedding_dimension"),
            "embedded_count": len(manifest.get("embedded_chunks", {})),
            "failed_count": len(manifest.get("failed_chunks", {})),
            "last_updated": manifest.get("last_updated"),
        },
    }
    print(json.dumps(payload, indent=2))
    return 0


def _cmd_health(_: argparse.Namespace) -> int:
    store = ChromaVectorStore(db_dir=DEFAULT_VECTOR_DB_DIR)
    bm25 = TDLKeywordSearch(index_dir=DEFAULT_BM25_DIR)
    try:
        ollama_info = check_ollama_health(EmbedderConfig())
    except OllamaUnavailableError as exc:
        ollama_info = {"reachable": False, "error": str(exc)}

    health = {
        "ollama": ollama_info,
        "vector_db_records": store.get_stats()["total_records"],
        "bm25_ready": bm25.load_index(),
        "chunks_file_exists": DEFAULT_CHUNKS_PATH.exists(),
    }
    print(json.dumps(health, indent=2))
    return 0 if ollama_info.get("reachable") else 1


def _cmd_rebuild_embeddings(args: argparse.Namespace) -> int:
    store = ChromaVectorStore(db_dir=DEFAULT_VECTOR_DB_DIR)
    if args.force:
        store.reset_collection()
    cfg = EmbedderConfig(batch_size=args.batch_size)
    summary = run_embedding_ingestion(
        chunks_path=DEFAULT_CHUNKS_PATH,
        manifest_path=DEFAULT_MANIFEST_PATH,
        upsert_batch_fn=store.upsert_chunks,
        existing_ids_fn=store.get_existing_ids,
        config=cfg,
        force_rebuild=args.force,
        progress_callback=lambda done, total, skipped: print(
            f"Embedded {done}/{total} pending chunks (skipped {skipped} existing)..."
        ),
    )
    print(json.dumps(summary, indent=2))
    return 0 if summary["status"] == "success" else 1


def _cmd_rebuild_lexical(_: argparse.Namespace) -> int:
    bm25 = TDLKeywordSearch(index_dir=DEFAULT_BM25_DIR)
    stats = bm25.build_from_jsonl(DEFAULT_CHUNKS_PATH, save=True)
    print(json.dumps(stats, indent=2))
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    if not DEFAULT_CHUNKS_PATH.exists():
        print(f"Error: {DEFAULT_CHUNKS_PATH} not found.", file=sys.stderr)
        return 1
    with DEFAULT_CHUNKS_PATH.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rec = json.loads(line)
                if rec.get("chunk_id") == args.chunk_id:
                    print(json.dumps(rec, indent=2, ensure_ascii=False))
                    return 0
    print(f"Chunk '{args.chunk_id}' not found.", file=sys.stderr)
    return 1


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="TIA Milestone 3 Hybrid Retrieval CLI.")
    sub = parser.add_subparsers(dest="command", required=True)

    for cmd_name in ("search", "compare"):
        p = sub.add_parser(cmd_name, help="Search using vector, BM25, and hybrid RRF.")
        p.add_argument("query", type=str)
        p.add_argument("--top-k", type=int, default=5)
        p.add_argument("--vector-k", type=int, default=20)
        p.add_argument("--bm25-k", type=int, default=20)
        p.add_argument("--rrf-k", type=int, default=60)
        p.add_argument("--content-type", action="append", default=None)
        p.add_argument("--section-id", action="append", default=None)
        p.add_argument("--exclude-manual-review", action="store_true")
        p.add_argument("--expand", action="store_true")
        p.add_argument("--max-expanded", type=int, default=6)

    sub.add_parser("stats", help="Show vector DB, BM25, and manifest statistics.")
    sub.add_parser("health", help="Check Ollama, ChromaDB, and BM25 readiness.")

    p_emb = sub.add_parser("rebuild-embeddings", help="Generate/update Ollama embeddings in ChromaDB.")
    p_emb.add_argument("--batch-size", type=int, default=32)
    p_emb.add_argument("--force", action="store_true")

    sub.add_parser("rebuild-lexical", help="Rebuild persisted TDL-aware BM25 index.")

    p_ins = sub.add_parser("inspect", help="Inspect a single chunk record by chunk_id.")
    p_ins.add_argument("chunk_id", type=str)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    handlers = {
        "search": _cmd_search,
        "compare": _cmd_compare,
        "stats": _cmd_stats,
        "health": _cmd_health,
        "rebuild-embeddings": _cmd_rebuild_embeddings,
        "rebuild-lexical": _cmd_rebuild_lexical,
        "inspect": _cmd_inspect,
    }
    return handlers[args.command](args)


if __name__ == "__main__":
    sys.exit(main())

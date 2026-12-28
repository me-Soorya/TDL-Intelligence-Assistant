"""Retrieval evaluation runner comparing Vector, BM25, and Hybrid (RRF) search."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from evaluation.metrics import aggregate_metrics, compute_query_metrics
from retrieval.hybrid_retriever import HybridRetriever, HybridSearchConfig

DEFAULT_QUESTIONS_PATH = Path("evaluation/tdl_retrieval_questions.json")
DEFAULT_REPORT_PATH = Path("evaluation/reports/retrieval_evaluation_report.json")


def _ordered_unique_sections(results: list[dict[str, Any]]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for r in results:
        sid = r.get("section_id")
        if sid and sid not in seen:
            seen.add(sid)
            ordered.append(sid)
    return ordered


def evaluate_retriever(
    retriever: HybridRetriever,
    questions: list[dict[str, Any]],
    *,
    config: HybridSearchConfig | None = None,
) -> dict[str, Any]:
    """Evaluate vector-only, bm25-only, and hybrid retrieval on curated questions."""
    cfg = config or HybridSearchConfig(vector_top_k=20, bm25_top_k=20, final_top_k=10, rrf_k=60)

    methods = ("vector", "bm25", "hybrid")
    section_scores: dict[str, list[dict[str, float]]] = {m: [] for m in methods}
    chunk_scores: dict[str, list[dict[str, float]]] = {m: [] for m in methods}
    by_query_type: dict[str, dict[str, list[dict[str, float]]]] = {}
    per_question_details: list[dict[str, Any]] = []

    for q in questions:
        qid = q["question_id"]
        query_text = q["query"]
        qtype = q.get("query_type", "general")
        expected_secs = q.get("expected_section_ids", [])
        expected_chunks = q.get("expected_chunk_ids", [])

        comp = retriever.search(query_text, config=cfg, return_components=True)
        assert isinstance(comp, dict)
        res_map = {
            "vector": comp["vector_results"],
            "bm25": comp["bm25_results"],
            "hybrid": comp["hybrid_results"],
        }

        q_detail: dict[str, Any] = {
            "question_id": qid,
            "query": query_text,
            "query_type": qtype,
            "expected_section_ids": expected_secs,
            "expected_chunk_ids": expected_chunks,
            "methods": {},
        }

        for m in methods:
            hits = res_map[m]
            ret_chunks = [h["chunk_id"] for h in hits]
            ret_secs = _ordered_unique_sections(hits)

            sec_m = compute_query_metrics(ret_secs, expected_secs)
            section_scores[m].append(sec_m)
            by_query_type.setdefault(qtype, {mm: [] for mm in methods})[m].append(sec_m)

            chk_m = (
                compute_query_metrics(ret_chunks, expected_chunks)
                if expected_chunks
                else None
            )
            if chk_m is not None:
                chunk_scores[m].append(chk_m)

            q_detail["methods"][m] = {
                "section_metrics": sec_m,
                "chunk_metrics": chk_m,
                "top5_chunks": ret_chunks[:5],
                "top5_sections": ret_secs[:5],
            }

        per_question_details.append(q_detail)

    summary_section = {m: aggregate_metrics(section_scores[m]) for m in methods}
    summary_chunk = {m: aggregate_metrics(chunk_scores[m]) for m in methods}
    summary_by_type = {
        qt: {m: aggregate_metrics(scores) for m, scores in m_dict.items()}
        for qt, m_dict in sorted(by_query_type.items())
    }

    return {
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "question_count": len(questions),
        "chunk_eval_question_count": len(chunk_scores["hybrid"]),
        "config": {
            "vector_top_k": cfg.vector_top_k,
            "bm25_top_k": cfg.bm25_top_k,
            "final_top_k": cfg.final_top_k,
            "rrf_k": cfg.rrf_k,
        },
        "section_level_summary": summary_section,
        "chunk_level_summary": summary_chunk,
        "by_query_type_section_summary": summary_by_type,
        "questions": per_question_details,
    }


def format_evaluation_summary(report: dict[str, Any]) -> str:
    lines = [
        f"Retrieval Evaluation ({report['question_count']} questions, "
        f"{report['chunk_eval_question_count']} with chunk ground truth)",
        "",
        "Section-Level Summary:",
        "  Method   | Recall@5 | Recall@10 | Prec@5 | Prec@10 | Hit@5  | MRR",
        "  ---------+----------+-----------+--------+---------+--------+-------",
    ]
    for m in ("vector", "bm25", "hybrid"):
        s = report["section_level_summary"][m]
        lines.append(
            f"  {m:8s} | {s['recall@5']:8.4f} | {s['recall@10']:9.4f} | "
            f"{s['precision@5']:6.4f} | {s['precision@10']:7.4f} | "
            f"{s['hit_rate@5']:6.4f} | {s['mrr']:.4f}"
        )

    lines.extend(
        [
            "",
            "Chunk-Level Summary:",
            "  Method   | Recall@5 | Recall@10 | Prec@5 | Prec@10 | Hit@5  | MRR",
            "  ---------+----------+-----------+--------+---------+--------+-------",
        ]
    )
    for m in ("vector", "bm25", "hybrid"):
        s = report["chunk_level_summary"][m]
        lines.append(
            f"  {m:8s} | {s['recall@5']:8.4f} | {s['recall@10']:9.4f} | "
            f"{s['precision@5']:6.4f} | {s['precision@10']:7.4f} | "
            f"{s['hit_rate@5']:6.4f} | {s['mrr']:.4f}"
        )

    lines.append("\nBy Query Type (Section-Level MRR / Hit@5):")
    for qtype, m_dict in report["by_query_type_section_summary"].items():
        v, b, h = m_dict["vector"], m_dict["bm25"], m_dict["hybrid"]
        lines.append(
            f"  {qtype:14s} | vector={v['mrr']:.3f} ({v['hit_rate@5']:.2f}) | "
            f"bm25={b['mrr']:.3f} ({b['hit_rate@5']:.2f}) | "
            f"hybrid={h['mrr']:.3f} ({h['hit_rate@5']:.2f})"
        )
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate TIA Milestone 3 retrieval quality.")
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument("--rrf-k", type=int, default=60)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if not args.questions.exists():
        print(f"Error: Questions file not found: {args.questions}", file=sys.stderr)
        return 1
    questions = json.loads(args.questions.read_text(encoding="utf-8"))
    retriever = HybridRetriever()
    report = evaluate_retriever(
        retriever,
        questions,
        config=HybridSearchConfig(rrf_k=args.rrf_k),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="\n") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)
        fh.write("\n")
    print(format_evaluation_summary(report))
    print(f"\nSaved evaluation report -> {args.output.as_posix()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

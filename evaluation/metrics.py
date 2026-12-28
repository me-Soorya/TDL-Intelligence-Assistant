"""Standard information retrieval metrics for TIA Milestone 3 evaluation."""

from __future__ import annotations

from typing import Sequence


def recall_at_k(
    retrieved_ids: Sequence[str],
    relevant_ids: Sequence[str],
    k: int,
) -> float:
    """Fraction of relevant items found in the top-k retrieved items."""
    rel_set = set(relevant_ids)
    if not rel_set or k <= 0:
        return 0.0
    top_k = set(retrieved_ids[:k])
    return len(top_k & rel_set) / len(rel_set)


def precision_at_k(
    retrieved_ids: Sequence[str],
    relevant_ids: Sequence[str],
    k: int,
) -> float:
    """Fraction of top-k retrieved items that are relevant."""
    if k <= 0:
        return 0.0
    top_k = list(retrieved_ids[:k])
    if not top_k:
        return 0.0
    rel_set = set(relevant_ids)
    hits = sum(1 for item in top_k if item in rel_set)
    return hits / len(top_k)


def hit_rate_at_k(
    retrieved_ids: Sequence[str],
    relevant_ids: Sequence[str],
    k: int,
) -> float:
    """1.0 if at least one relevant item appears in top-k, else 0.0."""
    if k <= 0 or not relevant_ids:
        return 0.0
    rel_set = set(relevant_ids)
    return 1.0 if any(item in rel_set for item in retrieved_ids[:k]) else 0.0


def reciprocal_rank(
    retrieved_ids: Sequence[str],
    relevant_ids: Sequence[str],
) -> float:
    """1 / rank of the first relevant item (1-based), or 0.0 if not found."""
    rel_set = set(relevant_ids)
    if not rel_set:
        return 0.0
    for idx, item in enumerate(retrieved_ids, start=1):
        if item in rel_set:
            return 1.0 / idx
    return 0.0


def compute_query_metrics(
    retrieved_ids: Sequence[str],
    relevant_ids: Sequence[str],
) -> dict[str, float]:
    """Compute Recall@5, Recall@10, Precision@5, Precision@10, HitRate@5, and RR."""
    return {
        "recall@5": recall_at_k(retrieved_ids, relevant_ids, 5),
        "recall@10": recall_at_k(retrieved_ids, relevant_ids, 10),
        "precision@5": precision_at_k(retrieved_ids, relevant_ids, 5),
        "precision@10": precision_at_k(retrieved_ids, relevant_ids, 10),
        "hit_rate@5": hit_rate_at_k(retrieved_ids, relevant_ids, 5),
        "mrr": reciprocal_rank(retrieved_ids, relevant_ids),
    }


def aggregate_metrics(per_query: Sequence[dict[str, float]]) -> dict[str, float]:
    """Average metric dictionaries across queries."""
    if not per_query:
        return {
            "recall@5": 0.0,
            "recall@10": 0.0,
            "precision@5": 0.0,
            "precision@10": 0.0,
            "hit_rate@5": 0.0,
            "mrr": 0.0,
        }
    keys = ("recall@5", "recall@10", "precision@5", "precision@10", "hit_rate@5", "mrr")
    n = len(per_query)
    return {k: round(sum(q[k] for q in per_query) / n, 4) for k in keys}

"""Context builder for formatting retrieved TDL chunks within LLM token budgets."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from llm.conversation import estimate_tokens


@dataclass
class ContextBuilderConfig:
    """Configurable context budgeting and formatting options."""

    token_budget: int = 2400
    max_chunks: int = 10
    document_label: str = "TDL Reference Manual (April 2017, Tally.ERP 9)"


@dataclass
class BuiltContext:
    """Result of assembling retrieved + expanded chunks for Qwen."""

    context_text: str
    included_chunks: list[dict[str, Any]] = field(default_factory=list)
    citations: list[dict[str, Any]] = field(default_factory=list)
    used_tokens: int = 0
    skipped_for_budget: int = 0
    duplicates_removed: int = 0

    @property
    def has_context(self) -> bool:
        return len(self.included_chunks) > 0


def _doc_label_for_chunk(chunk: dict[str, Any], default_label: str) -> str:
    doc_name = chunk.get("document_name")
    if not doc_name:
        return default_label
    edition = chunk.get("edition")
    scope = chunk.get("product_scope")
    details = [p for p in (edition, scope) if p]
    return f"{doc_name} ({', '.join(details)})" if details else str(doc_name)


def _format_chunk_block(chunk: dict[str, Any], index: int, doc_label: str) -> str:
    """Format one retrieved or expanded chunk with separated metadata and TDL code."""
    effective_label = _doc_label_for_chunk(chunk, doc_label)
    ctype = str(chunk.get("content_type") or "unknown")
    sec_title = str(chunk.get("section_title") or "Unknown Section")
    pdf_pages = chunk.get("source_pdf_pages") or []
    printed_pages = chunk.get("source_printed_pages") or []

    pdf_str = ", ".join(str(p) for p in pdf_pages) if pdf_pages else "N/A"
    printed_str = ", ".join(str(p) for p in printed_pages) if printed_pages else "N/A"
    is_expanded = bool(chunk.get("expanded_from_chunk_id"))
    role_tag = (
        f"Expanded Context ({chunk.get('expansion_reason')})"
        if is_expanded
        else f"Primary Match (rank {chunk.get('rank', index)})"
    )

    # Use raw_content for code examples so TDL symbols and indentation are never altered.
    if ctype == "code_example":
        body = str(chunk.get("raw_content") or chunk.get("normalized_content") or "").strip()
        explanation = str(chunk.get("associated_explanation") or "").strip()
        header = (
            f"### Context {index} [{role_tag}]\n"
            f"- Source Document: {effective_label}\n"
            f"- Section Title: {sec_title}\n"
            f"- PDF Page(s): {pdf_str} (Printed Page(s): {printed_str})\n"
            f"- Content Type: {ctype}\n"
        )
        parts = [header]
        if explanation:
            parts.append(f"Associated Explanation:\n{explanation}\n")
        parts.append(f"Relevant TDL Code:\n```tdl\n{body}\n```")
        return "\n".join(parts)

    body = str(chunk.get("normalized_content") or chunk.get("raw_content") or "").strip()
    return (
        f"### Context {index} [{role_tag}]\n"
        f"- Source Document: {effective_label}\n"
        f"- Section Title: {sec_title}\n"
        f"- PDF Page(s): {pdf_str} (Printed Page(s): {printed_str})\n"
        f"- Content Type: {ctype}\n"
        f"Retrieved Content:\n{body}"
    )


def _extract_citation(chunk: dict[str, Any], doc_label: str) -> dict[str, Any]:
    return {
        "chunk_id": chunk.get("chunk_id"),
        "document_name": _doc_label_for_chunk(chunk, doc_label),
        "section_id": chunk.get("section_id"),
        "section_title": chunk.get("section_title"),
        "source_pdf_pages": list(chunk.get("source_pdf_pages") or []),
        "source_printed_pages": list(chunk.get("source_printed_pages") or []),
        "content_type": chunk.get("content_type"),
        "needs_manual_review": bool(chunk.get("needs_manual_review", False)),
    }


def build_llm_context(
    primary_hits: list[dict[str, Any]],
    expanded_chunks: list[dict[str, Any]] | None = None,
    *,
    config: ContextBuilderConfig | None = None,
) -> BuiltContext:
    """Deduplicate, budget, and format retrieved + expanded chunks for Ollama."""
    cfg = config or ContextBuilderConfig()
    combined = list(primary_hits) + list(expanded_chunks or [])
    if not combined:
        return BuiltContext(context_text="", used_tokens=0)

    seen_ids: set[str] = set()
    seen_texts: set[str] = set()
    formatted_sections: list[str] = []
    included_chunks: list[dict[str, Any]] = []
    citations: list[dict[str, Any]] = []
    used_tokens = 0
    skipped_for_budget = 0
    duplicates_removed = 0

    for chunk in combined:
        cid = str(chunk.get("chunk_id") or "")
        raw_or_norm = str(
            chunk.get("normalized_content") or chunk.get("raw_content") or ""
        ).strip()
        if not raw_or_norm:
            continue

        text_sig = " ".join(raw_or_norm.split())
        if (cid and cid in seen_ids) or text_sig in seen_texts:
            duplicates_removed += 1
            continue

        if len(included_chunks) >= cfg.max_chunks:
            skipped_for_budget += 1
            continue

        block_str = _format_chunk_block(
            chunk, len(included_chunks) + 1, cfg.document_label
        )
        block_tokens = estimate_tokens(block_str)

        # Keep complete logical chunks/code examples intact; never slice mid-example.
        if included_chunks and (used_tokens + block_tokens > cfg.token_budget):
            skipped_for_budget += 1
            continue

        if cid:
            seen_ids.add(cid)
        seen_texts.add(text_sig)
        formatted_sections.append(block_str)
        included_chunks.append(chunk)
        citations.append(_extract_citation(chunk, cfg.document_label))
        used_tokens += block_tokens

    context_text = "\n\n".join(formatted_sections)
    return BuiltContext(
        context_text=context_text,
        included_chunks=included_chunks,
        citations=citations,
        used_tokens=used_tokens,
        skipped_for_budget=skipped_for_budget,
        duplicates_removed=duplicates_removed,
    )

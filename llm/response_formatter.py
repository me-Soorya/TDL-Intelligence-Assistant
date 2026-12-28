"""Citation and response formatting helpers for TIA Milestone 4."""

from __future__ import annotations

from typing import Any


def deduplicate_citations(citations: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Group and deduplicate citations by (section_title, source_pdf_pages)."""
    seen: set[tuple[str, tuple[int, ...]]] = set()
    unique: list[dict[str, Any]] = []
    for cit in citations:
        title = str(cit.get("section_title") or "Unknown Section")
        pages = tuple(int(p) for p in (cit.get("source_pdf_pages") or []))
        key = (title, pages)
        if key in seen:
            continue
        seen.add(key)
        unique.append(cit)
    return unique


def format_citations_block(
    citations: list[dict[str, Any]],
    *,
    has_context: bool = True,
) -> str:
    """Format verified manual references or an independent-suggestion notice."""
    unique = deduplicate_citations(citations)
    if not has_context or not unique:
        return (
            "\n\n---\n"
            "**Note:** Additional implementation suggestion — based on general TDL "
            "development knowledge; not directly verified against the retrieved April 2017 "
            "TDL Reference Manual passages."
        )

    lines = ["\n\n---\n**Documentation References:**"]
    for cit in unique:
        doc_name = cit.get("document_name") or "TDL Reference Manual (April 2017, Tally.ERP 9)"
        sec = cit.get("section_title") or "Unknown Section"
        pdf_pages = cit.get("source_pdf_pages") or []
        printed_pages = cit.get("source_printed_pages") or []
        pdf_str = ", ".join(str(p) for p in pdf_pages) if pdf_pages else "N/A"
        printed_part = (
            f", Printed p. {', '.join(str(p) for p in printed_pages)}"
            if printed_pages
            else ""
        )
        review_part = " [visual review flagged]" if cit.get("needs_manual_review") else ""
        lines.append(f"- [{doc_name}] {sec} — PDF p. {pdf_str}{printed_part}{review_part}")
    return "\n".join(lines)


def format_final_response(
    answer_text: str,
    citations: list[dict[str, Any]],
    *,
    has_context: bool = True,
    append_citations: bool = True,
) -> str:
    """Combine the LLM answer with verified documentation citations."""
    cleaned = answer_text.rstrip()
    if not append_citations:
        return cleaned
    return cleaned + format_citations_block(citations, has_context=has_context)

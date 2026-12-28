"""Semantic, section-aware TDL chunker for TIA Milestone 2.

Transforms extracted pages, document structure, and TDL code examples into
traceable semantic chunks across four categories:
  - concepts.jsonl
  - syntax.jsonl
  - code_examples.jsonl
  - references.jsonl
  - all_chunks.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ingestion.code_extractor import extract_code_examples
from ingestion.pua_normalizer import normalize_blocks_text
from ingestion.structure_parser import (
    DEFAULT_OUTPUT_STRUCTURE,
    find_section_for_position,
)

DEFAULT_INPUT_JSONL = Path("knowledge_base/raw/tdl_reference_pages.jsonl")
DEFAULT_STRUCTURE_JSON = DEFAULT_OUTPUT_STRUCTURE
DEFAULT_CHUNKS_DIR = Path("knowledge_base/chunks")

_TABLE_ROW_RE = re.compile(r"\S\s{3,}\S")
_TABLE_CAPTION_RE = re.compile(r"^\s*Table\s+\d+(?:\.\d+)*\b", re.IGNORECASE)
_SYNTAX_PROSE_RE = re.compile(
    r"^\s*(?:Syntax|Where,?|Parameter(?:s)?\s+specification|Return\s+Value|"
    r"Attribute\s*[-–—]|Function\s*[-–—]|Modifier(?:s)?\s*:)",
    re.IGNORECASE,
)


@dataclass
class ChunkerConfig:
    """Configurable chunking limits and behavior."""

    max_chunk_chars: int = 2500
    max_chunk_tokens: int = 625
    include_toc_as_reference: bool = True


def _estimate_tokens(text: str) -> int:
    """Deterministic local token estimate (~4 chars per token)."""
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def _is_margin_block(
    blk: dict[str, Any],
    page_height: float,
    repeated_margins: set[str],
) -> bool:
    y0, y1 = float(blk["bbox"][1]), float(blk["bbox"][3])
    if y1 <= page_height * 0.11 or y0 >= page_height * 0.89:
        return True
    txt = " ".join(str(blk.get("text", "")).split())
    max_sz = max((float(f.get("size", 0.0)) for f in blk.get("fonts", [])), default=0.0)
    if txt in repeated_margins and max_sz <= 9.5:
        return True
    return False


def _is_toc_page(page: dict[str, Any]) -> bool:
    text = str(page.get("extracted_text", ""))
    return sum(1 for ln in text.splitlines() if "...." in ln) >= 5


def _is_table_or_reference_block(
    blk: dict[str, Any],
    section_type: str | None,
    section_title: str,
) -> bool:
    text = str(blk.get("text", ""))
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        return False
    if _TABLE_CAPTION_RE.match(lines[0]):
        return True
    multi_col_lines = sum(1 for ln in lines if _TABLE_ROW_RE.search(ln))
    if len(lines) >= 2 and multi_col_lines >= 2:
        return True
    if len(lines) == 1 and multi_col_lines == 1 and len(lines[0].strip()) >= 15:
        return True
    if section_type == "appendix" and multi_col_lines >= 1:
        return True
    if "contents" in section_title.lower() and "...." in text:
        return True
    return False


def _classify_prose_category(
    blk: dict[str, Any],
    section_type: str | None,
    section_title: str,
    is_toc: bool,
) -> str:
    """Classify a non-code block into 'reference', 'syntax', or 'concept'."""
    if is_toc or _is_table_or_reference_block(blk, section_type, section_title):
        return "reference"
    text = str(blk.get("text", "")).strip()
    if _SYNTAX_PROSE_RE.match(text):
        return "syntax"
    if section_type == "syntax_reference" and any(
        kw in text.lower() for kw in ("syntax", "parameter", "where,", "attribute", "modifier")
    ):
        return "syntax"
    return "concept"


def _split_block_group_by_limits(
    block_items: list[dict[str, Any]],
    max_chars: int,
    max_tokens: int,
) -> list[list[dict[str, Any]]]:
    """Split a list of block items at block boundaries to respect size limits."""
    if not block_items:
        return []

    groups: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    current_chars = 0

    for item in block_items:
        item_len = len(item["text"])
        projected_chars = current_chars + (2 if current else 0) + item_len
        if current and (
            projected_chars > max_chars or _estimate_tokens("x" * projected_chars) > max_tokens
        ):
            groups.append(current)
            current = [item]
            current_chars = item_len
        else:
            current.append(item)
            current_chars = projected_chars

    if current:
        groups.append(current)

    return groups


def _make_chunk_record(
    *,
    chunk_id: str,
    doc_meta: dict[str, Any],
    section: dict[str, Any],
    content_type: str,
    pdf_pages: list[int],
    printed_pages: list[str],
    block_refs: list[str],
    raw_content: str,
    normalized_content: str,
    normalization_metadata: dict[str, Any],
    needs_manual_review: bool,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    record: dict[str, Any] = {
        "chunk_id": chunk_id,
        "document_id": doc_meta["document_id"],
        "document_name": doc_meta["document_name"],
        "edition": doc_meta["edition"],
        "product_scope": doc_meta["product_scope"],
        "section_id": section["section_id"],
        "section_title": section["section_title"],
        "parent_section_id": section.get("parent_section_id"),
        "hierarchy_level": section.get("hierarchy_level"),
        "content_type": content_type,
        "source_pdf_pages": pdf_pages,
        "source_printed_pages": printed_pages,
        "source_block_references": block_refs,
        "raw_content": raw_content,
        "normalized_content": normalized_content,
        "char_count": len(normalized_content),
        "word_count": len(normalized_content.split()),
        "estimated_tokens": _estimate_tokens(normalized_content),
        "normalization_metadata": normalization_metadata,
        "needs_manual_review": needs_manual_review,
    }
    if extra:
        record.update(extra)
    return record


def build_semantic_chunks(
    pages: list[dict[str, Any]],
    structure: dict[str, Any],
    code_items: list[dict[str, Any]] | None = None,
    config: ChunkerConfig | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Generate concept, syntax, code_example, and reference chunks with full traceability."""
    cfg = config or ChunkerConfig()
    if not pages:
        return {
            "concepts": [],
            "syntax": [],
            "code_examples": [],
            "references": [],
            "all_chunks": [],
        }

    first_page = pages[0]
    doc_meta = {
        "document_id": first_page.get("document_id", "tdl_reference_manual_2017_04"),
        "document_name": first_page.get("document_name", "TDL Reference Manual"),
        "edition": first_page.get("edition", "April 2017"),
        "product_scope": first_page.get("product_scope", "Tally.ERP 9"),
    }

    sections = structure.get("sections", [])
    sec_by_id = {s["section_id"]: s for s in sections}
    repeated_margins = set(structure.get("repeated_headers_footers", []))
    page_by_num = {int(p["pdf_page_number"]): p for p in pages}

    extracted_code = (
        code_items if code_items is not None else extract_code_examples(pages, structure)
    )

    # Map every code block reference ("pN:bM") to its extracted code item so prose
    # chunking never duplicates blocks already captured by code_extractor.
    code_ref_to_item: dict[str, dict[str, Any]] = {}
    for item in extracted_code:
        for ref in item.get("source_block_references", []):
            code_ref_to_item[ref] = item

    # Map last prose block before a code example to share example_id for joint RAG lookup.
    prose_runs: list[dict[str, Any]] = []
    current_run: dict[str, Any] | None = None

    def _flush_run() -> None:
        nonlocal current_run
        if current_run is not None and current_run["items"]:
            prose_runs.append(current_run)
        current_run = None

    for page in pages:
        pnum = int(page["pdf_page_number"])
        page_height = float(page.get("page_height") or 792.0)
        is_toc = _is_toc_page(page)
        if is_toc and not cfg.include_toc_as_reference:
            continue

        blocks = sorted(
            page.get("text_blocks", []),
            key=lambda b: (float(b["bbox"][1]), float(b["bbox"][0])),
        )
        for blk in blocks:
            if _is_margin_block(blk, page_height, repeated_margins):
                continue

            blk_text = str(blk.get("text", "")).strip()
            if not blk_text:
                continue

            blk_idx = int(blk["block_index"])
            ref = f"p{pnum}:b{blk_idx}"
            if ref in code_ref_to_item:
                # Attach shared example_id to the immediately preceding prose run.
                code_item = code_ref_to_item[ref]
                if (
                    current_run is not None
                    and code_item.get("code_type") != "syntax_template"
                    and current_run["section"]["section_id"] == code_item["section_id"]
                ):
                    current_run["linked_example_ids"].append(code_item["example_id"])
                _flush_run()
                continue

            y0 = float(blk["bbox"][1])
            sec = find_section_for_position(sections, pnum, blk_idx, y0)
            if sec is None:
                continue

            cat = _classify_prose_category(
                blk, sec.get("section_type"), sec.get("section_title", ""), is_toc
            )

            # Group contiguous blocks sharing the same section and semantic category.
            if (
                current_run is not None
                and current_run["section"]["section_id"] == sec["section_id"]
                and current_run["category"] == cat
            ):
                current_run["items"].append(
                    {
                        "pdf_page_number": pnum,
                        "printed_page_number": page.get("printed_page_number"),
                        "block_ref": ref,
                        "block": blk,
                        "text": blk_text,
                    }
                )
            else:
                _flush_run()
                current_run = {
                    "section": sec,
                    "category": cat,
                    "linked_example_ids": [],
                    "items": [
                        {
                            "pdf_page_number": pnum,
                            "printed_page_number": page.get("printed_page_number"),
                            "block_ref": ref,
                            "block": blk,
                            "text": blk_text,
                        }
                    ],
                }

    _flush_run()

    concepts: list[dict[str, Any]] = []
    syntax_chunks: list[dict[str, Any]] = []
    code_chunks: list[dict[str, Any]] = []
    references: list[dict[str, Any]] = []

    seq_counters: Counter[str] = Counter()

    # 1. Materialize prose/syntax/reference chunks respecting size limits.
    for run in prose_runs:
        sec = run["section"]
        cat = run["category"]
        split_groups = _split_block_group_by_limits(
            run["items"], cfg.max_chunk_chars, cfg.max_chunk_tokens
        )
        total_parts = len(split_groups)
        linked_ex = sorted(set(run["linked_example_ids"]))

        for part_idx, grp in enumerate(split_groups, start=1):
            seq_counters[cat] += 1
            prefix = {"concept": "con", "syntax": "syn", "reference": "ref"}[cat]
            chunk_id = f"{prefix}_{seq_counters[cat]:05d}"

            pdf_pages: list[int] = []
            printed_pages: list[str] = []
            block_refs: list[str] = []
            blocks_for_norm: list[dict[str, Any]] = []
            raw_parts: list[str] = []

            for item in grp:
                if item["pdf_page_number"] not in pdf_pages:
                    pdf_pages.append(item["pdf_page_number"])
                pr = item.get("printed_page_number")
                if pr is not None and str(pr) not in printed_pages:
                    printed_pages.append(str(pr))
                block_refs.append(item["block_ref"])
                blocks_for_norm.append(item["block"])
                raw_parts.append(item["text"])

            raw_text = "\n\n".join(raw_parts)
            norm_res = normalize_blocks_text(blocks_for_norm, raw_text_override=raw_text)
            substantive_page_warnings = {
                "no_extractable_text",
                "insufficient_text",
                "image_heavy_page",
                "possible_scanned_page",
                "image_with_low_text",
                "contains_replacement_chars",
                "page_extraction_failed",
            }
            needs_review = norm_res.has_unmapped_pua or any(
                bool(
                    set(page_by_num.get(p, {}).get("extraction_warnings", []))
                    & substantive_page_warnings
                )
                for p in pdf_pages
            )

            extra: dict[str, Any] = {}
            if total_parts > 1:
                extra["chunk_part"] = part_idx
                extra["total_parts"] = total_parts
            if linked_ex:
                extra["example_id"] = linked_ex[0]
                extra["related_example_ids"] = linked_ex

            rec = _make_chunk_record(
                chunk_id=chunk_id,
                doc_meta=doc_meta,
                section=sec,
                content_type=cat,
                pdf_pages=pdf_pages,
                printed_pages=printed_pages,
                block_refs=block_refs,
                raw_content=raw_text,
                normalized_content=norm_res.normalized_text,
                normalization_metadata=norm_res.to_metadata(),
                needs_manual_review=bool(needs_review),
                extra=extra,
            )
            if cat == "concept":
                concepts.append(rec)
            elif cat == "syntax":
                syntax_chunks.append(rec)
            else:
                references.append(rec)

    # 2. Materialize syntax_template items into syntax.jsonl and code examples into code_examples.jsonl.
    for item in extracted_code:
        sec = sec_by_id.get(item["section_id"], {
            "section_id": item["section_id"],
            "section_title": item["section_title"],
            "parent_section_id": item.get("parent_section_id"),
            "hierarchy_level": None,
        })
        is_syntax_tpl = item.get("code_type") == "syntax_template"
        content_type = "syntax" if is_syntax_tpl else "code_example"
        seq_counters[content_type] += 1
        prefix = "syn" if is_syntax_tpl else "code"
        chunk_id = (
            f"{prefix}_{seq_counters[content_type]:05d}"
            if is_syntax_tpl
            else item["code_id"]
        )

        extra = {
            "code_id": item["code_id"],
            "example_id": item["example_id"],
            "title": item["title"],
            "code_type": item["code_type"],
            "associated_explanation": item["associated_explanation"],
            "detection_confidence": item["detection_confidence"],
        }
        rec = _make_chunk_record(
            chunk_id=chunk_id,
            doc_meta=doc_meta,
            section=sec,
            content_type=content_type,
            pdf_pages=item["source_pdf_pages"],
            printed_pages=item["source_printed_pages"],
            block_refs=item["source_block_references"],
            raw_content=item["raw_code"],
            normalized_content=item["normalized_code"],
            normalization_metadata=item["normalization_metadata"],
            needs_manual_review=bool(item["needs_manual_review"]),
            extra=extra,
        )
        if is_syntax_tpl:
            syntax_chunks.append(rec)
        else:
            code_chunks.append(rec)

    all_chunks = concepts + syntax_chunks + code_chunks + references
    all_chunks.sort(
        key=lambda c: (
            c["source_pdf_pages"][0] if c["source_pdf_pages"] else 0,
            c["chunk_id"],
        )
    )

    return {
        "concepts": concepts,
        "syntax": syntax_chunks,
        "code_examples": code_chunks,
        "references": references,
        "all_chunks": all_chunks,
    }


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False))
            fh.write("\n")


def run_chunker(
    input_jsonl_path: Path = DEFAULT_INPUT_JSONL,
    structure_json_path: Path = DEFAULT_STRUCTURE_JSON,
    output_dir: Path = DEFAULT_CHUNKS_DIR,
    config: ChunkerConfig | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Load pages + structure, produce all semantic chunk JSONL files."""
    pages: list[dict[str, Any]] = []
    with input_jsonl_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                pages.append(json.loads(line))

    structure = json.loads(structure_json_path.read_text(encoding="utf-8"))
    bundles = build_semantic_chunks(pages, structure, config=config)

    _write_jsonl(output_dir / "concepts.jsonl", bundles["concepts"])
    _write_jsonl(output_dir / "syntax.jsonl", bundles["syntax"])
    _write_jsonl(output_dir / "code_examples.jsonl", bundles["code_examples"])
    _write_jsonl(output_dir / "references.jsonl", bundles["references"])
    _write_jsonl(output_dir / "all_chunks.jsonl", bundles["all_chunks"])
    return bundles


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build semantic TDL knowledge chunks from extracted manual JSONL."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_JSONL)
    parser.add_argument("--structure", type=Path, default=DEFAULT_STRUCTURE_JSON)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_CHUNKS_DIR)
    parser.add_argument("--max-chars", type=int, default=2500)
    parser.add_argument("--max-tokens", type=int, default=625)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if not args.input.exists() or not args.structure.exists():
        print("Error: Input JSONL or structure JSON not found.", file=sys.stderr)
        return 1
    cfg = ChunkerConfig(max_chunk_chars=args.max_chars, max_chunk_tokens=args.max_tokens)
    bundles = run_chunker(args.input, args.structure, args.output_dir, config=cfg)
    print(
        f"Chunks generated -> {args.output_dir.as_posix()} | "
        f"concepts={len(bundles['concepts'])}, "
        f"syntax={len(bundles['syntax'])}, "
        f"code_examples={len(bundles['code_examples'])}, "
        f"references={len(bundles['references'])}, "
        f"total={len(bundles['all_chunks'])}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

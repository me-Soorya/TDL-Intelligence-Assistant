"""TDL code and syntax extractor for TIA Milestone 2.

Identifies TDL definitions, syntax templates, complete examples, and inline
fragments using font metadata, indentation, and TDL grammar patterns while
preserving exact indentation, comments, special symbols, and source traceability.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from ingestion.pua_normalizer import normalize_blocks_text
from ingestion.structure_parser import (
    DEFAULT_OUTPUT_STRUCTURE,
    find_section_for_position,
)

DEFAULT_INPUT_JSONL = Path("knowledge_base/raw/tdl_reference_pages.jsonl")
DEFAULT_STRUCTURE_JSON = DEFAULT_OUTPUT_STRUCTURE
DEFAULT_OUTPUT_CODE_JSONL = Path("knowledge_base/chunks/code_examples.jsonl")

_TDL_DEF_HEADER_RE = re.compile(
    r"^\s*\[\s*(?:[#*!]*\s*)?"
    r"(?:Report|Form|Part|Line|Field|Collection|Function|System|Menu|Key|"
    r"Button|Border|Color|Style|Variable|Object|Table|Include|Default|Import|Resource)\s*:"
    r"[^\]]*\]",
    re.IGNORECASE,
)
_TDL_MODIFIED_HEADER_RE = re.compile(r"^\s*\[[#*!][A-Za-z_][^\]]*:[^\]]*\]")
_TDL_ATTRIBUTE_RE = re.compile(
    r"^\s*(?:[A-Za-z][A-Za-z0-9 _-]{0,35}|\d{1,4})\s*:\s*.+$"
)
_TDL_COMMENT_RE = re.compile(r"^\s*(?:;;|;|/\*|\*/)")
_TDL_SYMBOL_EXPR_RE = re.compile(r"(?:\$\$|\$@|@@|##|[@#$!]\w)")
_SYNTAX_PLACEHOLDER_RE = re.compile(r"<[A-Za-z][^>]{1,40}>")
_CONTINUATION_END_RE = re.compile(r"\+\s*(?:;.*)?$")
_PROSE_LABEL_RE = re.compile(
    r"^(?:Syntax|Example|Examples|Where,?|Note:?|Output:?|Figure\s+\d|Table\s+\d)\b",
    re.IGNORECASE,
)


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
    dot_lines = sum(1 for ln in text.splitlines() if "...." in ln)
    return dot_lines >= 5


def _block_monospace_ratio(blk: dict[str, Any]) -> float:
    total = 0
    mono = 0
    for ln in blk.get("lines", []):
        for sp in ln.get("spans", []):
            txt = str(sp.get("text", "")).strip()
            if not txt:
                continue
            total += len(txt)
            if sp.get("is_monospace"):
                mono += len(txt)
    return (mono / total) if total > 0 else 0.0


def _score_code_block(blk: dict[str, Any]) -> tuple[bool, float, dict[str, Any]]:
    """Evaluate whether a text block represents TDL code or syntax."""
    text = str(blk.get("text", ""))
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        return False, 0.0, {}

    mono_ratio = _block_monospace_ratio(blk)
    def_headers = sum(
        1
        for ln in lines
        if _TDL_DEF_HEADER_RE.match(ln) or _TDL_MODIFIED_HEADER_RE.match(ln)
    )
    attr_lines = sum(1 for ln in lines if _TDL_ATTRIBUTE_RE.match(ln))
    comment_lines = sum(1 for ln in lines if _TDL_COMMENT_RE.match(ln))
    symbol_hits = sum(1 for ln in lines if _TDL_SYMBOL_EXPR_RE.search(ln))
    placeholder_hits = sum(1 for ln in lines if _SYNTAX_PLACEHOLDER_RE.search(ln))
    continuation_hits = sum(1 for ln in lines if _CONTINUATION_END_RE.search(ln))

    # Reject obvious prose headings/captions/notes even if they contain a colon.
    joined = " ".join(ln.strip() for ln in lines)
    if mono_ratio < 0.25 and def_headers == 0 and _PROSE_LABEL_RE.match(joined):
        return False, 0.0, {}

    # Reject running prose paragraphs that happen to mention a single TDL symbol.
    avg_line_len = sum(len(ln.strip()) for ln in lines) / len(lines)
    if (
        mono_ratio < 0.30
        and def_headers == 0
        and comment_lines == 0
        and attr_lines == 0
        and avg_line_len > 75
    ):
        return False, 0.0, {}

    confidence = 0.0
    if mono_ratio >= 0.70:
        confidence += 0.55
    elif mono_ratio >= 0.35:
        confidence += 0.30

    if def_headers > 0:
        confidence += 0.35
    if attr_lines > 0:
        confidence += min(0.25, 0.12 * attr_lines)
    if comment_lines > 0:
        confidence += 0.20
    if symbol_hits > 0:
        confidence += 0.15
    if placeholder_hits > 0:
        confidence += 0.15
    if continuation_hits > 0:
        confidence += 0.15

    confidence = round(min(1.0, confidence), 3)
    is_code = (
        mono_ratio >= 0.65
        or def_headers >= 1
        or (confidence >= 0.55 and (attr_lines >= 1 or comment_lines >= 1))
    )

    signals = {
        "mono_ratio": round(mono_ratio, 3),
        "def_headers": def_headers,
        "attr_lines": attr_lines,
        "comment_lines": comment_lines,
        "symbol_hits": symbol_hits,
        "placeholder_hits": placeholder_hits,
        "continuation_hits": continuation_hits,
    }
    return is_code, confidence, signals


def _classify_code_type(
    raw_code: str,
    preceding_label: str | None,
    signals: dict[str, Any],
) -> str:
    """Classify into syntax_template, complete_example, individual_definition, or inline_fragment."""
    lines = [ln for ln in raw_code.splitlines() if ln.strip()]
    def_count = sum(
        1
        for ln in lines
        if _TDL_DEF_HEADER_RE.match(ln) or _TDL_MODIFIED_HEADER_RE.match(ln)
    )
    has_placeholder = bool(_SYNTAX_PLACEHOLDER_RE.search(raw_code))
    if (preceding_label and preceding_label.lower().startswith("syntax")) or (
        has_placeholder and def_count <= 1 and len(lines) <= 6
    ):
        return "syntax_template"

    if def_count >= 2 or (def_count >= 1 and len(lines) >= 4) or (
        len(lines) >= 4 and (signals.get("attr_lines", 0) >= 2 or signals.get("comment_lines", 0) >= 1)
    ):
        return "complete_example"

    if def_count == 1:
        return "individual_definition"

    return "inline_fragment"


def _derive_code_title(
    raw_code: str,
    preceding_label: str | None,
    section_title: str,
) -> str:
    """Pick a descriptive title from TDL definitions or surrounding section context."""
    for ln in raw_code.splitlines():
        stripped = ln.strip()
        if _TDL_DEF_HEADER_RE.match(stripped) or _TDL_MODIFIED_HEADER_RE.match(stripped):
            return stripped[:100]
    if preceding_label and preceding_label.lower().startswith("syntax"):
        return f"Syntax: {section_title}"
    return section_title


def _can_merge_blocks(
    prev_item: dict[str, Any],
    curr_item: dict[str, Any],
    page_height: float,
) -> bool:
    """Decide if two consecutive code blocks belong to the same logical example."""
    prev_page = prev_item["pdf_page_number"]
    curr_page = curr_item["pdf_page_number"]

    # Don't merge across different top-level/chapter/main sections unless continuing mid-example.
    if prev_item["section_id"] != curr_item["section_id"]:
        # Allow if same parent section and current block starts indented/continuation.
        curr_first = next((ln for ln in curr_item["raw_text"].splitlines() if ln.strip()), "")
        if not (
            prev_item["parent_section_id"] == curr_item["parent_section_id"]
            and (curr_first.startswith(" ") or _TDL_ATTRIBUTE_RE.match(curr_first))
        ):
            return False

    if curr_page == prev_page:
        # Must be consecutive (no intervening prose blocks) and vertically close.
        gap = float(curr_item["bbox"][1]) - float(prev_item["bbox"][3])
        return prev_item["had_intervening_prose"] is False and gap <= 32.0

    if curr_page == prev_page + 1:
        # Cross-page continuation: previous block was near bottom, current near top,
        # and no prose separated them.
        near_bottom = float(prev_item["bbox"][3]) >= page_height * 0.68
        near_top = float(curr_item["bbox"][1]) <= page_height * 0.25
        prev_ends_cont = bool(_CONTINUATION_END_RE.search(prev_item["raw_text"].rstrip()))
        curr_first = next((ln for ln in curr_item["raw_text"].splitlines() if ln.strip()), "")
        curr_looks_cont = (
            curr_first.startswith(" ")
            or bool(_TDL_ATTRIBUTE_RE.match(curr_first))
            or bool(_TDL_DEF_HEADER_RE.match(curr_first))
            or bool(_TDL_COMMENT_RE.match(curr_first))
        )
        return (
            not prev_item["had_intervening_prose"]
            and (prev_ends_cont or (near_bottom and near_top))
            and curr_looks_cont
        )

    return False


def extract_code_examples(
    pages: list[dict[str, Any]],
    structure: dict[str, Any],
) -> list[dict[str, Any]]:
    """Extract and group TDL code examples/templates across all manual pages."""
    sections = structure.get("sections", [])
    repeated_margins = set(structure.get("repeated_headers_footers", []))
    page_by_num = {int(p["pdf_page_number"]): p for p in pages}

    raw_code_items: list[dict[str, Any]] = []
    # Track prose immediately preceding a code block for associated_explanation.
    recent_prose: list[str] = []
    recent_label: str | None = None
    had_intervening_prose = False

    for page in pages:
        pnum = int(page["pdf_page_number"])
        if _is_toc_page(page):
            continue
        page_height = float(page.get("page_height") or 792.0)

        blocks = sorted(
            page.get("text_blocks", []),
            key=lambda b: (float(b["bbox"][1]), float(b["bbox"][0])),
        )
        for blk in blocks:
            if _is_margin_block(blk, page_height, repeated_margins):
                continue

            blk_text = str(blk.get("text", ""))
            if not blk_text.strip():
                continue

            blk_idx = int(blk["block_index"])
            y0 = float(blk["bbox"][1])
            sec = find_section_for_position(sections, pnum, blk_idx, y0)
            sec_id = sec["section_id"] if sec else "sec_0001"
            sec_title = sec["section_title"] if sec else "Document"
            parent_sec_id = sec["parent_section_id"] if sec else None

            is_code, conf, signals = _score_code_block(blk)
            if is_code:
                if raw_code_items:
                    raw_code_items[-1]["had_intervening_prose"] = had_intervening_prose

                # Capture preceding explanation (last 1-2 prose blocks, skipping bare "Example:").
                expl_parts = [
                    p for p in recent_prose[-2:]
                    if p.strip().lower() not in ("example:", "example", "syntax")
                ]
                raw_code_items.append(
                    {
                        "pdf_page_number": pnum,
                        "printed_page_number": page.get("printed_page_number"),
                        "page_height": page_height,
                        "block_index": blk_idx,
                        "block_ref": f"p{pnum}:b{blk_idx}",
                        "bbox": blk["bbox"],
                        "block": blk,
                        "raw_text": blk_text,
                        "section_id": sec_id,
                        "section_title": sec_title,
                        "parent_section_id": parent_sec_id,
                        "confidence": conf,
                        "signals": signals,
                        "preceding_label": recent_label,
                        "associated_explanation": "\n\n".join(expl_parts).strip(),
                        "had_intervening_prose": False,
                    }
                )
                had_intervening_prose = False
                recent_label = None
            else:
                stripped = " ".join(blk_text.split())
                if re.match(r"^(?:Syntax|Example:?|Examples:?)\b", stripped, re.IGNORECASE):
                    recent_label = stripped[:60]
                else:
                    # Only mark intervening prose if it's actual explanation, not a figure caption.
                    if not re.match(r"^(?:Figure|Table)\s+\d", stripped, re.IGNORECASE):
                        had_intervening_prose = True
                        recent_prose.append(blk_text.strip())
                        if len(recent_prose) > 4:
                            recent_prose = recent_prose[-4:]

    # Group consecutive code blocks into logical examples.
    grouped: list[list[dict[str, Any]]] = []
    for item in raw_code_items:
        if grouped and _can_merge_blocks(
            grouped[-1][-1], item, float(grouped[-1][-1]["page_height"])
        ):
            grouped[-1].append(item)
        else:
            grouped.append([item])

    results: list[dict[str, Any]] = []
    for idx, group in enumerate(grouped, start=1):
        code_id = f"code_{idx:05d}"
        example_id = f"ex_{idx:05d}"
        first_item = group[0]

        raw_parts: list[str] = []
        blocks_for_norm: list[dict[str, Any]] = []
        pdf_pages: list[int] = []
        printed_pages: list[str] = []
        block_refs: list[str] = []
        confidences: list[float] = []
        merged_signals: Counter[str] = Counter()

        base_left_x0 = min(
            float(g["block"].get("block_left_x0", g["bbox"][0])) for g in group
        )
        for g in group:
            blk = g["block"]
            blk_left = float(blk.get("block_left_x0", g["bbox"][0]))
            lines_meta = blk.get("lines", [])
            space_w = float(lines_meta[0].get("space_width", 6.0)) if lines_meta else 6.0
            space_w = max(space_w, 3.0)
            indent_px = blk_left - base_left_x0
            extra_spaces = round(indent_px / space_w) if indent_px > space_w * 0.75 else 0
            extra_spaces = max(0, min(40, extra_spaces))
            if extra_spaces > 0:
                pad = " " * extra_spaces
                padded_text = "\n".join(
                    (pad + ln) if ln.strip() else "" for ln in g["raw_text"].splitlines()
                )
            else:
                padded_text = g["raw_text"]
            raw_parts.append(padded_text)
            blocks_for_norm.append(blk)
            if g["pdf_page_number"] not in pdf_pages:
                pdf_pages.append(g["pdf_page_number"])
            pr = g.get("printed_page_number")
            if pr is not None and str(pr) not in printed_pages:
                printed_pages.append(str(pr))
            block_refs.append(g["block_ref"])
            confidences.append(g["confidence"])
            for k in ("def_headers", "attr_lines", "comment_lines", "symbol_hits", "placeholder_hits", "continuation_hits"):
                merged_signals[k] += int(g["signals"].get(k, 0))

        raw_code = "\n".join(raw_parts)
        norm_res = normalize_blocks_text(blocks_for_norm, raw_text_override=raw_code)
        # Re-apply cross-block indentation to normalized_text when blocks had extra_spaces.
        norm_lines_out: list[str] = []
        for g in group:
            blk = g["block"]
            blk_norm = normalize_blocks_text([blk]).normalized_text
            blk_left = float(blk.get("block_left_x0", g["bbox"][0]))
            lines_meta = blk.get("lines", [])
            space_w = float(lines_meta[0].get("space_width", 6.0)) if lines_meta else 6.0
            space_w = max(space_w, 3.0)
            indent_px = blk_left - base_left_x0
            extra_spaces = round(indent_px / space_w) if indent_px > space_w * 0.75 else 0
            extra_spaces = max(0, min(40, extra_spaces))
            if extra_spaces > 0:
                pad = " " * extra_spaces
                blk_norm = "\n".join(
                    (pad + ln) if ln.strip() else "" for ln in blk_norm.splitlines()
                )
            norm_lines_out.append(blk_norm)
        normalized_code = "\n".join(norm_lines_out)
        code_type = _classify_code_type(
            raw_code, first_item["preceding_label"], dict(merged_signals)
        )
        title = _derive_code_title(
            raw_code, first_item["preceding_label"], first_item["section_title"]
        )
        avg_conf = round(sum(confidences) / len(confidences), 3)
        substantive_page_warnings = {
            "no_extractable_text",
            "insufficient_text",
            "image_heavy_page",
            "possible_scanned_page",
            "image_with_low_text",
            "contains_replacement_chars",
            "page_extraction_failed",
        }
        needs_review = avg_conf < 0.65 or norm_res.has_unmapped_pua or any(
            bool(set(page_by_num.get(p, {}).get("extraction_warnings", [])) & substantive_page_warnings)
            for p in pdf_pages
        )

        results.append(
            {
                "code_id": code_id,
                "example_id": example_id,
                "parent_section_id": first_item["parent_section_id"],
                "section_id": first_item["section_id"],
                "section_title": first_item["section_title"],
                "title": title,
                "code_type": code_type,
                "source_pdf_pages": pdf_pages,
                "source_printed_pages": printed_pages,
                "source_block_references": block_refs,
                "raw_code": raw_code,
                "normalized_code": normalized_code,
                "associated_explanation": first_item["associated_explanation"],
                "detection_confidence": avg_conf,
                "normalization_metadata": norm_res.to_metadata(),
                "needs_manual_review": bool(needs_review),
            }
        )

    return results


def run_code_extractor(
    input_jsonl_path: Path = DEFAULT_INPUT_JSONL,
    structure_json_path: Path = DEFAULT_STRUCTURE_JSON,
    output_code_jsonl_path: Path = DEFAULT_OUTPUT_CODE_JSONL,
) -> list[dict[str, Any]]:
    """Load pages + structure, extract TDL code examples, and write JSONL."""
    pages: list[dict[str, Any]] = []
    with input_jsonl_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                pages.append(json.loads(line))

    structure = json.loads(structure_json_path.read_text(encoding="utf-8"))
    examples = extract_code_examples(pages, structure)

    output_code_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    with output_code_jsonl_path.open("w", encoding="utf-8", newline="\n") as fh:
        for ex in examples:
            fh.write(json.dumps(ex, ensure_ascii=False))
            fh.write("\n")
    return examples


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Extract TDL code examples and syntax templates from Milestone 1 JSONL."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_JSONL)
    parser.add_argument("--structure", type=Path, default=DEFAULT_STRUCTURE_JSON)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_CODE_JSONL)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if not args.input.exists() or not args.structure.exists():
        print("Error: Input JSONL or structure JSON not found.", file=sys.stderr)
        return 1
    examples = run_code_extractor(args.input, args.structure, args.output)
    by_type = Counter(e["code_type"] for e in examples)
    multi_page = sum(1 for e in examples if len(e["source_pdf_pages"]) > 1)
    print(
        f"Code extracted: {len(examples)} items "
        f"(types={dict(by_type)}, multi_page={multi_page}) -> {args.output.as_posix()}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

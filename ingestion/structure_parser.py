"""Document hierarchy and section boundary parser for TIA Milestone 2.

Combines table-of-contents guidance, line-level font sizes/styles, numbering
patterns, header/footer filtering, and cross-page continuity to build
`knowledge_base/metadata/document_structure.json`.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_INPUT_JSONL = Path("knowledge_base/raw/tdl_reference_pages.jsonl")
DEFAULT_OUTPUT_STRUCTURE = Path("knowledge_base/metadata/document_structure.json")

_TOC_DOTS_RE = re.compile(r"^(.+?)\s*\.{4,}\s*([ivxlcdm]+|\d+)\s*$", re.IGNORECASE)
_SECTION_DIVIDER_RE = re.compile(r"^Section\s+[IVX]+\b", re.IGNORECASE)
_APPENDIX_RE = re.compile(r"^Appendix\b", re.IGNORECASE)
_NUMBERED_SUBSECTION_RE = re.compile(r"^\d+(?:\.\d+)+\s+[A-Za-z]")
_NUMBERED_HEADING_RE = re.compile(r"^\d+\.\s+[A-Za-z‘'\"\[]")
_CAPTION_RE = re.compile(r"^(?:Figure|Table|Fig\.?)\s+\d+(?:\.\d+)*\b", re.IGNORECASE)

_IGNORED_BOLD_LABELS = {
    "syntax",
    "example",
    "example:",
    "examples",
    "examples:",
    "where",
    "where,",
    "where:",
    "note",
    "note:",
    "notes",
    "notes:",
    "output",
    "output:",
    "result",
    "result:",
    "learning outcome",
    "contents",
    "disclaimer",
}


@dataclass
class HeadingCandidate:
    pdf_page_number: int
    printed_page_number: str | None
    block_index: int
    y0: float
    title: str
    hierarchy_level: int
    font_size: float
    is_bold: bool
    source_signal: str


def _normalize_title_key(text: str) -> str:
    """Normalize heading/TOC titles for fuzzy cross-matching."""
    cleaned = re.sub(r"^\d+(?:\.\d+)*\.?\s*", "", text.strip())
    cleaned = re.sub(r"[\s\W_]+", " ", cleaned.lower()).strip()
    return cleaned


def detect_repeated_headers_footers(
    pages: list[dict[str, Any]],
    header_ratio: float = 0.11,
    footer_ratio: float = 0.89,
) -> set[str]:
    """Identify repeated running header/footer strings across pages."""
    margin_counts: Counter[str] = Counter()
    for page in pages:
        h = float(page.get("page_height") or 792.0)
        seen_on_page: set[str] = set()
        for blk in page.get("text_blocks", []):
            y0, y1 = float(blk["bbox"][1]), float(blk["bbox"][3])
            if y1 <= h * header_ratio or y0 >= h * footer_ratio:
                txt = " ".join(str(blk.get("text", "")).split())
                if txt and not txt.isdigit():
                    seen_on_page.add(txt)
        for txt in seen_on_page:
            margin_counts[txt] += 1

    return {txt for txt, count in margin_counts.items() if count >= 3}


def extract_toc_entries(pages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Parse Table of Contents entries as a structural guide (not sole truth)."""
    toc_entries: list[dict[str, Any]] = []
    in_toc = False

    for page in pages:
        pnum = int(page["pdf_page_number"])
        text = str(page.get("extracted_text", ""))
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        if not lines:
            continue

        if any(ln.lower() == "contents" for ln in lines[:4]):
            in_toc = True
        elif in_toc:
            # Stop once we reach a non-TOC page (no dot-leader TOC lines).
            dot_lines = sum(1 for ln in lines if "...." in ln)
            if dot_lines == 0:
                break

        if not in_toc:
            continue

        for ln in lines:
            if ln.lower() == "contents":
                continue
            m = _TOC_DOTS_RE.match(ln)
            if m:
                title = m.group(1).strip()
                target_printed = m.group(2).strip()
                if title and len(title) > 1:
                    toc_entries.append(
                        {
                            "title": title,
                            "normalized_key": _normalize_title_key(title),
                            "toc_printed_page": target_printed,
                            "toc_pdf_page": pnum,
                        }
                    )

    return toc_entries


def _is_margin_line(
    line: dict[str, Any],
    page_height: float,
    repeated_margins: set[str],
    max_size: float = 0.0,
    header_ratio: float = 0.11,
    footer_ratio: float = 0.89,
) -> bool:
    y0, y1 = float(line["bbox"][1]), float(line["bbox"][3])
    if y1 <= page_height * header_ratio or y0 >= page_height * footer_ratio:
        return True
    txt = " ".join(str(line.get("text", "")).split())
    # Only filter repeated header/footer text when it uses small margin-tier font;
    # never suppress large chapter headings (e.g., 20pt "TDL Components") that share
    # the same title as running headers on subsequent pages.
    if txt in repeated_margins and max_size <= 9.5:
        return True
    return False


def _line_font_stats(line: dict[str, Any]) -> tuple[float, bool, bool]:
    """Return (max_font_size, all_or_dominant_bold, has_monospace) for a line."""
    spans = [sp for sp in line.get("spans", []) if str(sp.get("text", "")).strip()]
    if not spans:
        return 0.0, False, False
    max_size = max(float(sp.get("size", 0.0)) for sp in spans)
    bold_chars = sum(len(sp["text"].strip()) for sp in spans if sp.get("is_bold"))
    total_chars = sum(len(sp["text"].strip()) for sp in spans)
    is_bold = total_chars > 0 and (bold_chars / total_chars) >= 0.7
    has_mono = any(sp.get("is_monospace") for sp in spans)
    return round(max_size, 2), is_bold, has_mono


def _classify_heading_line(
    txt: str,
    max_size: float,
    is_bold: bool,
    has_mono: bool,
    y0: float,
    page_height: float,
    toc_keys: set[str],
) -> tuple[int, str] | None:
    """Determine (hierarchy_level, source_signal) or None if line is not a heading."""
    if not txt or has_mono:
        return None
    lower = txt.lower().strip()
    if lower in _IGNORED_BOLD_LABELS:
        return None
    if _CAPTION_RE.match(txt):
        return None
    # Reject bare punctuation, page numbers, or long prose sentences.
    if len(txt) > 130 or txt.isdigit():
        return None

    # Level 1: Section dividers (24pt) or Appendix (20pt Appendix) or Front Matter
    if max_size >= 22.0 and is_bold:
        return 1, "font_24pt_section_divider"
    if max_size >= 19.0 and is_bold and _APPENDIX_RE.match(txt):
        return 1, "font_20pt_appendix"
    if max_size >= 15.0 and is_bold and lower in ("preface", "contents"):
        return 1, "front_matter_heading"

    # Level 2: Chapters (20pt bold, typically near top of page)
    if max_size >= 19.0 and is_bold:
        return 2, "font_20pt_chapter"

    # Level 3: Main headings (16pt bold, or 14-18.9pt bold)
    if 14.5 <= max_size < 19.0 and is_bold:
        return 3, "font_16pt_main_heading"

    # Level 4: Subheadings / numbered subsections
    if not is_bold:
        return None
    if txt.endswith((".", ",", ";")) and not _NUMBERED_SUBSECTION_RE.match(txt):
        return None
    if "[" in txt and "]" in txt and ":" in txt:
        # Avoid classifying TDL definition headers as prose headings.
        return None

    norm_key = _normalize_title_key(txt)
    if 11.5 <= max_size < 14.5:
        if len(txt) <= 100 and not txt.endswith(":"):
            return 4, "font_12pt_subheading"
    elif 10.5 <= max_size < 11.5:
        if _NUMBERED_SUBSECTION_RE.match(txt) and len(txt) <= 100:
            return 4, "numbered_subsection_bold"
        if norm_key and norm_key in toc_keys and len(txt) <= 100:
            return 4, "toc_matched_bold_subheading"
        if (
            re.match(r"^(?:Attribute|Function)\s*[-–—]\s+\S+", txt, re.IGNORECASE)
            and len(txt) <= 90
        ):
            return 4, "reference_item_bold_subheading"

    # Suppress unused warning on y0/page_height while keeping signature clean for future rules.
    _ = (y0, page_height)
    return None


def infer_section_type(title: str, parent_type: str | None = None) -> str | None:
    """Infer section_type only when clearly supported by the heading or parent."""
    lower = title.lower()
    if "appendix" in lower:
        return "appendix"
    if any(k in lower for k in ("what’s new", "what's new", "enhancement", "section ii", "section iii")):
        return "enhancement"
    if any(k in lower for k in ("troubleshoot", "debug", "error", "validation")):
        return "troubleshooting"
    if any(k in lower for k in ("preface", "contents", "introduction", "overview", "capabilities", "at a glance")):
        return "introduction"
    if any(k in lower for k in ("example", "program", "customisation", "customization", "writing ")):
        return "code_examples"
    if any(
        k in lower
        for k in (
            "syntax",
            "attribute",
            "function",
            "collection",
            "symbol",
            "prefix",
            "dimension",
            "formatting",
            "variable",
            "button",
            "key",
            "action",
            "method",
            "modifier",
            "udf",
        )
    ):
        return "syntax_reference"
    if parent_type in ("enhancement", "appendix", "introduction"):
        return parent_type
    return "concept"


def _collect_headings(
    pages: list[dict[str, Any]],
    toc_entries: list[dict[str, Any]],
    repeated_margins: set[str],
) -> list[HeadingCandidate]:
    """Scan all pages for heading candidates, merging wrapped multi-line titles."""
    toc_keys = {entry["normalized_key"] for entry in toc_entries if entry["normalized_key"]}
    candidates: list[HeadingCandidate] = []

    in_toc_pages = False
    for page in pages:
        pnum = int(page["pdf_page_number"])
        printed = page.get("printed_page_number")
        page_height = float(page.get("page_height") or 792.0)

        # Skip TOC listing pages themselves for body heading extraction (except "Contents").
        raw_lines = [ln.strip() for ln in str(page.get("extracted_text", "")).splitlines() if ln.strip()]
        if any(ln.lower() == "contents" for ln in raw_lines[:4]):
            in_toc_pages = True
        elif in_toc_pages:
            dot_lines = sum(1 for ln in raw_lines if "...." in ln)
            if dot_lines == 0:
                in_toc_pages = False

        page_candidates: list[HeadingCandidate] = []
        for blk in page.get("text_blocks", []):
            blk_idx = int(blk["block_index"])
            for ln in blk.get("lines", []):
                max_size, is_bold, has_mono = _line_font_stats(ln)
                if _is_margin_line(ln, page_height, repeated_margins, max_size=max_size):
                    continue
                txt = " ".join(str(ln.get("text", "")).split())
                if not txt:
                    continue
                if in_toc_pages and txt.lower() != "contents":
                    continue
                classified = _classify_heading_line(
                    txt=txt,
                    max_size=max_size,
                    is_bold=is_bold,
                    has_mono=has_mono,
                    y0=float(ln["bbox"][1]),
                    page_height=page_height,
                    toc_keys=toc_keys,
                )
                if classified is None:
                    continue
                level, signal = classified
                page_candidates.append(
                    HeadingCandidate(
                        pdf_page_number=pnum,
                        printed_page_number=printed,
                        block_index=blk_idx,
                        y0=float(ln["bbox"][1]),
                        title=txt,
                        hierarchy_level=level,
                        font_size=max_size,
                        is_bold=is_bold,
                        source_signal=signal,
                    )
                )

        # Merge wrapped multi-line headings of the same level & vertical proximity.
        merged: list[HeadingCandidate] = []
        last_y0: float = 0.0
        for cand in page_candidates:
            max_gap = max(45.0, cand.font_size * 2.5)
            if (
                merged
                and merged[-1].hierarchy_level == cand.hierarchy_level
                and abs(cand.font_size - merged[-1].font_size) <= 1.0
                and 0.0 <= (cand.y0 - last_y0) <= max_gap
                and not _NUMBERED_HEADING_RE.match(cand.title)
                and not _NUMBERED_SUBSECTION_RE.match(cand.title)
            ):
                sep = " — " if _SECTION_DIVIDER_RE.match(merged[-1].title) and " — " not in merged[-1].title else " "
                merged[-1].title = f"{merged[-1].title}{sep}{cand.title}"
            else:
                merged.append(cand)
            last_y0 = cand.y0

        candidates.extend(merged)

    return candidates


def build_document_structure(pages: list[dict[str, Any]]) -> dict[str, Any]:
    """Build the full hierarchical document structure from Milestone 1 JSONL pages."""
    if not pages:
        return {
            "document_id": "unknown",
            "document_name": "unknown",
            "edition": "unknown",
            "product_scope": "Tally.ERP 9",
            "total_pdf_pages": 0,
            "toc_entries_detected": 0,
            "sections": [],
        }

    first = pages[0]
    total_pages = max(int(p["pdf_page_number"]) for p in pages)
    page_by_num = {int(p["pdf_page_number"]): p for p in pages}

    repeated_margins = detect_repeated_headers_footers(pages)
    toc_entries = extract_toc_entries(pages)
    toc_by_key = {e["normalized_key"]: e for e in toc_entries if e["normalized_key"]}
    headings = _collect_headings(pages, toc_entries, repeated_margins)

    # Ensure page 1 (cover/front matter) is covered if first heading starts after page 1.
    sections: list[dict[str, Any]] = []
    if not headings or headings[0].pdf_page_number > 1:
        end_front = (headings[0].pdf_page_number - 1) if headings else total_pages
        if end_front >= 1:
            sections.append(
                {
                    "section_id": "sec_0001",
                    "section_title": "Front Matter / Cover & Disclaimer",
                    "parent_section_id": None,
                    "hierarchy_level": 1,
                    "start_pdf_page": 1,
                    "end_pdf_page": end_front,
                    "printed_page_start": page_by_num[1].get("printed_page_number") if 1 in page_by_num else None,
                    "printed_page_end": page_by_num[end_front].get("printed_page_number") if end_front in page_by_num else None,
                    "anchor_block_index": 0,
                    "anchor_y0": 0.0,
                    "product_scope": first.get("product_scope", "Tally.ERP 9"),
                    "section_type": "introduction",
                    "toc_matched": False,
                    "detection_signal": "front_matter_fallback",
                    "children_ids": [],
                }
            )

    # Build tree stack: list of active section dicts at each hierarchy level.
    stack: list[dict[str, Any]] = []
    seq = len(sections)

    for idx, heading in enumerate(headings):
        seq += 1
        sec_id = f"sec_{seq:04d}"

        while stack and stack[-1]["hierarchy_level"] >= heading.hierarchy_level:
            stack.pop()

        parent = stack[-1] if stack else None
        parent_id = parent["section_id"] if parent else None
        parent_type = parent["section_type"] if parent else None

        # Initial end_pdf_page extends to the page before the next heading of <= level
        # (will be tightened/validated right after loop).
        norm_key = _normalize_title_key(heading.title)
        toc_match = toc_by_key.get(norm_key)

        node: dict[str, Any] = {
            "section_id": sec_id,
            "section_title": heading.title,
            "parent_section_id": parent_id,
            "hierarchy_level": heading.hierarchy_level,
            "start_pdf_page": heading.pdf_page_number,
            "end_pdf_page": total_pages,
            "printed_page_start": heading.printed_page_number,
            "printed_page_end": None,
            "anchor_block_index": heading.block_index,
            "anchor_y0": round(heading.y0, 2),
            "product_scope": first.get("product_scope", "Tally.ERP 9"),
            "section_type": infer_section_type(heading.title, parent_type),
            "toc_matched": toc_match is not None,
            "detection_signal": heading.source_signal,
            "children_ids": [],
        }
        if parent is not None:
            parent["children_ids"].append(sec_id)

        sections.append(node)
        stack.append(node)

    # Resolve exact end_pdf_page for every section based on the next section of <= level.
    for i, sec in enumerate(sections):
        if sec.get("detection_signal") == "front_matter_fallback":
            continue
        lvl = sec["hierarchy_level"]
        end_page = total_pages
        for j in range(i + 1, len(sections)):
            nxt = sections[j]
            if nxt["hierarchy_level"] <= lvl:
                if nxt["start_pdf_page"] > sec["start_pdf_page"]:
                    end_page = nxt["start_pdf_page"] - 1
                else:
                    # Same-page sibling heading: this section ends on the same page.
                    end_page = sec["start_pdf_page"]
                break
        sec["end_pdf_page"] = max(sec["start_pdf_page"], end_page)
        end_rec = page_by_num.get(sec["end_pdf_page"])
        sec["printed_page_end"] = end_rec.get("printed_page_number") if end_rec else None

    return {
        "document_id": first.get("document_id", "tdl_reference_manual_2017_04"),
        "document_name": first.get("document_name", "TDL Reference Manual"),
        "edition": first.get("edition", "April 2017"),
        "product_scope": first.get("product_scope", "Tally.ERP 9"),
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_pdf_pages": total_pages,
        "toc_entries_detected": len(toc_entries),
        "repeated_headers_footers": sorted(repeated_margins),
        "section_count": len(sections),
        "sections": sections,
    }


def find_section_for_position(
    sections: list[dict[str, Any]],
    pdf_page_number: int,
    block_index: int = 0,
    y0: float = 0.0,
) -> dict[str, Any] | None:
    """Return the deepest matching section covering (pdf_page_number, block_index, y0)."""
    candidates: list[dict[str, Any]] = []
    for sec in sections:
        start_p = int(sec["start_pdf_page"])
        end_p = int(sec["end_pdf_page"])
        if not (start_p <= pdf_page_number <= end_p):
            continue
        if pdf_page_number == start_p:
            # Must be at or after the heading's vertical position on its start page.
            anchor_y = float(sec.get("anchor_y0", 0.0))
            anchor_blk = int(sec.get("anchor_block_index", 0))
            if y0 + 2.0 < anchor_y and block_index < anchor_blk:
                continue
        candidates.append(sec)

    if not candidates:
        return sections[0] if sections else None

    # Prefer deepest hierarchy_level, then latest starting section on that page.
    candidates.sort(
        key=lambda s: (
            int(s["hierarchy_level"]),
            int(s["start_pdf_page"]),
            float(s.get("anchor_y0", 0.0)),
            int(s.get("anchor_block_index", 0)),
        )
    )
    return candidates[-1]


def run_structure_parser(
    input_jsonl_path: Path = DEFAULT_INPUT_JSONL,
    output_json_path: Path = DEFAULT_OUTPUT_STRUCTURE,
) -> dict[str, Any]:
    """Load extracted pages, compute structure, and write document_structure.json."""
    pages: list[dict[str, Any]] = []
    with input_jsonl_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                pages.append(json.loads(line))

    structure = build_document_structure(pages)
    output_json_path.parent.mkdir(parents=True, exist_ok=True)
    with output_json_path.open("w", encoding="utf-8", newline="\n") as fh:
        json.dump(structure, fh, indent=2, ensure_ascii=False)
        fh.write("\n")
    return structure


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Detect hierarchical sections in extracted TDL Reference Manual JSONL."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT_JSONL,
        help=f"Input JSONL path (default: {DEFAULT_INPUT_JSONL.as_posix()})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_STRUCTURE,
        help=f"Output structure JSON path (default: {DEFAULT_OUTPUT_STRUCTURE.as_posix()})",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if not args.input.exists():
        print(f"Error: Input JSONL not found: {args.input}", file=sys.stderr)
        return 1
    structure = run_structure_parser(args.input, args.output)
    by_level = Counter(s["hierarchy_level"] for s in structure["sections"])
    toc_matched = sum(1 for s in structure["sections"] if s.get("toc_matched"))
    print(
        f"Structure parsed: {structure['section_count']} sections "
        f"(levels={dict(sorted(by_level.items()))}, toc_matched={toc_matched}, "
        f"toc_entries={structure['toc_entries_detected']}) -> {args.output.as_posix()}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

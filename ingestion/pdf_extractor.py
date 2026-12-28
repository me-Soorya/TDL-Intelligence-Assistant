"""PyMuPDF-based local PDF extractor for TIA (TDL Reference Manual, Tally.ERP 9).

Extracts page-level text, geometry, font metadata, image coverage, and quality
flags without altering TDL syntax characters or running automatic OCR.
"""

from __future__ import annotations

import argparse
import difflib
import json
import re
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pymupdf

from ingestion.reporting import (
    build_extraction_report,
    format_report_summary,
    make_error_record,
    write_extraction_report,
)

EXTRACTOR_VERSION = "1.0.0"

DEFAULT_INPUT_PDF = Path("document/source/TDL_Reference_Manual_April_2017.pdf")
DEFAULT_OUTPUT_JSONL = Path("knowledge_base/raw/tdl_reference_pages.jsonl")
DEFAULT_REPORT_JSON = Path("knowledge_base/metadata/tdl_reference_extraction_report.json")

# Common monospace font name fragments used alongside PyMuPDF font bitflags.
_MONO_FONT_HINTS = (
    "courier",
    "consolas",
    "mono",
    "lucida console",
    "menlo",
    "monaco",
    "dejavu sans mono",
    "liberation mono",
    "inconsolata",
    "fira code",
)
_BOLD_FONT_HINTS = ("bold", "black", "heavy", "semibold", "demibold", "demi", "-bd")
_ITALIC_FONT_HINTS = ("italic", "oblique", "-it")

# Strict patterns for printed page number detection inside header/footer margins.
_PAGE_LABEL_RE = re.compile(
    r"^\s*page\s+(\d{1,4})(?:\s+of\s+\d{1,4})?\s*$", re.IGNORECASE
)
_DECORATED_NUMBER_RE = re.compile(r"^\s*[-–—\[\(]\s*(\d{1,4})\s*[-–—\]\)]\s*$")
_PLAIN_NUMBER_RE = re.compile(r"^\s*(\d{1,4})\s*$")
# Strict lowercase Roman numeral validation up to 49 (typical manual front matter).
_ROMAN_LOWER_RE = re.compile(
    r"^\s*(x{0,4}(?:ix|iv|v?i{0,3}))\s*$"
)
_SEPARATOR_SPLIT_RE = re.compile(r"\s*[|•]\s*|\t+")
_TDL_DEF_HEADER_RE = re.compile(
    r"^\s*\[\s*(?:Report|Form|Part|Line|Field|Collection|Function|System|Menu|Key|"
    r"Button|Border|Color|Style|Variable|Object|Table|Include|Default)\s*:",
    re.IGNORECASE,
)


@dataclass
class ExtractionConfig:
    """Configurable extraction parameters and quality thresholds."""

    document_id: str = "tdl_reference_manual_2017_04"
    document_name: str = "TDL Reference Manual"
    edition: str = "April 2017"
    product_scope: str = "Tally.ERP 9"
    min_chars_threshold: int = 50
    min_words_threshold: int = 10
    image_coverage_threshold: float = 0.25
    large_image_threshold: float = 0.15
    max_indent_spaces: int = 60
    max_inline_gap_spaces: int = 16
    order_divergence_ratio_threshold: float = 0.08
    header_margin_ratio: float = 0.12
    footer_margin_ratio: float = 0.88
    password: str | None = None
    page_range: tuple[int, int] | None = None


def _build_text_flags() -> int:
    """Return PyMuPDF extraction flags that preserve whitespace and avoid dehyphenation.

    Dehyphenation is intentionally disabled so trailing hyphens in TDL code or
    identifiers are never silently removed.
    """
    return pymupdf.TEXT_PRESERVE_WHITESPACE | pymupdf.TEXT_MEDIABOX_CLIP


def _round_bbox(bbox: tuple[float, float, float, float] | list[float]) -> list[float]:
    return [round(float(coord), 2) for coord in bbox]


def _font_properties(font_name: str, flags: int) -> dict[str, bool]:
    """Decode PyMuPDF span font flags supplemented by font-name heuristics."""
    lower_name = font_name.lower()
    is_italic = bool(flags & 2) or any(hint in lower_name for hint in _ITALIC_FONT_HINTS)
    is_monospace = bool(flags & 8) or any(
        hint in lower_name for hint in _MONO_FONT_HINTS
    )
    is_bold = bool(flags & 16) or any(hint in lower_name for hint in _BOLD_FONT_HINTS)
    return {
        "is_bold": is_bold,
        "is_italic": is_italic,
        "is_monospace": is_monospace,
    }


def _color_int_to_hex(color: Any) -> str | None:
    """Convert PyMuPDF integer RGB color to '#rrggbb' hex string."""
    if isinstance(color, int):
        return f"#{color & 0xFFFFFF:06x}"
    return None


def _estimate_space_width(spans: list[dict[str, Any]], fallback_size: float = 10.0) -> float:
    """Estimate single-space advance width in PDF points for a line's spans."""
    char_widths: list[float] = []
    sizes: list[float] = []
    has_mono = False

    for span in spans:
        text = span.get("text", "")
        size = float(span.get("size", fallback_size)) or fallback_size
        sizes.append(size)
        if span.get("is_monospace"):
            has_mono = True
        stripped = text.strip()
        width = float(span["bbox"][2]) - float(span["bbox"][0])
        if len(stripped) >= 2 and width > 0:
            # Estimate average character width when text has no huge internal padding.
            char_widths.append(width / len(text))

    avg_size = sum(sizes) / len(sizes) if sizes else fallback_size
    if has_mono and char_widths:
        estimate = sorted(char_widths)[len(char_widths) // 2]
    elif has_mono:
        estimate = avg_size * 0.58
    elif char_widths:
        median_cw = sorted(char_widths)[len(char_widths) // 2]
        # Spaces in proportional fonts are typically narrower than average glyph width.
        estimate = median_cw * 0.55
    else:
        estimate = avg_size * 0.28

    lower_bound = max(avg_size * 0.22, 1.5)
    upper_bound = max(avg_size * 0.75, 4.0)
    return max(lower_bound, min(estimate, upper_bound))


def _reconstruct_line_text(
    spans: list[dict[str, Any]],
    space_width: float,
    max_inline_gap_spaces: int,
) -> tuple[str, str]:
    """Assemble a line's spans preserving literal characters and horizontal gaps.

    Returns (reconstructed_text, raw_concatenated_text).
    """
    ordered_spans = sorted(spans, key=lambda s: (float(s["bbox"][0]), float(s["bbox"][1])))
    raw_parts: list[str] = []
    reconstructed_parts: list[str] = []
    prev_x1: float | None = None
    prev_ends_ws = True

    for span in ordered_spans:
        span_text = str(span.get("text", ""))
        if span_text == "":
            continue
        raw_parts.append(span_text)

        span_x0 = float(span["bbox"][0])
        span_x1 = float(span["bbox"][2])
        curr_starts_ws = span_text[0].isspace()

        if prev_x1 is not None and not prev_ends_ws and not curr_starts_ws:
            gap = span_x0 - prev_x1
            if gap > space_width * 0.70:
                gap_spaces = max(1, min(max_inline_gap_spaces, round(gap / space_width)))
                reconstructed_parts.append(" " * gap_spaces)

        reconstructed_parts.append(span_text)
        prev_x1 = max(prev_x1, span_x1) if prev_x1 is not None else span_x1
        prev_ends_ws = span_text[-1].isspace()

    return "".join(reconstructed_parts), "".join(raw_parts)


def _compute_leading_spaces(text: str) -> int:
    return len(text) - len(text.lstrip(" "))


def _looks_centered_single_line(
    block_bbox: list[float],
    line_count: int,
    page_width: float,
    ref_left_x0: float,
) -> bool:
    """Detect centered titles/headings so they are not falsely indented as code."""
    if line_count != 1 or page_width <= 0:
        return False
    x0, _, x1, _ = block_bbox
    block_center = (x0 + x1) / 2.0
    page_center = page_width / 2.0
    return (
        abs(block_center - page_center) <= page_width * 0.04
        and (x0 - ref_left_x0) >= 30.0
        and x1 < page_width * 0.90
    )


def _extract_text_blocks_and_images(
    page: pymupdf.Page,
    config: ExtractionConfig,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int, float]:
    """Extract structured text blocks, image blocks, image count, and coverage ratio."""
    page_rect = page.rect
    page_width = float(page_rect.width)
    page_height = float(page_rect.height)
    dict_flags = _build_text_flags() | pymupdf.TEXT_PRESERVE_IMAGES
    page_dict = page.get_text("dict", flags=dict_flags, sort=False)

    text_blocks: list[dict[str, Any]] = []
    image_blocks: list[dict[str, Any]] = []
    image_rects: list[tuple[float, float, float, float]] = []

    raw_blocks = page_dict.get("blocks", [])
    block_index = 0
    for raw_block in raw_blocks:
        block_type = raw_block.get("type")
        bbox = _round_bbox(raw_block.get("bbox", [0.0, 0.0, 0.0, 0.0]))

        if block_type == 1:
            # Image block captured by PyMuPDF layout dictionary.
            x0 = max(float(page_rect.x0), float(bbox[0]))
            y0 = max(float(page_rect.y0), float(bbox[1]))
            x1 = min(float(page_rect.x1), float(bbox[2]))
            y1 = min(float(page_rect.y1), float(bbox[3]))
            area_ratio = 0.0
            if page_width > 0 and page_height > 0 and x1 > x0 and y1 > y0:
                area_ratio = ((x1 - x0) * (y1 - y0)) / (page_width * page_height)
                image_rects.append((x0, y0, x1, y1))

            image_blocks.append(
                {
                    "bbox": bbox,
                    "pixel_width": raw_block.get("width"),
                    "pixel_height": raw_block.get("height"),
                    "ext": raw_block.get("ext"),
                    "area_ratio": round(area_ratio, 4),
                }
            )
            continue

        if block_type != 0:
            continue

        parsed_lines: list[dict[str, Any]] = []
        block_fonts: set[tuple[str, float, bool, bool, bool]] = set()

        for raw_line in raw_block.get("lines", []):
            raw_spans = raw_line.get("spans", [])
            line_spans: list[dict[str, Any]] = []
            for raw_span in raw_spans:
                font_name = str(raw_span.get("font", ""))
                font_flags = int(raw_span.get("flags", 0))
                font_props = _font_properties(font_name, font_flags)
                font_size = round(float(raw_span.get("size", 0.0)), 2)
                span_text = str(raw_span.get("text", ""))

                span_record: dict[str, Any] = {
                    "text": span_text,
                    "bbox": _round_bbox(raw_span.get("bbox", [0.0, 0.0, 0.0, 0.0])),
                    "font": font_name,
                    "size": font_size,
                    "flags": font_flags,
                    "is_bold": font_props["is_bold"],
                    "is_italic": font_props["is_italic"],
                    "is_monospace": font_props["is_monospace"],
                    "color": _color_int_to_hex(raw_span.get("color")),
                }
                line_spans.append(span_record)
                if span_text.strip():
                    block_fonts.add(
                        (
                            font_name,
                            font_size,
                            font_props["is_bold"],
                            font_props["is_italic"],
                            font_props["is_monospace"],
                        )
                    )

            if not line_spans:
                continue

            # Compute line bbox from spans when needed, preferring PyMuPDF's line bbox.
            line_bbox = _round_bbox(raw_line.get("bbox", [0.0, 0.0, 0.0, 0.0]))
            first_non_ws_x0 = line_bbox[0]
            for sp in sorted(line_spans, key=lambda s: s["bbox"][0]):
                if sp["text"].strip():
                    first_non_ws_x0 = float(sp["bbox"][0])
                    break

            space_width = _estimate_space_width(line_spans)
            reconstructed_line, raw_line_text = _reconstruct_line_text(
                line_spans, space_width, config.max_inline_gap_spaces
            )
            parsed_lines.append(
                {
                    "bbox": line_bbox,
                    "first_non_ws_x0": round(first_non_ws_x0, 2),
                    "space_width": round(space_width, 3),
                    "raw_text": raw_line_text,
                    "reconstructed_text": reconstructed_line,
                    "spans": line_spans,
                }
            )

        if not parsed_lines:
            continue

        # Sort lines top-to-bottom within the block, preserving left-to-right order on same baseline.
        parsed_lines.sort(key=lambda ln: (round(ln["bbox"][1], 1), ln["bbox"][0]))

        # Compute indentation relative to the block's left-most visible text line.
        non_empty_x0s = [
            ln["first_non_ws_x0"] for ln in parsed_lines if ln["reconstructed_text"].strip()
        ]
        block_left_x0 = min(non_empty_x0s) if non_empty_x0s else float(bbox[0])

        final_lines: list[dict[str, Any]] = []
        block_text_lines: list[str] = []
        block_original_lines: list[str] = []

        for ln in parsed_lines:
            line_text = ln["reconstructed_text"]
            raw_text = ln["raw_text"]
            space_width = float(ln["space_width"])
            indent_px = (
                max(0.0, float(ln["first_non_ws_x0"]) - block_left_x0)
                if line_text.strip()
                else 0.0
            )
            existing_spaces = _compute_leading_spaces(line_text)
            indent_spaces = 0
            if indent_px > space_width * 0.75:
                indent_spaces = min(
                    config.max_indent_spaces, round(indent_px / space_width)
                )
            extra_spaces = max(0, indent_spaces - existing_spaces)
            indented_line = (" " * extra_spaces) + line_text if line_text.strip() else ""

            block_text_lines.append(indented_line)
            block_original_lines.append(raw_text)

            final_lines.append(
                {
                    "bbox": ln["bbox"],
                    "indent_px": round(indent_px, 2),
                    "indent_spaces": indent_spaces if indent_spaces > 0 else existing_spaces,
                    "space_width": round(space_width, 3),
                    "text": indented_line,
                    "original_text": raw_text,
                    "spans": ln["spans"],
                }
            )

        block_text = "\n".join(block_text_lines)
        block_original_text = "\n".join(block_original_lines)
        fonts_summary = [
            {
                "name": name,
                "size": size,
                "is_bold": is_bold,
                "is_italic": is_italic,
                "is_monospace": is_mono,
            }
            for name, size, is_bold, is_italic, is_mono in sorted(block_fonts)
        ]

        text_blocks.append(
            {
                "block_index": block_index,
                "bbox": bbox,
                "block_left_x0": round(block_left_x0, 2),
                "text": block_text,
                "original_text": block_original_text,
                "line_count": len(final_lines),
                "char_count": len(block_text),
                "has_bold": any(f["is_bold"] for f in fonts_summary),
                "has_monospace": any(f["is_monospace"] for f in fonts_summary),
                "fonts": fonts_summary,
                "lines": final_lines,
            }
        )
        block_index += 1

    # Also inspect page image xrefs so images outside layout text blocks are counted.
    xref_images = page.get_images(full=True)
    image_count = max(len(image_blocks), len(xref_images))
    coverage_ratio = _rectangle_union_area_ratio(image_rects, page_width * page_height)

    return text_blocks, image_blocks, image_count, coverage_ratio


def _rectangle_union_area_ratio(
    rects: list[tuple[float, float, float, float]], total_area: float
) -> float:
    """Compute exact union area ratio of axis-aligned rectangles via vertical sweep."""
    if not rects or total_area <= 0:
        return 0.0

    xs = sorted({coord for x0, _, x1, _ in rects for coord in (x0, x1)})
    union_area = 0.0
    for i in range(len(xs) - 1):
        left, right = xs[i], xs[i + 1]
        if right <= left:
            continue
        intervals = sorted(
            (y0, y1) for x0, y0, x1, y1 in rects if x0 <= left and x1 >= right and y1 > y0
        )
        if not intervals:
            continue
        cur_start, cur_end = intervals[0]
        covered_y = 0.0
        for y0, y1 in intervals[1:]:
            if y0 <= cur_end:
                cur_end = max(cur_end, y1)
            else:
                covered_y += cur_end - cur_start
                cur_start, cur_end = y0, y1
        covered_y += cur_end - cur_start
        union_area += (right - left) * covered_y

    return round(min(1.0, union_area / total_area), 4)


def _sort_blocks_geometrically(text_blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Order blocks top-to-bottom, grouping blocks that share nearly the same baseline."""
    if len(text_blocks) <= 1:
        return list(text_blocks)

    sorted_by_y = sorted(text_blocks, key=lambda b: (b["bbox"][1], b["bbox"][0]))
    rows: list[list[dict[str, Any]]] = []
    for block in sorted_by_y:
        if not rows:
            rows.append([block])
            continue
        row_y0 = rows[-1][0]["bbox"][1]
        if abs(block["bbox"][1] - row_y0) <= 3.0:
            rows[-1].append(block)
        else:
            rows.append([block])

    ordered: list[dict[str, Any]] = []
    for row in rows:
        row.sort(key=lambda b: b["bbox"][0])
        ordered.extend(row)
    return ordered


def _assemble_indentation_preserved_text(
    text_blocks: list[dict[str, Any]],
    page_width: float,
    page_height: float,
    config: ExtractionConfig,
) -> str:
    """Build page-level extracted_text preserving line breaks and TDL indentation.

    Handles both intra-block indentation and cross-block indentation when PyMuPDF
    splits consecutive monospace/TDL lines into separate blocks.
    """
    ordered_blocks = _sort_blocks_geometrically(text_blocks)
    if not ordered_blocks:
        return ""

    # Determine body left margin from non-header, non-footer blocks.
    body_left_x0s = [
        float(b["block_left_x0"])
        for b in ordered_blocks
        if b["bbox"][3] > page_height * config.header_margin_ratio
        and b["bbox"][1] < page_height * config.footer_margin_ratio
        and b["text"].strip()
    ]
    if not body_left_x0s:
        body_left_x0s = [float(b["block_left_x0"]) for b in ordered_blocks if b["text"].strip()]
    body_left_x0 = min(body_left_x0s) if body_left_x0s else 0.0

    # Track an active TDL header block x0 so split indented attribute blocks stay aligned.
    active_tdl_x0: float | None = None
    active_tdl_y1: float | None = None
    prev_block: dict[str, Any] | None = None
    output_parts: list[str] = []

    for block in ordered_blocks:
        block_text = block["text"]
        if not block_text.strip():
            continue

        block_left = float(block["block_left_x0"])
        first_line = block["lines"][0]
        space_width = float(first_line.get("space_width", 4.0)) or 4.0
        is_header_footer = (
            block["bbox"][3] <= page_height * config.header_margin_ratio
            or block["bbox"][1] >= page_height * config.footer_margin_ratio
        )
        is_centered = _looks_centered_single_line(
            block["bbox"], block["line_count"], page_width, body_left_x0
        )

        # Reset active TDL block context on large vertical gaps or non-code headers.
        if active_tdl_y1 is not None and (block["bbox"][1] - active_tdl_y1) > 40.0:
            active_tdl_x0 = None
            active_tdl_y1 = None

        first_line_stripped = block_text.lstrip()
        if _TDL_DEF_HEADER_RE.match(first_line_stripped):
            active_tdl_x0 = block_left
            active_tdl_y1 = float(block["bbox"][3])
        elif block.get("has_monospace") and active_tdl_x0 is not None:
            active_tdl_y1 = float(block["bbox"][3])

        # Apply cross-block indentation only for non-centered monospace blocks or
        # blocks immediately continuing a TDL definition.
        extra_block_spaces = 0
        if not is_header_footer and not is_centered:
            ref_x0: float | None = None
            if active_tdl_x0 is not None and block_left > active_tdl_x0 + space_width * 0.75:
                ref_x0 = active_tdl_x0
            elif (
                block.get("has_monospace")
                and block_left > body_left_x0 + space_width * 0.75
                and (block_left - body_left_x0) < page_width * 0.35
            ):
                ref_x0 = body_left_x0

            if ref_x0 is not None:
                indent_px = block_left - ref_x0
                target_spaces = min(
                    config.max_indent_spaces, round(indent_px / space_width)
                )
                extra_block_spaces = max(0, target_spaces)

        if extra_block_spaces > 0:
            pad = " " * extra_block_spaces
            block_text = "\n".join(
                (pad + ln) if ln.strip() else "" for ln in block_text.split("\n")
            )

        if prev_block is not None:
            vertical_gap = float(block["bbox"][1]) - float(prev_block["bbox"][3])
            prev_h = float(prev_block["bbox"][3]) - float(prev_block["bbox"][1])
            prev_line_h = prev_h / max(1, int(prev_block.get("line_count", 1)))
            both_mono = bool(prev_block.get("has_monospace")) and bool(block.get("has_monospace"))
            # Keep tightly spaced consecutive monospace/TDL lines joined with a single
            # newline rather than inserting artificial blank lines between split blocks.
            if both_mono and vertical_gap <= max(10.0, prev_line_h * 0.75):
                output_parts.append("\n")
            else:
                output_parts.append("\n\n")

        output_parts.append(block_text)
        prev_block = block

    return "".join(output_parts)


def _match_printed_page_candidate(text: str) -> tuple[str | None, str | None]:
    """Match strict printed page number patterns; return (page_str, confidence)."""
    stripped = text.strip()
    if not stripped or len(stripped) > 80:
        return None, None

    match = _PAGE_LABEL_RE.match(stripped)
    if match:
        return match.group(1), "high"

    match = _DECORATED_NUMBER_RE.match(stripped)
    if match:
        num_val = int(match.group(1))
        if num_val > 0:
            return str(num_val), "high"

    match = _PLAIN_NUMBER_RE.match(stripped)
    if match:
        num_val = int(match.group(1))
        # Avoid mistaking bare calendar years in headers/footers for page numbers.
        if num_val > 0 and not (1900 <= num_val <= 2100):
            return str(num_val), "high"

    # Lowercase Roman numeral front matter (e.g., i, ii, iii, iv, v, xii).
    if stripped == stripped.lower():
        match = _ROMAN_LOWER_RE.match(stripped)
        if match and match.group(1):
            return match.group(1), "medium"

    # Conservative edge-separated header/footer like "TDL Reference Manual | 14".
    if "|" in stripped or "•" in stripped or "\t" in stripped:
        parts = [p.strip() for p in _SEPARATOR_SPLIT_RE.split(stripped) if p.strip()]
        if len(parts) >= 2:
            for edge in (parts[0], parts[-1]):
                edge_label = _PAGE_LABEL_RE.match(edge)
                if edge_label:
                    return edge_label.group(1), "high"
                edge_num = _PLAIN_NUMBER_RE.match(edge)
                if edge_num:
                    num_val = int(edge_num.group(1))
                    if num_val > 0 and not (1900 <= num_val <= 2100):
                        return str(num_val), "medium"

    return None, None


def detect_printed_page_number(
    text_blocks: list[dict[str, Any]],
    page_height: float,
    config: ExtractionConfig,
) -> tuple[str | None, str | None, str | None]:
    """Conservatively identify the printed page number from header/footer zones.

    Returns (printed_page_number, confidence, source_zone). Never assumes the
    printed page number equals the PDF page number.
    """
    if page_height <= 0:
        return None, None, None

    candidates: list[tuple[str, str, str]] = []
    for block in text_blocks:
        if block.get("line_count", 0) > 2:
            continue
        bbox = block["bbox"]
        zone: str | None = None
        if bbox[3] <= page_height * config.header_margin_ratio:
            zone = "header"
        elif bbox[1] >= page_height * config.footer_margin_ratio:
            zone = "footer"
        if zone is None:
            continue

        value, confidence = _match_printed_page_candidate(block["text"])
        if value is not None and confidence is not None:
            candidates.append((value, confidence, zone))

    if not candidates:
        return None, None, None

    # Deduplicate exact value matches, preferring high confidence and footer placement.
    high_candidates = [c for c in candidates if c[1] == "high"]
    pool = high_candidates if high_candidates else candidates
    unique_values = {c[0] for c in pool}
    if len(unique_values) > 1:
        # Conflicting candidates mean the printed page number is not reliably identifiable.
        return None, None, None

    footer_matches = [c for c in pool if c[2] == "footer"]
    return footer_matches[0] if footer_matches else pool[0]


def _check_order_divergence(
    original_order_text: str,
    sorted_text: str,
    threshold: float,
) -> bool:
    """Detect meaningful reading-order differences between raw and sorted text."""
    orig_lines = [ln.strip() for ln in original_order_text.splitlines() if ln.strip()]
    sort_lines = [ln.strip() for ln in sorted_text.splitlines() if ln.strip()]
    if len(orig_lines) < 2 and len(sort_lines) < 2:
        return False
    orig_chars = sum(len(ln) for ln in orig_lines)
    if orig_chars < 20:
        return False
    ratio = difflib.SequenceMatcher(None, orig_lines, sort_lines).ratio()
    return (1.0 - ratio) >= threshold


def _evaluate_page_warnings(
    *,
    extracted_text: str,
    original_order_text: str,
    sorted_text: str,
    image_count: int,
    image_coverage_ratio: float,
    image_blocks: list[dict[str, Any]],
    config: ExtractionConfig,
) -> tuple[list[str], bool, str]:
    """Evaluate extraction quality warnings, manual inspection flag, and status."""
    warnings: list[str] = []
    requires_manual_inspection = False

    non_ws_chars = sum(1 for ch in extracted_text if not ch.isspace())
    word_count = len(extracted_text.split())

    if non_ws_chars == 0:
        warnings.append("no_extractable_text")
        requires_manual_inspection = True
    elif (
        non_ws_chars < config.min_chars_threshold
        or word_count < config.min_words_threshold
    ):
        warnings.append("insufficient_text")
        requires_manual_inspection = True

    if image_count > 0:
        warnings.append("contains_images")
        has_large_image = any(
            float(img.get("area_ratio", 0.0)) >= config.large_image_threshold
            for img in image_blocks
        )
        if image_coverage_ratio >= 0.50 and non_ws_chars < config.min_chars_threshold:
            warnings.append("possible_scanned_page")
            requires_manual_inspection = True
        elif image_coverage_ratio >= config.image_coverage_threshold or has_large_image:
            warnings.append("image_heavy_page")
            requires_manual_inspection = True
        elif non_ws_chars < config.min_chars_threshold:
            warnings.append("image_with_low_text")
            requires_manual_inspection = True

    if "\ufffd" in extracted_text:
        warnings.append("contains_replacement_chars")
        requires_manual_inspection = True

    if any(
        (ord(ch) < 32 and ch not in ("\n", "\r", "\t")) or ord(ch) == 127
        for ch in extracted_text
    ):
        warnings.append("contains_control_chars")

    if any(0xE000 <= ord(ch) <= 0xF8FF for ch in extracted_text):
        warnings.append("contains_pua_chars")
        requires_manual_inspection = True

    if _check_order_divergence(
        original_order_text, sorted_text, config.order_divergence_ratio_threshold
    ):
        warnings.append("order_divergence_detected")

    if requires_manual_inspection:
        warnings.append("visual_inspection_recommended_no_ocr")

    if "no_extractable_text" in warnings:
        status = "empty"
    elif requires_manual_inspection or any(
        w != "contains_images" for w in warnings
    ):
        status = "warning"
    else:
        status = "ok"

    return warnings, requires_manual_inspection, status


def extract_page_record(
    page: pymupdf.Page,
    pdf_page_number: int,
    config: ExtractionConfig,
    source_file: str,
    pdf_metadata: dict[str, Any],
) -> dict[str, Any]:
    """Extract all text, layout, font, image, and metadata fields for one PDF page."""
    text_flags = _build_text_flags()
    page_rect = page.rect
    page_width = round(float(page_rect.width), 2)
    page_height = round(float(page_rect.height), 2)

    original_order_text = page.get_text("text", sort=False, flags=text_flags)
    sorted_text = page.get_text("text", sort=True, flags=text_flags)

    text_blocks, image_blocks, image_count, image_coverage_ratio = (
        _extract_text_blocks_and_images(page, config)
    )
    extracted_text = _assemble_indentation_preserved_text(
        text_blocks, page_width, page_height, config
    )

    printed_page_number, printed_confidence, printed_source = (
        detect_printed_page_number(text_blocks, page_height, config)
    )

    warnings, requires_manual_inspection, extraction_status = _evaluate_page_warnings(
        extracted_text=extracted_text,
        original_order_text=original_order_text,
        sorted_text=sorted_text,
        image_count=image_count,
        image_coverage_ratio=image_coverage_ratio,
        image_blocks=image_blocks,
        config=config,
    )

    non_ws_chars = sum(1 for ch in extracted_text if not ch.isspace())
    return {
        "document_id": config.document_id,
        "document_name": config.document_name,
        "edition": config.edition,
        "product_scope": config.product_scope,
        "source_file": source_file,
        "pdf_metadata": pdf_metadata,
        "pdf_page_number": pdf_page_number,
        "printed_page_number": printed_page_number,
        "printed_page_confidence": printed_confidence,
        "printed_page_source": printed_source,
        "page_width": page_width,
        "page_height": page_height,
        "extracted_text": extracted_text,
        "original_order_text": original_order_text,
        "sorted_text": sorted_text,
        "char_count": len(extracted_text),
        "non_whitespace_char_count": non_ws_chars,
        "word_count": len(extracted_text.split()),
        "block_count": len(text_blocks),
        "image_count": image_count,
        "image_coverage_ratio": image_coverage_ratio,
        "has_images": image_count > 0,
        "requires_manual_inspection": requires_manual_inspection,
        "extraction_status": extraction_status,
        "extraction_warnings": warnings,
        "text_blocks": text_blocks,
        "images": image_blocks,
        "extraction_timestamp": datetime.now(timezone.utc).isoformat(),
    }


def _make_failed_page_record(
    pdf_page_number: int,
    config: ExtractionConfig,
    source_file: str,
    pdf_metadata: dict[str, Any],
    error_message: str,
) -> dict[str, Any]:
    """Create a placeholder JSONL record when a single page fails extraction."""
    return {
        "document_id": config.document_id,
        "document_name": config.document_name,
        "edition": config.edition,
        "product_scope": config.product_scope,
        "source_file": source_file,
        "pdf_metadata": pdf_metadata,
        "pdf_page_number": pdf_page_number,
        "printed_page_number": None,
        "printed_page_confidence": None,
        "printed_page_source": None,
        "page_width": 0.0,
        "page_height": 0.0,
        "extracted_text": "",
        "original_order_text": "",
        "sorted_text": "",
        "char_count": 0,
        "non_whitespace_char_count": 0,
        "word_count": 0,
        "block_count": 0,
        "image_count": 0,
        "image_coverage_ratio": 0.0,
        "has_images": False,
        "requires_manual_inspection": True,
        "extraction_status": "error",
        "extraction_warnings": [
            "page_extraction_failed",
            "visual_inspection_recommended_no_ocr",
        ],
        "extraction_error": error_message,
        "text_blocks": [],
        "images": [],
        "extraction_timestamp": datetime.now(timezone.utc).isoformat(),
    }


def _sanitize_pdf_metadata(raw_metadata: dict[str, Any] | None) -> dict[str, str]:
    """Preserve non-empty PDF metadata fields (title, author, copyright, dates)."""
    if not raw_metadata:
        return {}
    return {
        str(key): str(val)
        for key, val in raw_metadata.items()
        if val is not None and str(val).strip() != ""
    }


def _config_to_dict(config: ExtractionConfig) -> dict[str, Any]:
    cfg = asdict(config)
    # Never write sensitive passwords to disk in the extraction report.
    cfg["password"] = "[redacted]" if config.password else None
    return cfg


def _source_label(pdf_path: Path) -> str:
    """Return a clean local path label without exposing external paths unnecessarily."""
    try:
        return pdf_path.resolve().relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return pdf_path.name


def extract_pdf_to_jsonl(
    pdf_path: Path,
    output_jsonl_path: Path = DEFAULT_OUTPUT_JSONL,
    report_json_path: Path = DEFAULT_REPORT_JSON,
    config: ExtractionConfig | None = None,
) -> dict[str, Any]:
    """Extract a local PDF into page-level JSONL records and generate a JSON report.

    Handles missing, encrypted, empty, and corrupted PDFs gracefully by returning
    and saving a structured failure report instead of crashing with a traceback.
    """
    cfg = config or ExtractionConfig()
    pdf_path = Path(pdf_path)
    output_jsonl_path = Path(output_jsonl_path)
    report_json_path = Path(report_json_path)
    source_file = _source_label(pdf_path)
    pymupdf_version = getattr(pymupdf, "version", ("unknown",))[0]

    extraction_errors: list[dict[str, Any]] = []
    document_warnings: list[str] = []
    page_records: list[dict[str, Any]] = []
    pdf_metadata: dict[str, str] = {}
    total_pdf_pages = 0

    def _finalize_failure() -> dict[str, Any]:
        report = build_extraction_report(
            document_id=cfg.document_id,
            document_name=cfg.document_name,
            edition=cfg.edition,
            product_scope=cfg.product_scope,
            source_file=source_file,
            extractor_version=EXTRACTOR_VERSION,
            pymupdf_version=pymupdf_version,
            configuration=_config_to_dict(cfg),
            total_pdf_pages=total_pdf_pages,
            page_records=page_records,
            extraction_errors=extraction_errors,
            output_jsonl_path=output_jsonl_path.as_posix(),
            report_json_path=report_json_path.as_posix(),
            pdf_metadata=pdf_metadata,
            document_warnings=document_warnings,
            fatal_error=True,
        )
        write_extraction_report(report, report_json_path)
        return report

    if not pdf_path.exists():
        extraction_errors.append(
            make_error_record(
                "open_pdf",
                "FileNotFoundError",
                f"Input PDF file does not exist: {pdf_path}",
            )
        )
        return _finalize_failure()

    if not pdf_path.is_file():
        extraction_errors.append(
            make_error_record(
                "open_pdf",
                "IsADirectoryError",
                f"Input path is not a file: {pdf_path}",
            )
        )
        return _finalize_failure()

    if pdf_path.stat().st_size == 0:
        extraction_errors.append(
            make_error_record(
                "open_pdf",
                "EmptyFileError",
                f"Input PDF file is empty (0 bytes): {pdf_path}",
            )
        )
        return _finalize_failure()

    doc: pymupdf.Document | None = None
    try:
        doc = pymupdf.open(str(pdf_path))
    except (pymupdf.FileDataError, pymupdf.EmptyFileError, RuntimeError, OSError) as exc:
        extraction_errors.append(
            make_error_record(
                "open_pdf",
                type(exc).__name__,
                f"Failed to open PDF '{pdf_path.name}': {exc}",
            )
        )
        return _finalize_failure()

    try:
        if doc.needs_pass:
            authenticated = False
            if cfg.password is not None:
                authenticated = bool(doc.authenticate(cfg.password))
            if not authenticated:
                extraction_errors.append(
                    make_error_record(
                        "authenticate_pdf",
                        "EncryptedPDFError",
                        f"PDF '{pdf_path.name}' is encrypted and requires a valid password.",
                    )
                )
                return _finalize_failure()

        total_pdf_pages = doc.page_count
        pdf_metadata = _sanitize_pdf_metadata(doc.metadata)

        if total_pdf_pages == 0:
            document_warnings.append("empty_pdf_no_pages")

        if cfg.page_range is not None:
            start_page, end_page = cfg.page_range
            start_idx = max(1, start_page)
            end_idx = min(total_pdf_pages, end_page)
            if start_idx > end_idx and total_pdf_pages > 0:
                extraction_errors.append(
                    make_error_record(
                        "validate_range",
                        "ValueError",
                        f"Invalid page range {start_page}-{end_page} for {total_pdf_pages}-page PDF.",
                    )
                )
                return _finalize_failure()
        else:
            start_idx, end_idx = 1, total_pdf_pages

        output_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        with output_jsonl_path.open("w", encoding="utf-8", newline="\n") as jsonl_fh:
            for pdf_page_num in range(start_idx, end_idx + 1):
                try:
                    page = doc.load_page(pdf_page_num - 1)
                    record = extract_page_record(
                        page=page,
                        pdf_page_number=pdf_page_num,
                        config=cfg,
                        source_file=source_file,
                        pdf_metadata=pdf_metadata,
                    )
                except Exception as exc:  # noqa: BLE001 - isolate per-page errors
                    err_msg = f"Failed extracting page {pdf_page_num}: {exc}"
                    extraction_errors.append(
                        make_error_record(
                            "extract_page",
                            type(exc).__name__,
                            err_msg,
                            pdf_page_number=pdf_page_num,
                        )
                    )
                    record = _make_failed_page_record(
                        pdf_page_num, cfg, source_file, pdf_metadata, err_msg
                    )

                page_records.append(record)
                jsonl_fh.write(json.dumps(record, ensure_ascii=False))
                jsonl_fh.write("\n")
    finally:
        if doc is not None:
            doc.close()

    report = build_extraction_report(
        document_id=cfg.document_id,
        document_name=cfg.document_name,
        edition=cfg.edition,
        product_scope=cfg.product_scope,
        source_file=source_file,
        extractor_version=EXTRACTOR_VERSION,
        pymupdf_version=pymupdf_version,
        configuration=_config_to_dict(cfg),
        total_pdf_pages=total_pdf_pages,
        page_records=page_records,
        extraction_errors=extraction_errors,
        output_jsonl_path=output_jsonl_path.as_posix(),
        report_json_path=report_json_path.as_posix(),
        pdf_metadata=pdf_metadata,
        document_warnings=document_warnings,
        fatal_error=False,
    )
    write_extraction_report(report, report_json_path)
    return report


def _parse_page_range(value: str) -> tuple[int, int]:
    """Parse a 'START-END' or single 'PAGE' string into a 1-based inclusive tuple."""
    parts = value.split("-", maxsplit=1)
    try:
        if len(parts) == 1:
            page = int(parts[0].strip())
            if page < 1:
                raise ValueError
            return page, page
        start, end = int(parts[0].strip()), int(parts[1].strip())
        if start < 1 or end < start:
            raise ValueError
        return start, end
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"Invalid page range '{value}'. Use 'N' or 'START-END' (1-based)."
        ) from exc


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Extract the TDL Reference Manual (Tally.ERP 9) page by page using PyMuPDF "
            "into local JSONL records and a JSON extraction report."
        )
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT_PDF,
        help=f"Path to input PDF (default: {DEFAULT_INPUT_PDF.as_posix()})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_JSONL,
        help=f"Path to output JSONL (default: {DEFAULT_OUTPUT_JSONL.as_posix()})",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=DEFAULT_REPORT_JSON,
        help=f"Path to output report JSON (default: {DEFAULT_REPORT_JSON.as_posix()})",
    )
    parser.add_argument(
        "--document-id",
        default="tdl_reference_manual_2017_04",
        help="Document identifier metadata value.",
    )
    parser.add_argument(
        "--document-name",
        default="TDL Reference Manual",
        help="Human-readable document name metadata value.",
    )
    parser.add_argument(
        "--edition",
        default="April 2017",
        help="Document edition metadata value.",
    )
    parser.add_argument(
        "--product-scope",
        default="Tally.ERP 9",
        help="Target product scope metadata value.",
    )
    parser.add_argument(
        "--min-chars",
        type=int,
        default=50,
        help="Minimum non-whitespace chars before flagging insufficient_text.",
    )
    parser.add_argument(
        "--min-words",
        type=int,
        default=10,
        help="Minimum words before flagging insufficient_text.",
    )
    parser.add_argument(
        "--image-coverage-threshold",
        type=float,
        default=0.25,
        help="Image coverage ratio (0-1) above which a page is flagged image_heavy_page.",
    )
    parser.add_argument(
        "--password",
        default=None,
        help="Optional password for encrypted PDFs (never saved to report).",
    )
    parser.add_argument(
        "--pages",
        type=_parse_page_range,
        default=None,
        help="Optional 1-based inclusive page range (e.g., '1-5' or '3').",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    config = ExtractionConfig(
        document_id=args.document_id,
        document_name=args.document_name,
        edition=args.edition,
        product_scope=args.product_scope,
        min_chars_threshold=args.min_chars,
        min_words_threshold=args.min_words,
        image_coverage_threshold=args.image_coverage_threshold,
        password=args.password,
        page_range=args.pages,
    )
    report = extract_pdf_to_jsonl(
        pdf_path=args.input,
        output_jsonl_path=args.output,
        report_json_path=args.report,
        config=config,
    )
    print(format_report_summary(report))
    if report["status"] == "failed":
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

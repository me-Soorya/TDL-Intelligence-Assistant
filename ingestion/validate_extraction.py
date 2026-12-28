"""Quality validation and inspection CLI for TIA Milestone 1 JSONL extractions."""

from __future__ import annotations

import argparse
import difflib
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

DEFAULT_JSONL_PATH = Path("knowledge_base/raw/tdl_reference_pages.jsonl")
DEFAULT_REPORT_PATH = Path("knowledge_base/metadata/tdl_reference_extraction_report.json")

REQUIRED_PAGE_FIELDS = (
    "document_id",
    "document_name",
    "edition",
    "product_scope",
    "pdf_page_number",
    "printed_page_number",
    "extracted_text",
    "original_order_text",
    "text_blocks",
    "extraction_warnings",
)

_TDL_DEF_HEADER_RE = re.compile(
    r"^\s*\[\s*(Report|Form|Part|Line|Field|Collection|Function|System|Menu|Key|"
    r"Button|Border|Color|Style|Variable|Object|Table|Include|Default)\s*:[^\]]+\]\s*$",
    re.IGNORECASE,
)
_TDL_INLINE_HEADER_RE = re.compile(
    r"\[\s*(?:Report|Form|Part|Line|Field|Collection|Function|System|Menu|Key|"
    r"Button|Border|Color|Style|Variable|Object|Table)\s*:[^\]]+\]",
    re.IGNORECASE,
)
_TDL_ATTRIBUTE_RE = re.compile(r"^\s*[A-Za-z][A-Za-z0-9 _]{0,30}\s*:\s*.+$")


def load_pages_jsonl(jsonl_path: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load page records from JSONL, reporting any malformed lines explicitly."""
    records: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []

    if not jsonl_path.exists():
        errors.append(
            {"line": 0, "error": f"JSONL file does not exist: {jsonl_path}"}
        )
        return records, errors

    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line_num, raw_line in enumerate(fh, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError as exc:
                errors.append({"line": line_num, "error": f"Invalid JSON: {exc}"})
                continue
            if not isinstance(obj, dict):
                errors.append({"line": line_num, "error": "Record is not a JSON object."})
                continue
            records.append(obj)

    return records, errors


def check_schema_and_sequence(
    records: list[dict[str, Any]],
) -> dict[str, Any]:
    """Validate required fields, page numbering continuity, and duplicate printed pages."""
    missing_fields: list[dict[str, Any]] = []
    page_numbers: list[int] = []
    printed_map: dict[str, list[int]] = {}

    for idx, record in enumerate(records, start=1):
        missing = [field for field in REQUIRED_PAGE_FIELDS if field not in record]
        page_num = record.get("pdf_page_number")
        if missing:
            missing_fields.append(
                {"record_index": idx, "pdf_page_number": page_num, "missing": missing}
            )
        if isinstance(page_num, int):
            page_numbers.append(page_num)
            printed = record.get("printed_page_number")
            if printed is not None:
                printed_map.setdefault(str(printed), []).append(page_num)

    counts = Counter(page_numbers)
    duplicate_pdf_pages = sorted(p for p, c in counts.items() if c > 1)

    missing_pdf_pages: list[int] = []
    if page_numbers:
        expected = set(range(min(page_numbers), max(page_numbers) + 1))
        missing_pdf_pages = sorted(expected - set(page_numbers))

    duplicate_printed_pages = {
        printed: pages for printed, pages in printed_map.items() if len(pages) > 1
    }

    return {
        "record_count": len(records),
        "missing_required_fields": missing_fields,
        "duplicate_pdf_pages": duplicate_pdf_pages,
        "missing_pdf_pages_in_sequence": missing_pdf_pages,
        "duplicate_printed_pages": duplicate_printed_pages,
    }


def detect_indentation_issues(record: dict[str, Any]) -> list[dict[str, Any]]:
    """Detect potentially damaged or collapsed TDL code indentation on a page."""
    issues: list[dict[str, Any]] = []
    text_blocks = record.get("text_blocks", [])
    original_lines = [
        ln for ln in str(record.get("original_order_text", "")).splitlines() if ln.strip()
    ]
    extracted_lines = [
        ln for ln in str(record.get("extracted_text", "")).splitlines() if ln.strip()
    ]

    for block in text_blocks:
        block_idx = block.get("block_index")
        lines = block.get("lines", [])
        in_tdl_block = False

        for line in lines:
            line_text = str(line.get("text", ""))
            raw_text = str(line.get("original_text", ""))
            indent_px = float(line.get("indent_px", 0.0))
            leading_spaces = len(line_text) - len(line_text.lstrip(" "))
            raw_leading_spaces = len(raw_text) - len(raw_text.lstrip(" "))
            stripped = line_text.strip()
            if not stripped:
                continue

            # 1. Geometric indent lost in reconstructed line text.
            if indent_px >= 6.0 and leading_spaces == 0:
                issues.append(
                    {
                        "type": "lost_geometric_indent",
                        "severity": "high",
                        "block_index": block_idx,
                        "indent_px": round(indent_px, 2),
                        "sample": stripped[:80],
                    }
                )

            # 2. Geometric indent missing from raw PyMuPDF stream text (diagnostic).
            if indent_px >= 8.0 and raw_leading_spaces == 0:
                issues.append(
                    {
                        "type": "original_order_lost_indent",
                        "severity": "info",
                        "block_index": block_idx,
                        "indent_px": round(indent_px, 2),
                        "sample": stripped[:80],
                    }
                )

            # 3. Tabs or mixed leading indentation.
            leading_ws = line_text[: len(line_text) - len(line_text.lstrip(" \t"))]
            if "\t" in leading_ws and " " in leading_ws:
                issues.append(
                    {
                        "type": "mixed_tabs_and_spaces",
                        "severity": "medium",
                        "block_index": block_idx,
                        "sample": stripped[:80],
                    }
                )

            # 4. Multiple TDL definitions flattened onto one line, or header+attribute merged.
            header_matches = _TDL_INLINE_HEADER_RE.findall(stripped)
            if len(header_matches) >= 2:
                issues.append(
                    {
                        "type": "merged_tdl_headers",
                        "severity": "high",
                        "block_index": block_idx,
                        "sample": stripped[:100],
                    }
                )
            elif len(header_matches) == 1 and not _TDL_DEF_HEADER_RE.match(stripped):
                remainder = _TDL_INLINE_HEADER_RE.sub("", stripped).strip()
                if remainder and ":" in remainder and not remainder.startswith(";"):
                    issues.append(
                        {
                            "type": "header_merged_with_attribute",
                            "severity": "high",
                            "block_index": block_idx,
                            "sample": stripped[:100],
                        }
                    )

            # 5. Unindented TDL attribute immediately after a TDL header line.
            if _TDL_DEF_HEADER_RE.match(stripped):
                in_tdl_block = True
            elif in_tdl_block:
                if stripped.startswith((";", "*")):
                    continue
                if _TDL_ATTRIBUTE_RE.match(stripped) and leading_spaces == 0:
                    issues.append(
                        {
                            "type": "unindented_tdl_attribute",
                            "severity": "medium",
                            "block_index": block_idx,
                            "sample": stripped[:80],
                        }
                    )

    # 6. Check if extracted_text lost line count vs original_order_text unexpectedly.
    if original_lines and len(extracted_lines) < len(original_lines) * 0.7:
        issues.append(
            {
                "type": "significant_line_count_drop",
                "severity": "medium",
                "original_lines": len(original_lines),
                "extracted_lines": len(extracted_lines),
            }
        )

    return issues


def detect_suspicious_issues(record: dict[str, Any]) -> list[dict[str, Any]]:
    """Flag missing text, garbled characters, images, and order divergence."""
    issues: list[dict[str, Any]] = []
    extracted_text = str(record.get("extracted_text", ""))
    original_text = str(record.get("original_order_text", ""))
    sorted_text = str(record.get("sorted_text", ""))
    warnings = list(record.get("extraction_warnings", []))

    for warning in warnings:
        if warning == "contains_images":
            continue
        severity = (
            "high"
            if warning
            in (
                "no_extractable_text",
                "possible_scanned_page",
                "page_extraction_failed",
                "contains_replacement_chars",
            )
            else "medium"
        )
        issues.append({"type": warning, "severity": severity})

    replacement_count = extracted_text.count("\ufffd")
    if replacement_count > 0:
        issues.append(
            {
                "type": "replacement_char_count",
                "severity": "high",
                "count": replacement_count,
            }
        )

    if "\x00" in extracted_text:
        issues.append(
            {
                "type": "null_byte_detected",
                "severity": "high",
                "count": extracted_text.count("\x00"),
            }
        )

    if original_text.strip() != sorted_text.strip():
        orig_norm = [" ".join(ln.split()) for ln in original_text.splitlines() if ln.strip()]
        sort_norm = [" ".join(ln.split()) for ln in sorted_text.splitlines() if ln.strip()]
        order_ratio = difflib.SequenceMatcher(None, orig_norm, sort_norm).ratio()
        if order_ratio < 0.99:
            issues.append(
                {
                    "type": "original_vs_sorted_order_diff",
                    "severity": "info" if order_ratio >= 0.92 else "medium",
                    "similarity_ratio": round(order_ratio, 4),
                }
            )
        else:
            issues.append(
                {
                    "type": "original_vs_sorted_whitespace_diff",
                    "severity": "info",
                    "similarity_ratio": round(order_ratio, 4),
                }
            )

    return issues


def compute_text_diff(
    text_a: str,
    text_b: str,
    label_a: str = "original_order_text",
    label_b: str = "sorted_text",
) -> str:
    """Return a unified diff between two extracted text representations."""
    diff_lines = difflib.unified_diff(
        text_a.splitlines(),
        text_b.splitlines(),
        fromfile=label_a,
        tofile=label_b,
        lineterm="",
    )
    return "\n".join(diff_lines)


def _parse_page_selection(spec: str) -> set[int]:
    """Parse '1,3-5' style page selector into a set of 1-based integers."""
    selected: set[int] = set()
    for part in spec.split(","):
        token = part.strip()
        if not token:
            continue
        if "-" in token:
            start_s, end_s = token.split("-", maxsplit=1)
            start, end = int(start_s.strip()), int(end_s.strip())
            if start < 1 or end < start:
                raise ValueError(f"Invalid page range: '{token}'")
            selected.update(range(start, end + 1))
        else:
            num = int(token)
            if num < 1:
                raise ValueError(f"Invalid page number: '{token}'")
            selected.add(num)
    return selected


def _format_metadata(record: dict[str, Any]) -> str:
    keys = (
        "document_id",
        "document_name",
        "edition",
        "product_scope",
        "source_file",
        "pdf_page_number",
        "printed_page_number",
        "printed_page_confidence",
        "printed_page_source",
        "page_width",
        "page_height",
        "char_count",
        "non_whitespace_char_count",
        "word_count",
        "block_count",
        "image_count",
        "image_coverage_ratio",
        "has_images",
        "requires_manual_inspection",
        "extraction_status",
        "extraction_warnings",
    )
    lines = ["  Metadata:"]
    for key in keys:
        lines.append(f"    {key}: {record.get(key)}")
    if record.get("pdf_metadata"):
        lines.append(f"    pdf_metadata: {record['pdf_metadata']}")
    return "\n".join(lines)


def _format_blocks(record: dict[str, Any], full_spans: bool = False) -> str:
    blocks = record.get("text_blocks", [])
    lines = [f"  Text Blocks ({len(blocks)}):"]
    for block in blocks:
        fonts_desc = ", ".join(
            f"{f['name']} {f['size']}pt"
            f"{' B' if f['is_bold'] else ''}"
            f"{' I' if f['is_italic'] else ''}"
            f"{' MONO' if f['is_monospace'] else ''}"
            for f in block.get("fonts", [])
        )
        lines.append(
            f"    [Block {block.get('block_index')}] bbox={block.get('bbox')} "
            f"lines={block.get('line_count')} chars={block.get('char_count')} "
            f"fonts=[{fonts_desc}]"
        )
        if full_spans:
            for line_idx, line in enumerate(block.get("lines", [])):
                lines.append(
                    f"      Line {line_idx}: indent_px={line.get('indent_px')} "
                    f"indent_spaces={line.get('indent_spaces')} text={line.get('text')!r}"
                )
                for span in line.get("spans", []):
                    lines.append(
                        f"        Span: bbox={span.get('bbox')} font={span.get('font')} "
                        f"size={span.get('size')} bold={span.get('is_bold')} "
                        f"mono={span.get('is_monospace')} text={span.get('text')!r}"
                    )
        else:
            preview = str(block.get("text", "")).replace("\n", "\\n")
            if len(preview) > 120:
                preview = preview[:117] + "..."
            lines.append(f"      Text: {preview}")
    return "\n".join(lines)


def format_page_inspection(
    record: dict[str, Any],
    *,
    show_metadata: bool = False,
    show_blocks: bool = False,
    full_spans: bool = False,
    show_diff: bool = False,
    show_diff_extracted: bool = False,
    show_text: bool = False,
) -> str:
    """Format a readable inspection report for a single extracted page."""
    indent_issues = detect_indentation_issues(record)
    suspicious_issues = detect_suspicious_issues(record)

    header = (
        f"=== PDF Page {record.get('pdf_page_number')} "
        f"(printed={record.get('printed_page_number')!r}, "
        f"status={record.get('extraction_status')}, "
        f"chars={record.get('char_count')}, "
        f"words={record.get('word_count')}, "
        f"blocks={record.get('block_count')}, "
        f"images={record.get('image_count')}) ==="
    )
    sections = [header]

    if show_metadata:
        sections.append(_format_metadata(record))
    if show_blocks:
        sections.append(_format_blocks(record, full_spans=full_spans))
    if show_text:
        sections.append("  Extracted Text:\n" + str(record.get("extracted_text", "")))
    if show_diff:
        diff_text = compute_text_diff(
            str(record.get("original_order_text", "")),
            str(record.get("sorted_text", "")),
            "original_order_text",
            "sorted_text",
        )
        sections.append(
            "  Diff (original_order_text vs sorted_text):\n"
            + (diff_text if diff_text else "    (no differences)")
        )
    if show_diff_extracted:
        diff_ext = compute_text_diff(
            str(record.get("original_order_text", "")),
            str(record.get("extracted_text", "")),
            "original_order_text",
            "extracted_text",
        )
        sections.append(
            "  Diff (original_order_text vs extracted_text):\n"
            + (diff_ext if diff_ext else "    (no differences)")
        )

    if suspicious_issues:
        sections.append("  Suspicious / Warning Issues:")
        for issue in suspicious_issues:
            sections.append(f"    - {issue}")
    if indent_issues:
        sections.append("  Indentation Diagnostics:")
        for issue in indent_issues:
            sections.append(f"    - {issue}")

    if not suspicious_issues and not indent_issues and not (
        show_metadata or show_blocks or show_text or show_diff or show_diff_extracted
    ):
        sections.append("  (no issues detected)")

    return "\n".join(sections)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Inspect and validate TIA page-level JSONL extraction output."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_JSONL_PATH,
        help=f"Path to extracted JSONL (default: {DEFAULT_JSONL_PATH.as_posix()})",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=DEFAULT_REPORT_PATH,
        help=f"Optional extraction report JSON (default: {DEFAULT_REPORT_PATH.as_posix()})",
    )
    parser.add_argument(
        "--page",
        type=int,
        default=None,
        help="Inspect a single 1-based PDF page number.",
    )
    parser.add_argument(
        "--pages",
        type=str,
        default=None,
        help="Inspect multiple PDF pages (e.g., '1,3-5').",
    )
    parser.add_argument(
        "--metadata",
        action="store_true",
        help="Display detailed metadata for selected pages.",
    )
    parser.add_argument(
        "--blocks",
        action="store_true",
        help="Display text blocks, bounding boxes, and font summaries.",
    )
    parser.add_argument(
        "--full-spans",
        action="store_true",
        help="With --blocks, show every line and span with font and indent data.",
    )
    parser.add_argument(
        "--diff",
        action="store_true",
        help="Show unified diff between original_order_text and sorted_text.",
    )
    parser.add_argument(
        "--diff-extracted",
        action="store_true",
        help="Show unified diff between original_order_text and extracted_text.",
    )
    parser.add_argument(
        "--text",
        action="store_true",
        help="Print extracted_text verbatim preserving indentation.",
    )
    parser.add_argument(
        "--issues-only",
        action="store_true",
        help="Show only pages that have warnings, suspicious text, or indentation issues.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output validation results as JSON.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    records, load_errors = load_pages_jsonl(args.input)
    if load_errors and not records:
        if args.json:
            print(json.dumps({"load_errors": load_errors}, indent=2))
        else:
            print("Failed to load JSONL:")
            for err in load_errors:
                print(f"  line {err['line']}: {err['error']}")
        return 1

    schema_check = check_schema_and_sequence(records)
    selected_pages: set[int] | None = None
    if args.page is not None:
        selected_pages = {args.page}
    elif args.pages is not None:
        try:
            selected_pages = _parse_page_selection(args.pages)
        except ValueError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 2

    filtered = [
        r for r in records if selected_pages is None or r.get("pdf_page_number") in selected_pages
    ]

    if args.json:
        page_results = []
        for rec in filtered:
            indent_issues = detect_indentation_issues(rec)
            suspicious_issues = detect_suspicious_issues(rec)
            if args.issues_only and not (indent_issues or suspicious_issues):
                continue
            item: dict[str, Any] = {
                "pdf_page_number": rec.get("pdf_page_number"),
                "printed_page_number": rec.get("printed_page_number"),
                "extraction_status": rec.get("extraction_status"),
                "requires_manual_inspection": rec.get("requires_manual_inspection"),
                "suspicious_issues": suspicious_issues,
                "indentation_issues": indent_issues,
            }
            if args.metadata:
                item["metadata"] = {
                    k: v for k, v in rec.items() if k not in ("text_blocks", "extracted_text", "original_order_text", "sorted_text")
                }
            if args.blocks:
                item["text_blocks"] = rec.get("text_blocks", [])
            if args.text:
                item["extracted_text"] = rec.get("extracted_text", "")
            if args.diff:
                item["diff_original_vs_sorted"] = compute_text_diff(
                    str(rec.get("original_order_text", "")),
                    str(rec.get("sorted_text", "")),
                )
            page_results.append(item)

        payload = {
            "input_file": args.input.as_posix(),
            "load_errors": load_errors,
            "schema_check": schema_check,
            "pages": page_results,
        }
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0 if not load_errors else 1

    print(f"JSONL File     : {args.input.as_posix()}")
    print(f"Total Records  : {schema_check['record_count']}")
    print(f"Load Errors    : {len(load_errors)}")
    print(f"Missing Fields : {len(schema_check['missing_required_fields'])}")
    print(f"Duplicate PDF# : {schema_check['duplicate_pdf_pages']}")
    print(f"Missing PDF#   : {schema_check['missing_pdf_pages_in_sequence']}")
    print(f"Dup Printed#   : {schema_check['duplicate_printed_pages']}")

    if args.report.exists():
        try:
            report_data = json.loads(args.report.read_text(encoding="utf-8"))
            print(
                f"Report Status  : {report_data.get('status')} "
                f"(pages={report_data.get('successfully_processed_pages')}/"
                f"{report_data.get('total_pdf_pages')}, "
                f"manual_inspection={report_data.get('pages_requiring_manual_inspection')})"
            )
        except json.JSONDecodeError as exc:
            print(f"Report Warning : could not parse {args.report}: {exc}")

    if not filtered:
        print("No matching pages found.")
        return 1

    printed_any = False
    for rec in filtered:
        indent_issues = detect_indentation_issues(rec)
        suspicious_issues = detect_suspicious_issues(rec)
        if args.issues_only and not (indent_issues or suspicious_issues):
            continue
        printed_any = True
        print()
        print(
            format_page_inspection(
                rec,
                show_metadata=args.metadata,
                show_blocks=args.blocks,
                full_spans=args.full_spans,
                show_diff=args.diff,
                show_diff_extracted=args.diff_extracted,
                show_text=args.text,
            )
        )

    if args.issues_only and not printed_any:
        print("\nNo issues detected across selected pages.")

    return 0 if not load_errors and not schema_check["missing_required_fields"] else 1


if __name__ == "__main__":
    sys.exit(main())

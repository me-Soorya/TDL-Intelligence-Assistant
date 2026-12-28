"""Extraction report generation and summary formatting for TIA Milestone 1."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def make_error_record(
    stage: str,
    error_type: str,
    message: str,
    pdf_page_number: int | None = None,
) -> dict[str, Any]:
    """Create a structured, JSON-serializable extraction error entry."""
    error: dict[str, Any] = {
        "stage": stage,
        "error_type": error_type,
        "message": message,
    }
    if pdf_page_number is not None:
        error["pdf_page_number"] = pdf_page_number
    return error


def build_extraction_report(
    *,
    document_id: str,
    document_name: str,
    edition: str,
    product_scope: str,
    source_file: str,
    extractor_version: str,
    pymupdf_version: str,
    configuration: dict[str, Any],
    total_pdf_pages: int,
    page_records: list[dict[str, Any]],
    extraction_errors: list[dict[str, Any]],
    output_jsonl_path: str,
    report_json_path: str,
    pdf_metadata: dict[str, Any] | None = None,
    document_warnings: list[str] | None = None,
    fatal_error: bool = False,
) -> dict[str, Any]:
    """Aggregate page-level extraction records into a structured JSON report."""
    successful_pages = [
        record for record in page_records if record.get("extraction_status") != "error"
    ]
    failed_page_records = [
        record for record in page_records if record.get("extraction_status") == "error"
    ]

    total_chars = sum(int(r.get("char_count", 0)) for r in successful_pages)
    total_non_ws_chars = sum(
        int(r.get("non_whitespace_char_count", 0)) for r in successful_pages
    )
    total_words = sum(int(r.get("word_count", 0)) for r in successful_pages)
    total_blocks = sum(int(r.get("block_count", 0)) for r in successful_pages)

    pages_with_no_text: list[int] = []
    pages_with_little_or_no_text: list[int] = []
    pages_containing_images: list[int] = []
    image_heavy_pages: list[int] = []
    pages_requiring_manual_inspection: list[int] = []
    pages_with_order_divergence: list[int] = []
    pages_with_suspicious_chars: list[int] = []
    manual_inspection_reasons: dict[str, list[str]] = {}
    printed_page_count = 0

    for record in page_records:
        page_num = int(record["pdf_page_number"])
        warnings = list(record.get("extraction_warnings", []))

        if record.get("printed_page_number") is not None:
            printed_page_count += 1
        if "no_extractable_text" in warnings:
            pages_with_no_text.append(page_num)
            pages_with_little_or_no_text.append(page_num)
        elif "insufficient_text" in warnings:
            pages_with_little_or_no_text.append(page_num)

        if record.get("has_images"):
            pages_containing_images.append(page_num)
        if "image_heavy_page" in warnings or "possible_scanned_page" in warnings:
            image_heavy_pages.append(page_num)
        if "order_divergence_detected" in warnings:
            pages_with_order_divergence.append(page_num)
        if (
            "contains_replacement_chars" in warnings
            or "contains_control_chars" in warnings
            or "contains_pua_chars" in warnings
        ):
            pages_with_suspicious_chars.append(page_num)

        if record.get("requires_manual_inspection"):
            pages_requiring_manual_inspection.append(page_num)
            manual_inspection_reasons[str(page_num)] = warnings

    if fatal_error:
        status = "failed"
    elif extraction_errors or failed_page_records:
        status = "partial_success"
    else:
        status = "success"

    report: dict[str, Any] = {
        "document_id": document_id,
        "document_name": document_name,
        "edition": edition,
        "product_scope": product_scope,
        "source_file": source_file,
        "pdf_metadata": pdf_metadata or {},
        "extractor_version": extractor_version,
        "pymupdf_version": pymupdf_version,
        "extraction_timestamp": datetime.now(timezone.utc).isoformat(),
        "configuration": configuration,
        "status": status,
        "ocr_executed": False,
        "total_pdf_pages": total_pdf_pages,
        "successfully_processed_pages": len(successful_pages),
        "failed_pages": len(failed_page_records),
        "total_extracted_characters": total_chars,
        "total_non_whitespace_characters": total_non_ws_chars,
        "total_words": total_words,
        "total_text_blocks": total_blocks,
        "pages_with_printed_page_number": printed_page_count,
        "pages_with_no_text": sorted(set(pages_with_no_text)),
        "pages_with_little_or_no_text": sorted(set(pages_with_little_or_no_text)),
        "pages_containing_images": sorted(set(pages_containing_images)),
        "image_heavy_pages": sorted(set(image_heavy_pages)),
        "pages_requiring_manual_inspection": sorted(
            set(pages_requiring_manual_inspection)
        ),
        "manual_inspection_reasons": manual_inspection_reasons,
        "pages_with_order_divergence": sorted(set(pages_with_order_divergence)),
        "pages_with_suspicious_chars": sorted(set(pages_with_suspicious_chars)),
        "document_warnings": document_warnings or [],
        "extraction_errors": extraction_errors,
        "output_files": {
            "jsonl_path": output_jsonl_path,
            "report_path": report_json_path,
        },
    }
    return report


def write_extraction_report(report: dict[str, Any], output_path: Path) -> Path:
    """Persist the extraction report as UTF-8 formatted JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="\n") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)
        fh.write("\n")
    return output_path


def format_report_summary(report: dict[str, Any]) -> str:
    """Format a concise human-readable summary of an extraction report."""
    lines = [
        f"Extraction Status : {report['status']}",
        f"Document          : {report['document_name']} ({report['edition']}) [{report['product_scope']}]",
        f"Source File       : {report['source_file']}",
        f"Total PDF Pages   : {report['total_pdf_pages']}",
        f"Processed Pages   : {report['successfully_processed_pages']}",
        f"Failed Pages      : {report['failed_pages']}",
        f"Characters        : {report['total_extracted_characters']} (non-ws: {report['total_non_whitespace_characters']})",
        f"Words             : {report['total_words']}",
        f"Text Blocks       : {report['total_text_blocks']}",
        f"Printed Page IDs  : {report['pages_with_printed_page_number']}",
        f"Low/No Text Pages : {report['pages_with_little_or_no_text']}",
        f"Pages w/ Images   : {report['pages_containing_images']}",
        f"Image-Heavy Pages : {report['image_heavy_pages']}",
        f"Manual Inspection : {report['pages_requiring_manual_inspection']}",
        f"Order Divergence  : {report['pages_with_order_divergence']}",
        f"Suspicious Chars  : {report['pages_with_suspicious_chars']}",
        f"Errors            : {len(report['extraction_errors'])}",
    ]
    if report["extraction_errors"]:
        lines.append("Error Details:")
        for err in report["extraction_errors"]:
            page_info = (
                f" (page {err['pdf_page_number']})" if "pdf_page_number" in err else ""
            )
            lines.append(f"  - [{err['stage']}]{page_info} {err['error_type']}: {err['message']}")
    lines.append(f"JSONL Output      : {report['output_files']['jsonl_path']}")
    lines.append(f"Report Output     : {report['output_files']['report_path']}")
    return "\n".join(lines)

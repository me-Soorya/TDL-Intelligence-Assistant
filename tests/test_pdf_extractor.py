"""Automated tests for TIA Milestone 1 PDF extraction, reporting, and validation."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from ingestion.pdf_extractor import ExtractionConfig, extract_pdf_to_jsonl
from ingestion.validate_extraction import (
    REQUIRED_PAGE_FIELDS,
    check_schema_and_sequence,
    compute_text_diff,
    detect_indentation_issues,
    detect_suspicious_issues,
    load_pages_jsonl,
)
from tests.generate_synthetic_pdfs import generate_all_fixtures


class TestTIAExtractionMilestone1(unittest.TestCase):
    """End-to-end tests using synthetic PDF fixtures."""

    @classmethod
    def setUpClass(cls) -> None:
        cls._temp_dir = tempfile.TemporaryDirectory(prefix="tia_m1_tests_")
        cls.tmp_root = Path(cls._temp_dir.name)
        cls.fixtures = generate_all_fixtures(cls.tmp_root / "fixtures")

    @classmethod
    def tearDownClass(cls) -> None:
        cls._temp_dir.cleanup()

    def _run_extract(
        self,
        pdf_path: Path,
        name: str,
        config: ExtractionConfig | None = None,
    ) -> tuple[dict, Path, Path]:
        jsonl_path = self.tmp_root / "out" / f"{name}.jsonl"
        report_path = self.tmp_root / "out" / f"{name}_report.json"
        report = extract_pdf_to_jsonl(
            pdf_path=pdf_path,
            output_jsonl_path=jsonl_path,
            report_json_path=report_path,
            config=config,
        )
        return report, jsonl_path, report_path

    def test_multi_page_extraction_metadata_and_jsonl_validity(self) -> None:
        report, jsonl_path, report_path = self._run_extract(
            self.fixtures["sample_tdl_manual"], "manual"
        )
        self.assertEqual(report["status"], "success")
        self.assertEqual(report["total_pdf_pages"], 5)
        self.assertEqual(report["successfully_processed_pages"], 5)
        self.assertEqual(report["failed_pages"], 0)
        self.assertFalse(report["ocr_executed"])
        self.assertTrue(jsonl_path.exists())
        self.assertTrue(report_path.exists())

        records, load_errors = load_pages_jsonl(jsonl_path)
        self.assertEqual(load_errors, [])
        self.assertEqual(len(records), 5)

        schema = check_schema_and_sequence(records)
        self.assertEqual(schema["missing_required_fields"], [])
        self.assertEqual(schema["duplicate_pdf_pages"], [])
        self.assertEqual(schema["missing_pdf_pages_in_sequence"], [])

        for idx, rec in enumerate(records, start=1):
            for field in REQUIRED_PAGE_FIELDS:
                self.assertIn(field, rec)
            self.assertEqual(rec["pdf_page_number"], idx)
            self.assertEqual(rec["product_scope"], "Tally.ERP 9")
            self.assertEqual(rec["edition"], "April 2017")
            self.assertEqual(rec["document_name"], "TDL Reference Manual")

        # Verify PDF page numbers are NOT conflated with printed page numbers.
        self.assertIsNone(records[0]["printed_page_number"])
        self.assertEqual(records[1]["printed_page_number"], "i")
        self.assertEqual(records[2]["printed_page_number"], "1")
        self.assertIsNone(records[3]["printed_page_number"])
        self.assertEqual(records[4]["printed_page_number"], "3")

        # Verify original PDF metadata is preserved.
        self.assertIn("title", records[0]["pdf_metadata"])
        self.assertIn("TDL Reference Manual", records[0]["pdf_metadata"]["title"])

    def test_unicode_preservation(self) -> None:
        _, jsonl_path, _ = self._run_extract(
            self.fixtures["sample_tdl_manual"], "unicode"
        )
        records, _ = load_pages_jsonl(jsonl_path)
        page2_text = records[1]["extracted_text"]
        for expected in ("—", "–", "•", "→", "café", "résumé", "Ω", "©", "€", "£", "¥", "±"):
            self.assertIn(expected, page2_text, f"Missing Unicode char: {expected}")

    def test_tdl_syntax_symbols_fonts_and_indentation(self) -> None:
        _, jsonl_path, _ = self._run_extract(
            self.fixtures["sample_tdl_manual"], "tdl_syntax"
        )
        records, _ = load_pages_jsonl(jsonl_path)
        page3 = records[2]
        text = page3["extracted_text"]

        # Exact TDL bracket constructs must be preserved verbatim.
        for construct in (
            "[Report : My Report]",
            "[Form : My Form]",
            "[Part : My Part]",
            "[Line : My Line]",
            "[Field : My Field]",
        ):
            self.assertIn(construct, text)

        # All required TDL special symbols/prefixes must remain untouched.
        for symbol in ("@@", "@", "##", "#", "$$", "$", "+", ";", "!", "*", "_"):
            self.assertIn(symbol, text, f"Missing TDL symbol: {symbol}")

        # Verify geometric indentation was reconstructed (attribute lines indented vs header).
        lines = text.splitlines()
        form_line = next(ln for ln in lines if "Form : My Form" in ln)
        report_line = next(ln for ln in lines if "[Report : My Report]" in ln)
        self.assertGreater(
            len(form_line) - len(form_line.lstrip(" ")),
            len(report_line) - len(report_line.lstrip(" ")),
            f"Expected 'Form : My Form' to be indented relative to header. Got:\n{text}",
        )

        # Verify text blocks, bounding boxes, and font metadata (bold, italic, monospace).
        blocks = page3["text_blocks"]
        self.assertGreater(len(blocks), 0)
        all_spans = [
            sp
            for blk in blocks
            for ln in blk["lines"]
            for sp in ln["spans"]
        ]
        for blk in blocks:
            self.assertEqual(len(blk["bbox"]), 4)
            self.assertLess(blk["bbox"][0], blk["bbox"][2])
            self.assertLess(blk["bbox"][1], blk["bbox"][3])

        self.assertTrue(any(sp["is_bold"] for sp in all_spans), "Expected bold span")
        self.assertTrue(any(sp["is_italic"] for sp in all_spans), "Expected italic span")
        self.assertTrue(any(sp["is_monospace"] for sp in all_spans), "Expected monospace span")
        self.assertGreater(len({sp["size"] for sp in all_spans}), 1, "Expected varied font sizes")

    def test_empty_and_image_heavy_pages_flagged(self) -> None:
        report, jsonl_path, _ = self._run_extract(
            self.fixtures["sample_tdl_manual"], "flags"
        )
        records, _ = load_pages_jsonl(jsonl_path)

        # Page 4 is blank.
        page4 = records[3]
        self.assertEqual(page4["extraction_status"], "empty")
        self.assertIn("no_extractable_text", page4["extraction_warnings"])
        self.assertTrue(page4["requires_manual_inspection"])
        self.assertIn(4, report["pages_with_no_text"])
        self.assertIn(4, report["pages_with_little_or_no_text"])
        self.assertIn(4, report["pages_requiring_manual_inspection"])

        # Page 5 has large image + minimal caption.
        page5 = records[4]
        self.assertTrue(page5["has_images"])
        self.assertGreaterEqual(page5["image_coverage_ratio"], 0.25)
        self.assertIn("image_heavy_page", page5["extraction_warnings"])
        self.assertIn("visual_inspection_recommended_no_ocr", page5["extraction_warnings"])
        self.assertTrue(page5["requires_manual_inspection"])
        self.assertIn(5, report["pages_containing_images"])
        self.assertIn(5, report["image_heavy_pages"])
        self.assertIn(5, report["pages_requiring_manual_inspection"])

    def test_tiny_logo_not_falsely_flagged_image_heavy(self) -> None:
        report, jsonl_path, _ = self._run_extract(
            self.fixtures["sample_tiny_logo"], "tiny_logo"
        )
        records, _ = load_pages_jsonl(jsonl_path)
        self.assertEqual(report["pages_containing_images"], [1])
        self.assertEqual(report["image_heavy_pages"], [])
        self.assertEqual(report["pages_requiring_manual_inspection"], [])
        self.assertFalse(records[0]["requires_manual_inspection"])
        self.assertEqual(records[0]["printed_page_number"], "12")

    def test_out_of_order_text_vs_sorted_text(self) -> None:
        report, jsonl_path, _ = self._run_extract(
            self.fixtures["sample_out_of_order"], "out_of_order"
        )
        records, _ = load_pages_jsonl(jsonl_path)
        rec = records[0]

        # Original stream order has Section B before Section A.
        self.assertLess(
            rec["original_order_text"].index("Section B"),
            rec["original_order_text"].index("Section A"),
        )
        # Geometrically sorted text has Section A before Section B.
        self.assertLess(
            rec["sorted_text"].index("Section A"),
            rec["sorted_text"].index("Section B"),
        )
        self.assertIn("order_divergence_detected", rec["extraction_warnings"])
        self.assertIn(1, report["pages_with_order_divergence"])

        diff = compute_text_diff(rec["original_order_text"], rec["sorted_text"])
        self.assertIn("-Section A", diff)
        self.assertIn("+Section A", diff)

    def test_missing_encrypted_and_corrupted_pdfs_handled_gracefully(self) -> None:
        # Missing file
        missing_report, _, _ = self._run_extract(
            self.tmp_root / "does_not_exist.pdf", "missing"
        )
        self.assertEqual(missing_report["status"], "failed")
        self.assertEqual(missing_report["extraction_errors"][0]["error_type"], "FileNotFoundError")

        # Corrupted file
        corrupt_report, _, _ = self._run_extract(
            self.fixtures["sample_corrupted"], "corrupted"
        )
        self.assertEqual(corrupt_report["status"], "failed")
        self.assertTrue(len(corrupt_report["extraction_errors"]) > 0)

        # Encrypted PDF without password
        locked_report, _, _ = self._run_extract(
            self.fixtures["sample_encrypted"], "encrypted_locked"
        )
        self.assertEqual(locked_report["status"], "failed")
        self.assertEqual(locked_report["extraction_errors"][0]["error_type"], "EncryptedPDFError")

        # Encrypted PDF with valid password
        unlocked_report, unlocked_jsonl, _ = self._run_extract(
            self.fixtures["sample_encrypted"],
            "encrypted_unlocked",
            config=ExtractionConfig(password="tia-secret"),
        )
        self.assertEqual(unlocked_report["status"], "success")
        self.assertEqual(unlocked_report["successfully_processed_pages"], 1)
        self.assertEqual(unlocked_report["configuration"]["password"], "[redacted]")
        records, _ = load_pages_jsonl(unlocked_jsonl)
        self.assertIn("Protected synthetic document", records[0]["extracted_text"])

    def test_validator_diagnostics_and_cli(self) -> None:
        # Verify synthetic damaged record is flagged by indentation and suspicious checks.
        damaged_record = {
            "document_id": "test",
            "document_name": "Test",
            "edition": "April 2017",
            "product_scope": "Tally.ERP 9",
            "pdf_page_number": 1,
            "printed_page_number": None,
            "extracted_text": "[Report : Bad] Form : My Form\n\ufffdgarbled",
            "original_order_text": "[Report : Bad] Form : My Form\ngarbled",
            "sorted_text": "[Report : Bad] Form : My Form\ngarbled",
            "extraction_warnings": ["contains_replacement_chars"],
            "text_blocks": [
                {
                    "block_index": 0,
                    "bbox": [72, 72, 300, 120],
                    "line_count": 2,
                    "char_count": 40,
                    "fonts": [],
                    "lines": [
                        {
                            "indent_px": 24.0,
                            "text": "[Report : Bad] Form : My Form",
                            "original_text": "[Report : Bad] Form : My Form",
                            "spans": [],
                        }
                    ],
                }
            ],
        }
        indent_issues = detect_indentation_issues(damaged_record)
        issue_types = {item["type"] for item in indent_issues}
        self.assertIn("lost_geometric_indent", issue_types)
        self.assertIn("header_merged_with_attribute", issue_types)

        suspicious = detect_suspicious_issues(damaged_record)
        susp_types = {item["type"] for item in suspicious}
        self.assertIn("replacement_char_count", susp_types)

        # Verify validator CLI end-to-end on extracted synthetic manual.
        _, jsonl_path, report_path = self._run_extract(
            self.fixtures["sample_tdl_manual"], "cli_check"
        )
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "ingestion.validate_extraction",
                "--input",
                str(jsonl_path),
                "--report",
                str(report_path),
                "--page",
                "3",
                "--metadata",
                "--blocks",
                "--diff",
                "--json",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        payload = json.loads(proc.stdout)
        self.assertEqual(payload["pages"][0]["pdf_page_number"], 3)
        self.assertEqual(payload["pages"][0]["printed_page_number"], "1")
        self.assertIn("text_blocks", payload["pages"][0])
        self.assertIn("diff_original_vs_sorted", payload["pages"][0])


if __name__ == "__main__":
    unittest.main()

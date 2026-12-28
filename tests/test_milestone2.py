"""Automated tests for TIA Milestone 2: structure, code extraction, PUA, and chunking."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import pymupdf

from ingestion.chunker import ChunkerConfig, build_semantic_chunks, run_chunker
from ingestion.code_extractor import extract_code_examples, run_code_extractor
from ingestion.pdf_extractor import extract_pdf_to_jsonl
from ingestion.pua_normalizer import normalize_blocks_text
from ingestion.structure_parser import build_document_structure, run_structure_parser

REQUIRED_CHUNK_FIELDS = (
    "chunk_id",
    "document_id",
    "document_name",
    "edition",
    "product_scope",
    "section_id",
    "section_title",
    "parent_section_id",
    "content_type",
    "source_pdf_pages",
    "source_printed_pages",
    "source_block_references",
    "raw_content",
    "normalized_content",
)


def _create_milestone2_synthetic_pdf(pdf_path: Path) -> Path:
    """Create a multi-page synthetic PDF exercising Milestone 2 features."""
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open()

    # Page 1: TOC page (printed 'i')
    p1 = doc.new_page(width=595, height=842)
    p1.insert_text((72, 100), "Contents", fontsize=18, fontname="hebo")
    p1.insert_text((72, 140), "TDL Components ............................................................ 1", fontsize=11, fontname="helv")
    p1.insert_text((72, 162), "1. Writing Reports ........................................................ 1", fontsize=11, fontname="helv")
    p1.insert_text((72, 184), "1.1 Field Attributes ...................................................... 2", fontsize=11, fontname="helv")
    p1.insert_text((295, 795), "i", fontsize=10, fontname="helv")

    # Page 2: Section I divider (24pt)
    p2 = doc.new_page(width=595, height=842)
    p2.insert_text((110, 320), "Section I", fontsize=24, fontname="hebo")
    p2.insert_text((110, 365), "TDL Core Language", fontsize=24, fontname="hebo")

    # Page 3 (printed '1'): Chapter + Main Heading + Explanation + Multi-line Code starting near bottom
    p3 = doc.new_page(width=595, height=842)
    p3.insert_text((72, 40), "TDL Components", fontsize=8, fontname="helv")
    p3.insert_text((72, 103), "TDL Components", fontsize=20, fontname="hebo")
    p3.insert_text((72, 150), "1. Writing Reports", fontsize=16, fontname="hebo")
    p3.insert_text(
        (72, 185),
        "A TDL report defines a user interface hierarchy. Notice [Note] in prose is not code.",
        fontsize=11,
        fontname="helv",
    )
    p3.insert_text(
        (72, 210),
        "Paragraph A: TDL definitions describe reports, forms, parts, lines, and fields cleanly in Tally.ERP 9.",
        fontsize=11,
        fontname="helv",
    )
    p3.insert_text(
        (72, 250),
        "Paragraph B: Every TDL definition can be customized using modifiers such as Local, Add, Delete, and Option.",
        fontsize=11,
        fontname="helv",
    )
    p3.insert_text(
        (72, 290),
        "Paragraph C: Collections gather objects from the Tally database and support filtering, sorting, and computing.",
        fontsize=11,
        fontname="helv",
    )
    p3.insert_text(
        (72, 330),
        "Paragraph D: Functions and formulas allow dynamic evaluation using local and global prefixes during report rendering.",
        fontsize=11,
        fontname="helv",
    )
    # Place start of a multi-page code example near the bottom of page 3
    p3.insert_text((72, 560), "Example:", fontsize=11, fontname="hebo")
    p3.insert_text(
        (72, 582),
        "This example creates a custom report with a nested form and field.",
        fontsize=11,
        fontname="helv",
    )
    code_p3 = [
        (0, ";; Report definition spanning pages"),
        (0, "[Report : Sales Summary]"),
        (24, "Form : Sales Form"),
        (0, "[Form : Sales Form]"),
        (24, "Parts : Sales Part"),
    ]
    cy = 620
    for indent_pt, line in code_p3:
        p3.insert_text((72 + indent_pt, cy), line, fontsize=10, fontname="cour")
        cy += 16
    p3.insert_text((295, 795), "1", fontsize=10, fontname="helv")

    # Page 4 (printed '2'): Continuation of code example at top + Subheading 1.1 + Syntax + Table
    p4 = doc.new_page(width=595, height=842)
    p4.insert_text((72, 40), "TDL Components", fontsize=8, fontname="helv")
    code_p4 = [
        (0, "[Part : Sales Part]"),
        (24, "Lines : Sales Line"),
        (0, "[Line : Sales Line]"),
        (24, "Fields : Sales Field"),
        (0, "[Field : Sales Field]"),
        (24, 'Set As : $$LocaleString:$Name + @@Suffix'),
    ]
    cy = 100
    for indent_pt, line in code_p4:
        p4.insert_text((72 + indent_pt, cy), line, fontsize=10, fontname="cour")
        cy += 16

    p4.insert_text((72, 230), "1.1 Field Attributes", fontsize=12, fontname="hebo")
    p4.insert_text((72, 260), "Syntax", fontsize=11, fontname="hebo")
    p4.insert_text((72, 280), "Set As : <Formula Expression>", fontsize=10, fontname="cour")
    p4.insert_text((72, 320), "Table 1.1 Field Modifiers", fontsize=11, fontname="hebo")
    p4.insert_text((72, 345), "Modifier        Purpose                Example", fontsize=10, fontname="helv")
    p4.insert_text((72, 365), "Local           Override attribute     Local : Field : Default", fontsize=10, fontname="helv")
    p4.insert_text((295, 795), "2", fontsize=10, fontname="helv")

    # Page 5 (printed '2' DUPLICATE!): Another section with duplicate printed page number
    p5 = doc.new_page(width=595, height=842)
    p5.insert_text((72, 103), "Appendix", fontsize=20, fontname="hebo")
    p5.insert_text((72, 150), "Object          Method                 Description", fontsize=10, fontname="helv")
    p5.insert_text((72, 170), "Ledger          Name                   Ledger Name", fontsize=10, fontname="helv")
    p5.insert_text((295, 795), "2", fontsize=10, fontname="helv")

    doc.save(str(pdf_path))
    doc.close()
    return pdf_path


class TestMilestone2Pipeline(unittest.TestCase):
    """Comprehensive tests for Milestone 2 structure, code, PUA, and chunking."""

    @classmethod
    def setUpClass(cls) -> None:
        cls._temp_dir = tempfile.TemporaryDirectory(prefix="tia_m2_tests_")
        cls.tmp = Path(cls._temp_dir.name)
        cls.pdf_path = _create_milestone2_synthetic_pdf(cls.tmp / "synthetic_m2.pdf")
        cls.pages_jsonl = cls.tmp / "raw" / "pages.jsonl"
        cls.extract_report = cls.tmp / "meta" / "report.json"
        cls.structure_json = cls.tmp / "meta" / "document_structure.json"
        cls.code_jsonl = cls.tmp / "chunks" / "code_examples.jsonl"
        cls.chunks_dir = cls.tmp / "chunks"

        extract_pdf_to_jsonl(cls.pdf_path, cls.pages_jsonl, cls.extract_report)
        cls.pages = [
            json.loads(ln)
            for ln in cls.pages_jsonl.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        cls.structure = run_structure_parser(cls.pages_jsonl, cls.structure_json)
        cls.code_items = run_code_extractor(cls.pages_jsonl, cls.structure_json, cls.code_jsonl)
        cls.bundles = run_chunker(
            cls.pages_jsonl,
            cls.structure_json,
            cls.chunks_dir,
            config=ChunkerConfig(max_chunk_chars=350, max_chunk_tokens=90),
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls._temp_dir.cleanup()

    def test_heading_nested_sections_toc_and_continuity(self) -> None:
        secs = self.structure["sections"]
        titles = [s["section_title"] for s in secs]
        self.assertGreater(self.structure["toc_entries_detected"], 0)
        self.assertIn("TDL Components", titles)
        self.assertIn("1. Writing Reports", titles)
        self.assertIn("1.1 Field Attributes", titles)
        self.assertIn("Appendix", titles)

        # Repeated running header "TDL Components" must not create extra chapters.
        self.assertEqual(titles.count("TDL Components"), 1)

        by_title = {s["section_title"]: s for s in secs}
        chap = by_title["TDL Components"]
        main_h = by_title["1. Writing Reports"]
        sub_h = by_title["1.1 Field Attributes"]
        app = by_title["Appendix"]

        # Nested parent/child relationships & hierarchy levels
        self.assertEqual(chap["hierarchy_level"], 2)
        self.assertEqual(main_h["hierarchy_level"], 3)
        self.assertEqual(sub_h["hierarchy_level"], 4)
        self.assertEqual(main_h["parent_section_id"], chap["section_id"])
        self.assertEqual(sub_h["parent_section_id"], main_h["section_id"])

        # TOC matching
        self.assertTrue(chap["toc_matched"])
        self.assertTrue(main_h["toc_matched"])
        self.assertTrue(sub_h["toc_matched"])

        # Cross-page continuity & section types
        self.assertEqual(chap["start_pdf_page"], 3)
        self.assertEqual(chap["end_pdf_page"], 4)
        self.assertEqual(app["hierarchy_level"], 1)
        self.assertEqual(app["section_type"], "appendix")

    def test_tdl_code_detection_multiline_indentation_and_cross_page(self) -> None:
        # Prose "[Note]" must NOT be extracted as TDL code.
        all_code_text = "\n".join(c["raw_code"] for c in self.code_items)
        self.assertNotIn("[Note]", all_code_text)

        # Multi-page code example spanning PDF pages 3 and 4
        multi_page_examples = [
            c for c in self.code_items
            if c["code_type"] == "complete_example" and c["source_pdf_pages"] == [3, 4]
        ]
        self.assertEqual(len(multi_page_examples), 1)
        ex = multi_page_examples[0]
        self.assertIn("[Report : Sales Summary]", ex["raw_code"])
        self.assertIn("[Field : Sales Field]", ex["raw_code"])
        self.assertIn(";; Report definition spanning pages", ex["raw_code"])
        self.assertIn("$$LocaleString:$Name + @@Suffix", ex["raw_code"])

        # Indentation preserved on attribute lines
        form_line = next(ln for ln in ex["raw_code"].splitlines() if "Form : Sales Form" in ln)
        self.assertTrue(form_line.startswith("    "))

        # Explanation associated with example
        self.assertIn("custom report with a nested form", ex["associated_explanation"])

        # Syntax template distinguished from complete_example
        syntax_tpls = [c for c in self.code_items if c["code_type"] == "syntax_template"]
        self.assertTrue(any("Set As : <Formula Expression>" in s["raw_code"] for s in syntax_tpls))

    def test_explanation_to_example_shared_ids(self) -> None:
        ex = next(
            c for c in self.bundles["code_examples"]
            if "[Report : Sales Summary]" in c["raw_content"]
        )
        linked_prose = [
            c for c in self.bundles["concepts"]
            if c.get("example_id") == ex["example_id"]
        ]
        self.assertTrue(len(linked_prose) >= 1)
        self.assertEqual(linked_prose[0]["section_id"], ex["section_id"])

    def test_pua_normalization_and_raw_preservation(self) -> None:
        blocks = [
            {
                "block_index": 0,
                "lines": [
                    {
                        "text": "\uf06e\uf020\uf020Report\uf0e0Form\uf070",
                        "space_width": 4.0,
                        "spans": [
                            {"text": "\uf06e\uf020\uf020", "font": "Wingdings-Regular", "bbox": [72, 100, 84, 110]},
                            {"text": "Report", "font": "ArialMT", "bbox": [84, 100, 114, 110]},
                            {"text": "\uf0e0", "font": "Wingdings-Regular", "bbox": [114, 100, 122, 110]},
                            {"text": "Form", "font": "ArialMT", "bbox": [122, 100, 146, 110]},
                            {"text": "\uf070", "font": "Wingdings-Regular", "bbox": [146, 100, 152, 110]},
                        ],
                    }
                ],
            }
        ]
        res = normalize_blocks_text(blocks)
        self.assertIn("\uf06e", res.raw_text)
        self.assertIn("\uf0e0", res.raw_text)
        self.assertEqual(res.normalized_text, "•  Report→Form•")
        self.assertTrue(res.applied)
        self.assertFalse(res.has_unmapped_pua)

        # Non-symbol-font PUA character must NOT be removed/mapped and must flag unmapped_pua.
        unknown_blocks = [
            {
                "block_index": 0,
                "lines": [
                    {
                        "text": "Glyph \ue123 test",
                        "space_width": 4.0,
                        "spans": [
                            {"text": "Glyph \ue123 test", "font": "ArialMT", "bbox": [72, 100, 140, 110]},
                        ],
                    }
                ],
            }
        ]
        res_unknown = normalize_blocks_text(unknown_blocks)
        self.assertEqual(res_unknown.normalized_text, "Glyph \ue123 test")
        self.assertTrue(res_unknown.has_unmapped_pua)
        self.assertEqual(res_unknown.unmapped_pua, {"U+E123": 1})

    def test_duplicate_printed_pages_and_multicolumn_references(self) -> None:
        # Pages 4 and 5 both have printed_page_number == "2", yet PDF pages 4 and 5 remain distinct.
        app_refs = [
            c for c in self.bundles["references"]
            if c["section_title"] == "Appendix"
        ]
        self.assertGreaterEqual(len(app_refs), 1)
        self.assertEqual(app_refs[0]["source_pdf_pages"], [5])
        self.assertEqual(app_refs[0]["source_printed_pages"], ["2"])
        self.assertIn("Ledger", app_refs[0]["normalized_content"])

        # Table on page 4 captured as reference chunk
        p4_refs = [c for c in self.bundles["references"] if 4 in c["source_pdf_pages"]]
        self.assertGreaterEqual(len(p4_refs), 1)

    def test_chunk_metadata_traceability_and_configurable_limits(self) -> None:
        all_chunks = self.bundles["all_chunks"]
        self.assertGreater(len(all_chunks), 0)
        seen_ids = set()
        for chunk in all_chunks:
            for field in REQUIRED_CHUNK_FIELDS:
                self.assertIn(field, chunk)
            self.assertNotIn(chunk["chunk_id"], seen_ids)
            seen_ids.add(chunk["chunk_id"])
            self.assertEqual(chunk["product_scope"], "Tally.ERP 9")
            self.assertTrue(len(chunk["source_pdf_pages"]) >= 1)
            self.assertTrue(len(chunk["source_block_references"]) >= 1)

        # Long prose on page 3 should have been split under max_chunk_chars=350
        p3_concepts = [
            c for c in self.bundles["concepts"]
            if 3 in c["source_pdf_pages"] and "total_parts" in c
        ]
        self.assertTrue(len(p3_concepts) >= 2)
        for c in p3_concepts:
            self.assertLessEqual(c["char_count"], 450)


if __name__ == "__main__":
    unittest.main()

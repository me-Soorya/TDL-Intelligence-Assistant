"""Unit tests for context builder (`llm/context_builder.py`) and system prompt."""

from __future__ import annotations

import unittest

from llm.context_builder import ContextBuilderConfig, build_llm_context
from llm.prompts.system_prompt import build_system_prompt


class TestContextBuilder(unittest.TestCase):
    """Verify token budgeting, deduplication, code preservation, and prompt construction."""

    def test_deduplication_code_preservation_and_token_budget(self) -> None:
        primary = [
            {
                "chunk_id": "code_00008",
                "rank": 1,
                "content_type": "code_example",
                "section_id": "sec_0016",
                "section_title": "3. ‘Hello TDL’ Program",
                "source_pdf_pages": [25],
                "source_printed_pages": ["12"],
                "raw_content": "[Report : First TDL Report]\n   Form : First TDL Form",
                "normalized_content": "[Report : First TDL Report]\n   Form : First TDL Form",
                "associated_explanation": "Displays a welcome message.",
            },
            {
                "chunk_id": "con_00026",
                "rank": 2,
                "content_type": "concept",
                "section_id": "sec_0016",
                "section_title": "3. ‘Hello TDL’ Program",
                "source_pdf_pages": [25],
                "source_printed_pages": ["12"],
                "normalized_content": "This code adds a menu item First TDL.",
                "raw_content": "This code adds a menu item First TDL.",
            },
        ]
        expanded = [
            # Duplicate chunk_id should be removed
            dict(primary[1], expanded_from_chunk_id="code_00008", expansion_reason="shared_example_id"),
            # Huge chunk exceeding tight budget should be skipped rather than truncated
            {
                "chunk_id": "con_huge",
                "expanded_from_chunk_id": "con_00026",
                "expansion_reason": "same_section",
                "content_type": "concept",
                "section_id": "sec_0016",
                "section_title": "3. ‘Hello TDL’ Program",
                "source_pdf_pages": [26],
                "source_printed_pages": ["13"],
                "normalized_content": "Huge text " * 200,
                "raw_content": "Huge text " * 200,
            },
        ]

        built = build_llm_context(
            primary,
            expanded,
            config=ContextBuilderConfig(token_budget=250, max_chunks=10),
        )
        self.assertTrue(built.has_context)
        self.assertEqual(built.duplicates_removed, 1)
        self.assertEqual(built.skipped_for_budget, 1)
        self.assertEqual([c["chunk_id"] for c in built.included_chunks], ["code_00008", "con_00026"])
        self.assertIn("```tdl\n[Report : First TDL Report]\n   Form : First TDL Form\n```", built.context_text)
        self.assertIn("PDF Page(s): 25", built.context_text)

    def test_system_prompt_construction(self) -> None:
        p_code = build_system_prompt("code_generation", has_context=True)
        self.assertIn("Tally.ERP 9", p_code)
        self.assertIn("Complete TDL code generation", p_code)

        p_gap = build_system_prompt("general_tdl_question", has_context=False)
        self.assertIn("No relevant passages were retrieved", p_gap)
        self.assertIn("do NOT cite any manual page numbers", p_gap)


if __name__ == "__main__":
    unittest.main()

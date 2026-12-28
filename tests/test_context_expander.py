"""Tests for metadata-driven ContextExpander."""

from __future__ import annotations

import unittest

from retrieval.context_expander import ContextExpander, ExpansionConfig


class TestContextExpander(unittest.TestCase):
    """Verify example_id association, section context, and duplicate prevention."""

    def test_code_example_expands_linked_explanation_without_duplicates(self) -> None:
        chunks = [
            {
                "chunk_id": "con_parent",
                "content_type": "concept",
                "section_id": "sec_parent",
                "section_title": "TDL Components",
                "parent_section_id": None,
                "source_pdf_pages": [22],
                "source_printed_pages": ["9"],
                "source_block_references": ["p22:b1"],
                "normalized_content": "Overview of TDL components.",
                "raw_content": "Overview of TDL components.",
            },
            {
                "chunk_id": "con_expl",
                "content_type": "concept",
                "section_id": "sec_child",
                "section_title": "Hello TDL",
                "parent_section_id": "sec_parent",
                "example_id": "ex_00008",
                "source_pdf_pages": [25],
                "source_printed_pages": ["12"],
                "source_block_references": ["p25:b7"],
                "normalized_content": "This code adds a menu item First TDL.",
                "raw_content": "This code adds a menu item First TDL.",
            },
            {
                "chunk_id": "code_00008",
                "content_type": "code_example",
                "section_id": "sec_child",
                "section_title": "Hello TDL",
                "parent_section_id": "sec_parent",
                "example_id": "ex_00008",
                "code_id": "code_00008",
                "source_pdf_pages": [25],
                "source_printed_pages": ["12"],
                "source_block_references": ["p25:b8"],
                "normalized_content": "[#Menu : Gateway of Tally]\n   Item : First TDL",
                "raw_content": "[#Menu : Gateway of Tally]\n   Item : First TDL",
            },
        ]
        expander = ContextExpander(chunks=chunks, structure={"sections": []})
        hits = [
            {
                "chunk_id": "code_00008",
                "rank": 1,
                "content_type": "code_example",
                "section_id": "sec_child",
                "parent_section_id": "sec_parent",
                "example_id": "ex_00008",
            }
        ]
        out = expander.expand(
            hits,
            config=ExpansionConfig(max_expanded_per_hit=2, max_total_expanded=4),
        )
        exp_ids = [c["chunk_id"] for c in out["expanded_context"]]
        self.assertIn("con_expl", exp_ids)
        self.assertEqual(len(exp_ids), len(set(exp_ids)))
        self.assertNotIn("code_00008", exp_ids)


if __name__ == "__main__":
    unittest.main()

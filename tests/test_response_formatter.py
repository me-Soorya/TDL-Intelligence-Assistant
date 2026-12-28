"""Unit tests for ResponseFormatter (`llm/response_formatter.py`)."""

from __future__ import annotations

import unittest

from llm.response_formatter import deduplicate_citations, format_final_response


class TestResponseFormatter(unittest.TestCase):
    """Verify citation deduplication, formatting, and unsupported-suggestion notices."""

    def test_citations_formatted_and_deduplicated(self) -> None:
        cits = [
            {
                "section_title": "2. Collections",
                "source_pdf_pages": [80],
                "source_printed_pages": ["69"],
                "needs_manual_review": False,
            },
            {
                "section_title": "2. Collections",
                "source_pdf_pages": [80],
                "source_printed_pages": ["69"],
                "needs_manual_review": False,
            },
        ]
        dedup = deduplicate_citations(cits)
        self.assertEqual(len(dedup), 1)
        out = format_final_response("A Collection groups objects.", cits, has_context=True)
        self.assertIn("Documentation References:", out)
        self.assertIn("[TDL Reference Manual (April 2017, Tally.ERP 9)] 2. Collections — PDF p. 80, Printed p. 69", out)

    def test_missing_context_emits_independent_suggestion_notice(self) -> None:
        out = format_final_response("Custom approach.", [], has_context=False)
        self.assertIn("Additional implementation suggestion", out)
        self.assertNotIn("PDF p.", out)


if __name__ == "__main__":
    unittest.main()

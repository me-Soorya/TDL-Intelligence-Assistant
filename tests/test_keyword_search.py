"""Tests for TDL-aware BM25 lexical retrieval and persistence."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from retrieval.keyword_search import TDLKeywordSearch, tokenize_tdl_text


class TestTDLKeywordSearch(unittest.TestCase):
    """Verify TDL symbol preservation, exact identifier ranking, and persistence."""

    def test_tokenizer_preserves_tdl_symbols_and_definitions(self) -> None:
        sample = (
            "[#Menu : Gateway of Tally]\n"
            "   Add : Key Item : Before : @@locQuit : + \n"
            "   Set As : $$IsEmpty:#MyField + ##PreReqNameVar\n"
            "[Collection : My Collection]\n"
            "   ChildOf : \"Sundry Debtors\"\n"
            "   BelongsTo : Yes"
        )
        toks = tokenize_tdl_text(sample)
        for expected in (
            "$$isempty",
            "$$IsEmpty",
            "@@locquit",
            "@@locQuit",
            "#menu",
            "##prereqnamevar",
            "[collection : my collection]",
            "[collection",
            "set_as",
            "childof",
            "ChildOf",
            "belongsto",
        ):
            self.assertIn(expected, toks)

    def test_exact_identifier_multiword_and_persistence(self) -> None:
        chunks = [
            {
                "chunk_id": "c_prose",
                "content_type": "concept",
                "section_id": "sec_1",
                "section_title": "General Overview",
                "source_pdf_pages": [10],
                "normalized_content": "This general overview explains collections and fields in Tally.",
                "raw_content": "This general overview explains collections and fields in Tally.",
                "needs_manual_review": False,
            },
            {
                "chunk_id": "c_isempty",
                "content_type": "code_example",
                "section_id": "sec_2",
                "section_title": "Line Continuation",
                "source_pdf_pages": [47],
                "normalized_content": "[#Menu : Gateway of Tally]\n   Add : Key Item : Before : @@locQuit : NOT $$IsEmpty:$$SelectedCmps",
                "raw_content": "[#Menu : Gateway of Tally]\n   Add : Key Item : Before : @@locQuit : NOT $$IsEmpty:$$SelectedCmps",
                "needs_manual_review": False,
            },
            {
                "chunk_id": "c_setas",
                "content_type": "syntax",
                "section_id": "sec_3",
                "section_title": "4.2 Attributes",
                "source_pdf_pages": [29],
                "normalized_content": "[Field : My Field]\n   Set As : \"Welcome\"",
                "raw_content": "[Field : My Field]\n   Set As : \"Welcome\"",
                "needs_manual_review": False,
            },
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            idx_dir = Path(tmpdir) / "bm25"
            engine = TDLKeywordSearch(index_dir=idx_dir)
            engine.build_index(chunks, save=True)

            # Reload from disk
            reloaded = TDLKeywordSearch(index_dir=idx_dir)
            self.assertTrue(reloaded.load_index())

            hits_sym = reloaded.search("$$IsEmpty", top_k=3)
            self.assertEqual(hits_sym[0]["chunk_id"], "c_isempty")

            hits_loc = reloaded.search("@@locQuit", top_k=3)
            self.assertEqual(hits_loc[0]["chunk_id"], "c_isempty")

            hits_attr = reloaded.search('Find the "Set As" attribute', top_k=3)
            self.assertEqual(hits_attr[0]["chunk_id"], "c_setas")


if __name__ == "__main__":
    unittest.main()

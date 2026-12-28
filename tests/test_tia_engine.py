"""Unit tests for TIAEngine (`llm/tia_engine.py`)."""

from __future__ import annotations

import unittest
from unittest.mock import MagicMock

from ingestion.embedder import OllamaUnavailableError
from llm.config import TIAConfig
from llm.conversation import ConversationManager
from llm.tia_engine import TIAEngine, classify_query_intent


class TestTIAEngine(unittest.TestCase):
    """Verify intent classification, retrieval-to-LLM pipeline, follow-ups, and fallbacks."""

    def test_intent_classification(self) -> None:
        self.assertEqual(classify_query_intent("What is a Collection in TDL?"), "conceptual_question")
        self.assertEqual(classify_query_intent("Explain $$IsEmpty syntax"), "syntax_lookup")
        self.assertEqual(classify_query_intent("Create a TDL Report for ledgers"), "code_generation")
        self.assertEqual(classify_query_intent("Explain what is wrong with this TDL code"), "debugging")
        self.assertEqual(classify_query_intent("Now modify the previous report to add Parent"), "code_generation")

    def test_end_to_end_ask_followup_and_missing_retrieval(self) -> None:
        mock_retriever = MagicMock()
        mock_retriever.search.return_value = [
            {
                "chunk_id": "con_00251",
                "rank": 1,
                "content_type": "concept",
                "section_id": "sec_0081",
                "section_title": "2. Collections",
                "parent_section_id": "sec_0077",
                "source_pdf_pages": [80],
                "source_printed_pages": ["69"],
                "normalized_content": "A Collection is termed as a group of objects.",
                "raw_content": "A Collection is termed as a group of objects.",
            }
        ]
        mock_expander = MagicMock()
        mock_expander.expand.return_value = {"primary_results": [], "expanded_context": []}

        mock_ollama = MagicMock()
        mock_ollama.chat.side_effect = [
            {"content": "Here is the report:\n```tdl\n[Report : Ledgers]\n```", "model": "qwen2.5-coder:3b"},
            {"content": "Updated with Parent:\n```tdl\n[Report : Ledgers]\n[Field : Parent]\n```", "model": "qwen2.5-coder:3b"},
        ]

        engine = TIAEngine(
            config=TIAConfig(),
            retriever=mock_retriever,
            expander=mock_expander,
            ollama_client=mock_ollama,
            conversation=ConversationManager(),
        )

        r1 = engine.ask("Create a TDL Report displaying ledger names")
        self.assertTrue(r1.has_manual_context)
        self.assertEqual(len(r1.citations), 1)
        self.assertIn("PDF p. 80", r1.formatted_answer)

        # Follow-up must carry prior turn in conversation messages
        r2 = engine.ask("Now modify the previous report to include Parent")
        sent_messages = mock_ollama.chat.call_args_list[1].args[0]
        roles = [m["role"] for m in sent_messages]
        self.assertEqual(roles, ["system", "user", "assistant", "user"])
        self.assertIn("Create a TDL Report displaying ledger names", sent_messages[1]["content"])
        self.assertIn("[Field : Parent]", r2.answer)

    def test_graceful_fallback_when_retrieval_unavailable(self) -> None:
        mock_retriever = MagicMock()
        mock_retriever.search.side_effect = OllamaUnavailableError("Embed down")
        mock_retriever.search_bm25.return_value = []

        mock_expander = MagicMock()
        mock_ollama = MagicMock()
        mock_ollama.chat.return_value = {"content": "General TDL suggestion.", "model": "qwen2.5-coder:3b"}

        engine = TIAEngine(
            config=TIAConfig(),
            retriever=mock_retriever,
            expander=mock_expander,
            ollama_client=mock_ollama,
        )
        res = engine.ask("How do I write a TDL field?")
        self.assertFalse(res.has_manual_context)
        self.assertIsNotNone(res.retrieval_warning)
        self.assertIn("not directly verified", res.formatted_answer)


if __name__ == "__main__":
    unittest.main()

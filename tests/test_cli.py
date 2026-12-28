"""Unit tests for TIA terminal chat CLI (`app/cli.py`)."""

from __future__ import annotations

import io
import unittest
from unittest.mock import MagicMock

from app.cli import handle_slash_command, read_multiline_input, run_chat_loop
from llm.config import TIAConfig
from llm.tia_engine import TIAResponse


class TestTerminalCLI(unittest.TestCase):
    """Verify slash commands, multiline input, and streaming chat loop."""

    def test_slash_commands(self) -> None:
        mock_engine = MagicMock()
        mock_engine.config = TIAConfig()
        mock_engine.check_health.return_value = {"llm": {"reachable": True}}
        mock_engine.ollama_client.check_health.return_value = {
            "model_available": True,
            "installed_models": ["qwen2.5-coder:3b"],
        }
        out = io.StringIO()

        self.assertTrue(handle_slash_command("/clear", mock_engine, out))
        mock_engine.clear_conversation.assert_called_once()

        self.assertTrue(handle_slash_command("/health", mock_engine, out))
        self.assertIn('"reachable": true', out.getvalue())

        self.assertTrue(handle_slash_command("/model", mock_engine, out))
        self.assertIn("qwen2.5-coder:3b", out.getvalue())

        self.assertFalse(handle_slash_command("/exit", mock_engine, out))

    def test_multiline_paste_and_chat_loop_streaming(self) -> None:
        pasted = iter(["/paste", "[Report : MyRpt]", "   Form : MyFrm", "/end"])
        text = read_multiline_input(lambda _: next(pasted))
        self.assertEqual(text, "[Report : MyRpt]\n   Form : MyFrm")

        mock_engine = MagicMock()
        mock_engine.config = TIAConfig()
        resp = TIAResponse(
            query="Explain Collections",
            intent="conceptual_question",
            answer="A Collection holds objects.",
            formatted_answer="A Collection holds objects.",
            citations=[{"section_title": "2. Collections", "source_pdf_pages": [80], "source_printed_pages": ["69"]}],
            has_manual_context=True,
        )
        mock_engine.stream_ask.return_value = iter([
            {"type": "metadata", "intent": "conceptual_question", "has_manual_context": True, "used_context_tokens": 50, "retrieval_warning": None},
            {"type": "token", "text": "A Collection "},
            {"type": "token", "text": "holds objects."},
            {"type": "done", "response": resp},
        ])

        inputs = iter(["Explain Collections", "/exit"])
        out = io.StringIO()
        err = io.StringIO()
        rc = run_chat_loop(mock_engine, input_fn=lambda _: next(inputs), out=out, err=err, stream=True)
        self.assertEqual(rc, 0)
        output_text = out.getvalue()
        self.assertIn("TIA — TDL Intelligence Assistant", output_text)
        self.assertIn("A Collection holds objects.", output_text)
        self.assertIn("PDF p. 80", output_text)


if __name__ == "__main__":
    unittest.main()

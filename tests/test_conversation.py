"""Unit tests for ConversationManager (`llm/conversation.py`)."""

from __future__ import annotations

import unittest

from llm.conversation import ConversationManager


class TestConversationManager(unittest.TestCase):
    """Verify multi-turn history, trimming by turns/tokens, and reset."""

    def test_history_trimming_and_clear(self) -> None:
        conv = ConversationManager(max_turns=2, max_history_tokens=120)
        conv.add_user_message("First question " * 10)
        conv.add_assistant_message("First answer " * 10)
        conv.add_user_message("Second question")
        conv.add_assistant_message("[Report : LedgerRpt]\n   Form : LedgerFrm")
        conv.add_user_message("Third question")
        conv.add_assistant_message("Third answer")

        trimmed = conv.get_trimmed_messages()
        # Most recent messages fit within token budget and max_turns=2
        contents = [m["content"] for m in trimmed]
        self.assertIn("Third answer", contents)
        self.assertIn("Third question", contents)
        self.assertNotIn("First question " * 10, contents)
        self.assertIsNotNone(conv.get_last_assistant_code())

        conv.clear()
        self.assertEqual(conv.message_count, 0)
        self.assertEqual(conv.get_trimmed_messages(), [])


if __name__ == "__main__":
    unittest.main()

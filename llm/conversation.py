"""Multi-turn conversation history manager for TIA Milestone 4."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


def estimate_tokens(text: str) -> int:
    """Deterministic token estimate (~4 characters per token)."""
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


@dataclass
class ConversationTurn:
    """A single user or assistant message in the session history."""

    role: str
    content: str
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def estimated_tokens(self) -> int:
        return estimate_tokens(self.content) + 4


class ConversationManager:
    """Manages multi-turn conversation history separately from retrieved RAG context."""

    def __init__(
        self,
        *,
        max_turns: int = 8,
        max_history_tokens: int = 1200,
    ) -> None:
        self.max_turns = max(1, max_turns)
        self.max_history_tokens = max(100, max_history_tokens)
        self._messages: list[ConversationTurn] = []

    @property
    def message_count(self) -> int:
        return len(self._messages)

    @property
    def turn_count(self) -> int:
        return sum(1 for m in self._messages if m.role == "user")

    def add_user_message(self, content: str, metadata: dict[str, Any] | None = None) -> None:
        cleaned = content.strip()
        if cleaned:
            self._messages.append(
                ConversationTurn(role="user", content=cleaned, metadata=metadata or {})
            )

    def add_assistant_message(self, content: str, metadata: dict[str, Any] | None = None) -> None:
        cleaned = content.strip()
        if cleaned:
            self._messages.append(
                ConversationTurn(role="assistant", content=cleaned, metadata=metadata or {})
            )

    def clear(self) -> None:
        """Reset conversation history."""
        self._messages.clear()

    def get_trimmed_messages(
        self,
        *,
        max_tokens: int | None = None,
        max_turns: int | None = None,
    ) -> list[dict[str, str]]:
        """Return most recent messages trimmed to turn and token budgets."""
        if not self._messages:
            return []

        turn_limit = max_turns if max_turns is not None else self.max_turns
        token_limit = max_tokens if max_tokens is not None else self.max_history_tokens

        # Keep at most `turn_limit` recent user+assistant pairs (2 * turn_limit messages).
        candidate_slice = self._messages[-(turn_limit * 2) :]

        selected: list[ConversationTurn] = []
        used_tokens = 0
        for msg in reversed(candidate_slice):
            msg_tokens = msg.estimated_tokens
            if selected and (used_tokens + msg_tokens > token_limit):
                break
            if not selected and msg_tokens > token_limit:
                # Always keep at least a truncated version of the latest message if huge.
                char_cap = max(120, (token_limit - 4) * 4)
                truncated = msg.content[-char_cap:]
                selected.append(ConversationTurn(role=msg.role, content=truncated))
                break
            selected.append(msg)
            used_tokens += msg_tokens

        selected.reverse()
        return [{"role": m.role, "content": m.content} for m in selected]

    def get_last_assistant_code(self) -> str | None:
        """Return the most recent assistant message if it contains TDL code blocks."""
        for msg in reversed(self._messages):
            if msg.role == "assistant" and ("[" in msg.content and "]" in msg.content):
                return msg.content
        return None

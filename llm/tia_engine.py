"""End-to-end Retrieval-to-LLM orchestration engine for TIA Milestone 4."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Iterator

from ingestion.embedder import EmbedderConfig, OllamaEmbedder, OllamaUnavailableError
from llm.config import TIAConfig
from llm.context_builder import BuiltContext, ContextBuilderConfig, build_llm_context
from llm.conversation import ConversationManager
from llm.ollama_client import OllamaClient, OllamaClientConfig
from llm.prompts.system_prompt import build_system_prompt
from llm.response_formatter import deduplicate_citations, format_final_response
from retrieval.context_expander import ContextExpander, ExpansionConfig
from retrieval.hybrid_retriever import HybridRetriever, HybridSearchConfig

_TDL_SYMBOL_RE = re.compile(r"(?:\$\$|\$@|@@|##|[@#$!]\w|\[[A-Za-z#*!]+)")
_DEBUG_RE = re.compile(
    r"\b(?:debug|error|wrong|fix|bug|issue|not working|fails?|broken|why is)\b",
    re.IGNORECASE,
)
_REFACTOR_RE = re.compile(r"\b(?:refactor|clean up|restructure|modularize|simplify)\b", re.IGNORECASE)
_OPTIMIZE_RE = re.compile(r"\b(?:optimi[sz]e|performance|faster|slow|speed up)\b", re.IGNORECASE)
_EXPLAIN_CODE_RE = re.compile(
    r"\b(?:explain (?:this|the following) code|what does this code|walk through)\b",
    re.IGNORECASE,
)
_CODE_GEN_RE = re.compile(
    r"\b(?:create|write|build|generate|implement|develop|add|modify|update|extend)\b",
    re.IGNORECASE,
)
_EXAMPLE_SEARCH_RE = re.compile(
    r"\b(?:example|examples|sample|show me|retrieve|program)\b",
    re.IGNORECASE,
)
_SYNTAX_RE = re.compile(
    r"\b(?:syntax|attribute|modifier|signature|parameter|usage of|how to use)\b",
    re.IGNORECASE,
)
_CONCEPT_RE = re.compile(
    r"^(?:what is|what are|explain|describe|how do(?:es)?|difference between)\b",
    re.IGNORECASE,
)


def classify_query_intent(query: str) -> str:
    """Deterministic, zero-LLM intent classification for TDL developer queries."""
    q = query.strip()
    has_code_snippet = "[" in q and ":" in q and ("\n" in q or "]" in q)

    if _DEBUG_RE.search(q):
        return "debugging"
    if _REFACTOR_RE.search(q):
        return "code_refactoring"
    if _OPTIMIZE_RE.search(q):
        return "code_optimization"
    if _EXPLAIN_CODE_RE.search(q) or (has_code_snippet and "explain" in q.lower()):
        return "code_explanation"
    if _CODE_GEN_RE.search(q) and not q.lower().startswith(("what ", "how does ", "find ")):
        return "code_generation"
    if _EXAMPLE_SEARCH_RE.search(q) and (
        _TDL_SYMBOL_RE.search(q) or "hello tdl" in q.lower() or "retrieve" in q.lower()
    ):
        return "code_example_search"
    if _SYNTAX_RE.search(q) or _TDL_SYMBOL_RE.search(q):
        return "syntax_lookup"
    if _CONCEPT_RE.search(q):
        return "conceptual_question"
    return "general_tdl_question"


@dataclass
class TIAResponse:
    """Complete structured response returned by `TIAEngine.ask`."""

    query: str
    intent: str
    answer: str
    formatted_answer: str
    citations: list[dict[str, Any]] = field(default_factory=list)
    primary_hits: list[dict[str, Any]] = field(default_factory=list)
    expanded_context: list[dict[str, Any]] = field(default_factory=list)
    used_context_tokens: int = 0
    has_manual_context: bool = False
    retrieval_warning: str | None = None
    model: str = ""


class TIAEngine:
    """Main Retrieval-to-LLM orchestrator for TIA."""

    def __init__(
        self,
        *,
        config: TIAConfig | None = None,
        retriever: HybridRetriever | None = None,
        expander: ContextExpander | None = None,
        ollama_client: OllamaClient | None = None,
        conversation: ConversationManager | None = None,
    ) -> None:
        self.config = config or TIAConfig.from_env()
        self.retriever = retriever or HybridRetriever(
            embedder=OllamaEmbedder(
                EmbedderConfig(
                    model=self.config.embed_model,
                    ollama_host=self.config.ollama_host,
                )
            )
        )
        self.expander = expander or ContextExpander()
        self.ollama_client = ollama_client or OllamaClient(
            OllamaClientConfig(
                model=self.config.llm_model,
                ollama_host=self.config.ollama_host,
                temperature=self.config.temperature,
                top_p=self.config.top_p,
                num_predict=self.config.num_predict,
                num_ctx=self.config.num_ctx,
                request_timeout=self.config.request_timeout,
            )
        )
        self.conversation = conversation or ConversationManager(
            max_turns=self.config.max_history_turns,
            max_history_tokens=self.config.history_token_budget,
        )

    def _select_retrieval_config(self, query: str, intent: str) -> HybridSearchConfig:
        """Select hybrid search parameters based on query intent and TDL symbols."""
        has_tdl_symbol = bool(_TDL_SYMBOL_RE.search(query))
        bm25_w = self.config.bm25_weight
        vec_w = self.config.vector_weight

        if has_tdl_symbol or intent in ("syntax_lookup", "code_example_search", "debugging"):
            bm25_w = max(bm25_w, 1.35)
        elif intent == "conceptual_question":
            vec_w = max(vec_w, 1.15)

        return HybridSearchConfig(
            vector_top_k=self.config.vector_top_k,
            bm25_top_k=self.config.bm25_top_k,
            final_top_k=self.config.final_top_k,
            rrf_k=self.config.rrf_k,
            vector_weight=vec_w,
            bm25_weight=bm25_w,
            include_manual_review=self.config.include_manual_review,
        )

    def _retrieve_and_build_context(
        self, query: str, intent: str
    ) -> tuple[BuiltContext, list[dict[str, Any]], list[dict[str, Any]], str | None]:
        """Run hybrid retrieval + context expansion and assemble budgeted LLM context."""
        search_cfg = self._select_retrieval_config(query, intent)
        retrieval_warning: str | None = None
        primary_hits: list[dict[str, Any]] = []
        expanded_chunks: list[dict[str, Any]] = []

        try:
            res = self.retriever.search(query, config=search_cfg, return_components=False)
            assert isinstance(res, list)
            primary_hits = res
        except (OllamaUnavailableError, RuntimeError) as exc:
            retrieval_warning = f"Retrieval degraded ({exc}); answering from general TDL knowledge."
            # Fall back to BM25-only if embedding service is temporarily unavailable.
            try:
                primary_hits = self.retriever.search_bm25(query, config=search_cfg)
                if primary_hits:
                    retrieval_warning = (
                        "Vector search unavailable; using TDL-aware BM25 lexical results only."
                    )
            except Exception:  # noqa: BLE001
                primary_hits = []

        if primary_hits and self.config.expand_context:
            exp_out = self.expander.expand(
                primary_hits,
                config=ExpansionConfig(
                    enabled=True,
                    max_total_expanded=self.config.max_expanded_chunks,
                ),
            )
            expanded_chunks = exp_out.get("expanded_context", [])

        built = build_llm_context(
            primary_hits,
            expanded_chunks,
            config=ContextBuilderConfig(token_budget=self.config.context_token_budget),
        )
        return built, primary_hits, expanded_chunks, retrieval_warning

    def _prepare_messages(
        self,
        query: str,
        intent: str,
        built_context: BuiltContext,
    ) -> list[dict[str, str]]:
        """Construct the chat message array: system prompt + trimmed history + context + query."""
        system_prompt = build_system_prompt(intent, has_context=built_context.has_context)
        messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]

        # Keep conversation history separate from retrieved document context.
        history = self.conversation.get_trimmed_messages()
        messages.extend(history)

        if built_context.has_context:
            user_content = (
                "Retrieved TDL Reference Manual Context (April 2017, Tally.ERP 9):\n"
                f"{built_context.context_text}\n\n"
                "---\n"
                f"Developer Request:\n{query.strip()}"
            )
        else:
            user_content = query.strip()

        messages.append({"role": "user", "content": user_content})
        return messages

    def ask(self, query: str) -> TIAResponse:
        """Process a developer query end-to-end (non-streaming)."""
        cleaned = query.strip()
        if not cleaned:
            raise ValueError("Query must not be empty.")

        intent = classify_query_intent(cleaned)
        built, primary_hits, expanded_chunks, warning = self._retrieve_and_build_context(
            cleaned, intent
        )
        messages = self._prepare_messages(cleaned, intent, built)
        llm_res = self.ollama_client.chat(messages)
        raw_answer = llm_res["content"]

        # Record clean user query (without injected RAG blob) and assistant reply.
        self.conversation.add_user_message(cleaned)
        self.conversation.add_assistant_message(raw_answer)

        unique_citations = deduplicate_citations(built.citations)
        formatted = format_final_response(
            raw_answer,
            unique_citations,
            has_context=built.has_context,
            append_citations=True,
        )
        return TIAResponse(
            query=cleaned,
            intent=intent,
            answer=raw_answer,
            formatted_answer=formatted,
            citations=unique_citations,
            primary_hits=primary_hits,
            expanded_context=expanded_chunks,
            used_context_tokens=built.used_tokens,
            has_manual_context=built.has_context,
            retrieval_warning=warning,
            model=llm_res.get("model", self.config.llm_model),
        )

    def stream_ask(self, query: str) -> Iterator[dict[str, Any]]:
        """Stream incremental tokens, then emit a final metadata/citation event."""
        cleaned = query.strip()
        if not cleaned:
            raise ValueError("Query must not be empty.")

        intent = classify_query_intent(cleaned)
        built, primary_hits, expanded_chunks, warning = self._retrieve_and_build_context(
            cleaned, intent
        )
        messages = self._prepare_messages(cleaned, intent, built)

        yield {
            "type": "metadata",
            "intent": intent,
            "has_manual_context": built.has_context,
            "used_context_tokens": built.used_tokens,
            "retrieval_warning": warning,
        }

        chunks: list[str] = []
        for token in self.ollama_client.stream_chat(messages):
            chunks.append(token)
            yield {"type": "token", "text": token}

        raw_answer = "".join(chunks)
        self.conversation.add_user_message(cleaned)
        self.conversation.add_assistant_message(raw_answer)

        unique_citations = deduplicate_citations(built.citations)
        formatted = format_final_response(
            raw_answer,
            unique_citations,
            has_context=built.has_context,
            append_citations=True,
        )
        yield {
            "type": "done",
            "response": TIAResponse(
                query=cleaned,
                intent=intent,
                answer=raw_answer,
                formatted_answer=formatted,
                citations=unique_citations,
                primary_hits=primary_hits,
                expanded_context=expanded_chunks,
                used_context_tokens=built.used_tokens,
                has_manual_context=built.has_context,
                retrieval_warning=warning,
                model=self.config.llm_model,
            ),
        }

    def check_health(self) -> dict[str, Any]:
        """Return combined Ollama LLM, embedding model, ChromaDB, and BM25 health."""
        llm_health = self.ollama_client.check_health()
        embed_health = self.ollama_client.check_health(model=self.config.embed_model)
        vec_stats = self.retriever.vector_store.get_stats()
        bm25_stats = self.retriever.keyword_search.get_stats()
        return {
            "llm": llm_health,
            "embeddings": embed_health,
            "vector_store": vec_stats,
            "bm25": bm25_stats,
        }

    def clear_conversation(self) -> None:
        self.conversation.clear()

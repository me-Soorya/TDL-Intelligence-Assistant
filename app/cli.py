"""Interactive terminal chat interface for TIA (TDL Intelligence Assistant)."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Callable, TextIO

from llm.config import TIAConfig
from llm.ollama_client import (
    OllamaConnectionError,
    OllamaGenerationError,
    OllamaModelNotFoundError,
    OllamaTimeoutError,
)
from llm.response_formatter import format_citations_block
from llm.tia_engine import TIAEngine

BANNER = """====================================================================
  TIA — TDL Intelligence Assistant (Tally.ERP 9 | Local Ollama)
  Commands: /clear  /health  /model [name]  /paste  /exit
  Tip: End a line with '\\' or use /paste (end with /end) for multiline code.
===================================================================="""


def read_multiline_input(
    input_fn: Callable[[str], str] = input,
    *,
    prompt: str = "\nYou> ",
) -> str | None:
    """Read single-line or multiline input (via /paste or trailing backslash)."""
    try:
        first = input_fn(prompt)
    except EOFError:
        return None

    stripped = first.strip()
    if stripped == "/paste":
        lines: list[str] = []
        while True:
            try:
                nxt = input_fn("... ")
            except EOFError:
                break
            if nxt.strip() == "/end":
                break
            lines.append(nxt)
        return "\n".join(lines).strip()

    if first.endswith("\\"):
        lines = [first[:-1]]
        while True:
            try:
                nxt = input_fn("... ")
            except EOFError:
                break
            if nxt.endswith("\\"):
                lines.append(nxt[:-1])
            else:
                lines.append(nxt)
                break
        return "\n".join(lines).strip()

    return stripped


def handle_slash_command(
    command_line: str,
    engine: TIAEngine,
    out: TextIO,
) -> bool:
    """Execute a CLI slash command. Returns False if the session should exit."""
    parts = command_line.strip().split(maxsplit=1)
    cmd = parts[0].lower()
    arg = parts[1].strip() if len(parts) > 1 else ""

    if cmd in ("/exit", "/quit"):
        print("Exiting TIA. Goodbye.", file=out)
        return False

    if cmd == "/clear":
        engine.clear_conversation()
        print("Conversation history cleared.", file=out)
        return True

    if cmd == "/health":
        health = engine.check_health()
        print(json.dumps(health, indent=2), file=out)
        return True

    if cmd == "/model":
        if arg:
            engine.config.llm_model = arg
            engine.ollama_client.config.model = arg
            print(f"Switched active LLM model to: {arg}", file=out)
        else:
            health = engine.ollama_client.check_health()
            print(
                f"Active LLM: {engine.config.llm_model} "
                f"(available={health.get('model_available')}, "
                f"installed={health.get('installed_models', [])})",
                file=out,
            )
        return True

    print(
        f"Unknown command '{cmd}'. Available: /clear, /health, /model [name], /paste, /exit",
        file=out,
    )
    return True


def run_chat_loop(
    engine: TIAEngine,
    *,
    input_fn: Callable[[str], str] = input,
    out: TextIO = sys.stdout,
    err: TextIO = sys.stderr,
    stream: bool = True,
) -> int:
    """Run the interactive terminal chat loop."""
    print(BANNER, file=out)
    print(
        f"Active model: {engine.config.llm_model} | "
        f"Embeddings: {engine.config.embed_model} | "
        f"Streaming: {'on' if stream else 'off'}",
        file=out,
    )

    while True:
        user_text = read_multiline_input(input_fn)
        if user_text is None:
            print("\nExiting TIA. Goodbye.", file=out)
            return 0
        if not user_text:
            continue

        if user_text.startswith("/"):
            should_continue = handle_slash_command(user_text, engine, out)
            if not should_continue:
                return 0
            continue

        try:
            if stream:
                final_resp = None
                printed_header = False
                for event in engine.stream_ask(user_text):
                    etype = event.get("type")
                    if etype == "metadata":
                        if event.get("retrieval_warning"):
                            print(f"\n[Notice] {event['retrieval_warning']}", file=err)
                        print(f"\nTIA ({event['intent']})> ", end="", flush=True, file=out)
                        printed_header = True
                    elif etype == "token":
                        print(event["text"], end="", flush=True, file=out)
                    elif etype == "done":
                        final_resp = event["response"]
                if printed_header:
                    print(file=out)
                if final_resp is not None:
                    print(
                        format_citations_block(
                            final_resp.citations,
                            has_context=final_resp.has_manual_context,
                        ),
                        file=out,
                    )
            else:
                resp = engine.ask(user_text)
                if resp.retrieval_warning:
                    print(f"\n[Notice] {resp.retrieval_warning}", file=err)
                print(f"\nTIA ({resp.intent})>\n{resp.formatted_answer}", file=out)
        except (
            OllamaConnectionError,
            OllamaModelNotFoundError,
            OllamaTimeoutError,
            OllamaGenerationError,
            ValueError,
        ) as exc:
            print(f"\n[Error] {exc}", file=err)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="TIA — Local TDL Intelligence Assistant terminal chat."
    )
    parser.add_argument("--no-stream", action="store_true", help="Disable token streaming.")
    parser.add_argument("--model", default=None, help="Override Ollama LLM model name.")
    parser.add_argument("--query", default=None, help="Run a single query and exit.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    cfg = TIAConfig.from_env()
    if args.model:
        cfg.llm_model = args.model
    if args.no_stream:
        cfg.stream = False

    engine = TIAEngine(config=cfg)
    if args.query:
        try:
            resp = engine.ask(args.query)
            print(resp.formatted_answer)
            return 0
        except Exception as exc:  # noqa: BLE001
            print(f"[Error] {exc}", file=sys.stderr)
            return 1

    return run_chat_loop(engine, stream=cfg.stream)


if __name__ == "__main__":
    sys.exit(main())

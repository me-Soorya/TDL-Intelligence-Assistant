"""TDL-aware BM25 lexical retrieval engine for TIA Milestone 3.

Preserves TDL syntax tokens (e.g., `$$IsEmpty`, `@@locQuit`, `#Menu`,
`##PreReqNameVar`, `[Report : My Report]`, `ChildOf`, `Set As`), indexes
multiple weighted fields (full normalized content, extracted TDL identifiers,
section titles, and code definitions), and persists the lexical index locally.
"""

from __future__ import annotations

import argparse
import json
import pickle
import re
import sys
from pathlib import Path
from typing import Any

from rank_bm25 import BM25Okapi

DEFAULT_CHUNKS_PATH = Path("knowledge_base/chunks/all_chunks.jsonl")
DEFAULT_BM25_DIR = Path("knowledge_base/indexes/bm25")
BM25_INDEX_VERSION = "1.0.0"

# Patterns for extracting TDL-specific technical tokens without stripping symbols.
_TDL_DEF_HEADER_TOKEN_RE = re.compile(
    r"\[(?:[#*!]*\s*)?[A-Za-z_][A-Za-z0-9 _-]*\s*:[^\]]*\]"
)
_TDL_DEF_KIND_RE = re.compile(
    r"\[(?:[#*!]*\s*)?([A-Za-z_][A-Za-z0-9_-]*)\s*:"
)
_TDL_PREFIX_IDENT_RE = re.compile(r"(?:\$\$|\$@|@@|##|[@#$!])[A-Za-z_][A-Za-z0-9_]*")
_TDL_ATTR_PHRASE_RE = re.compile(
    r"(?:^|\n)\s*([A-Za-z][A-Za-z0-9 ]{1,25}?)\s*:", re.MULTILINE
)
_QUOTED_STRING_RE = re.compile(r'["\u201c]([^"\u201d\n]{2,50})["\u201d]')
_GENERAL_TOKEN_RE = re.compile(
    r"(?:\$\$|\$@|@@|##|[@#$!])?[A-Za-z0-9_]+(?:[-.:/][A-Za-z0-9_]+)*"
)


def tokenize_tdl_text(text: str) -> list[str]:
    """Tokenize text while preserving TDL symbols, bracketed definitions, and phrases.

    Emits lowercase tokens for case-insensitive matching alongside exact-case
    technical identifiers (e.g., `$$IsEmpty`, `ChildOf`, `#Menu`) so exact-case
    and symbol-prefixed queries rank higher than ordinary English prose.
    """
    if not text:
        return []

    tokens: list[str] = []

    # 1. Preserve full bracketed definition headers and their `[Kind` prefix.
    for m in _TDL_DEF_HEADER_TOKEN_RE.finditer(text):
        header = " ".join(m.group(0).split())
        tokens.append(header.lower())
        kind_m = _TDL_DEF_KIND_RE.match(header)
        if kind_m:
            kind_tok = f"[{kind_m.group(1).lower()}"
            tokens.append(kind_tok)
            tokens.append(f"[{kind_m.group(1)}")

    # 2. Preserve symbol-prefixed identifiers (`$$IsEmpty`, `@@locQuit`, `#Menu`, `##Var`).
    for m in _TDL_PREFIX_IDENT_RE.finditer(text):
        ident = m.group(0)
        tokens.append(ident.lower())
        if ident != ident.lower():
            tokens.append(ident)

    # 3. Preserve multi-word attribute names before `:` (e.g., `Set As` -> `set_as`).
    for m in _TDL_ATTR_PHRASE_RE.finditer(text):
        phrase = " ".join(m.group(1).split())
        if " " in phrase:
            joined = phrase.lower().replace(" ", "_")
            tokens.append(joined)
            tokens.append(phrase.replace(" ", "_"))

    # 4. Preserve short quoted strings as phrase tokens.
    for m in _QUOTED_STRING_RE.finditer(text):
        q = " ".join(m.group(1).split())
        if q:
            tokens.append(f'"{q.lower()}"')

    # 5. General tokens (keeping leading TDL symbols attached).
    for m in _GENERAL_TOKEN_RE.finditer(text):
        tok = m.group(0)
        lower_tok = tok.lower()
        tokens.append(lower_tok)
        # Keep exact-case CamelCase / prefixed tokens as extra exact signals.
        if tok != lower_tok and (
            tok[0] in "$@#!" or any(ch.isupper() for ch in tok[1:])
        ):
            tokens.append(tok)

    return tokens


def extract_tdl_identifiers(text: str) -> list[str]:
    """Extract dedicated TDL identifiers, definitions, and attribute phrases."""
    idents: list[str] = []
    for m in _TDL_PREFIX_IDENT_RE.finditer(text):
        tok = m.group(0)
        idents.append(tok.lower())
        if tok != tok.lower():
            idents.append(tok)

    for m in _TDL_DEF_HEADER_TOKEN_RE.finditer(text):
        header = " ".join(m.group(0).split())
        idents.append(header.lower())
        kind_m = _TDL_DEF_KIND_RE.match(header)
        if kind_m:
            idents.append(f"[{kind_m.group(1).lower()}")

    for m in _TDL_ATTR_PHRASE_RE.finditer(text):
        phrase = " ".join(m.group(1).split())
        if " " in phrase:
            idents.append(phrase.lower().replace(" ", "_"))
        else:
            idents.append(phrase.lower())

    return idents


def tokenize_query(query: str) -> tuple[list[str], list[str]]:
    """Tokenize a user query into (general_tokens, exact_tdl_identifiers).

    Detects multi-word quoted or known attribute phrases (e.g. "Set As") as well
    as symbol-prefixed identifiers and CamelCase TDL terms.
    """
    tokens = tokenize_tdl_text(query)
    # Also detect consecutive capitalized words like "Set As" or "Gateway of Tally"
    # and quoted phrases like "Set As" -> "set_as".
    for m in _QUOTED_STRING_RE.finditer(query):
        phrase = " ".join(m.group(1).split())
        if " " in phrase:
            tokens.append(phrase.lower().replace(" ", "_"))
            tokens.append(phrase.replace(" ", "_"))

    # Common TDL two-word attribute pattern in unquoted queries (e.g., "Set As").
    for m in re.finditer(r"\b([A-Z][a-z]+)\s+([A-Z][a-z]+)\b", query):
        joined = f"{m.group(1)}_{m.group(2)}"
        tokens.append(joined.lower())
        tokens.append(joined)

    ident_tokens: list[str] = []
    for tok in tokens:
        if (
            tok.startswith(("$$", "@@", "##", "$", "@", "#", "[", '"'))
            or "_" in tok
            or any(ch.isupper() for ch in tok[1:])
        ):
            ident_tokens.append(tok)

    return tokens, ident_tokens


class TDLKeywordSearch:
    """Persistent multi-field TDL-aware BM25 keyword search index."""

    def __init__(self, index_dir: Path = DEFAULT_BM25_DIR) -> None:
        self.index_dir = Path(index_dir)
        self.index_file = self.index_dir / "bm25_index.pkl"
        self.meta_file = self.index_dir / "bm25_metadata.json"

        self.chunk_ids: list[str] = []
        self.chunk_records: dict[str, dict[str, Any]] = {}
        self.bm25_content: BM25Okapi | None = None
        self.bm25_identifiers: BM25Okapi | None = None
        self.bm25_titles: BM25Okapi | None = None
        self.bm25_definitions: BM25Okapi | None = None

    @property
    def is_loaded(self) -> bool:
        return self.bm25_content is not None and len(self.chunk_ids) > 0

    def build_index(
        self,
        chunks: list[dict[str, Any]],
        *,
        save: bool = True,
    ) -> dict[str, Any]:
        """Build multi-field BM25 indexes from chunk dictionaries."""
        self.chunk_ids = []
        self.chunk_records = {}

        content_corpus: list[list[str]] = []
        ident_corpus: list[list[str]] = []
        title_corpus: list[list[str]] = []
        def_corpus: list[list[str]] = []

        for chunk in chunks:
            cid = chunk["chunk_id"]
            text = str(chunk.get("normalized_content") or chunk.get("raw_content") or "")
            raw_text = str(chunk.get("raw_content") or text)
            sec_title = str(chunk.get("section_title") or "")
            code_title = str(chunk.get("title") or "")

            c_toks = tokenize_tdl_text(text) or ["__empty__"]
            i_toks = extract_tdl_identifiers(raw_text) or ["__none__"]
            t_toks = tokenize_tdl_text(f"{sec_title} {code_title}".strip()) or ["__none__"]

            def_headers = [
                " ".join(m.group(0).split()).lower()
                for m in _TDL_DEF_HEADER_TOKEN_RE.finditer(raw_text)
            ]
            # Include bracketed kind tokens like `[report`, `[collection`
            for m in _TDL_DEF_KIND_RE.finditer(raw_text):
                def_headers.append(f"[{m.group(1).lower()}")
            d_toks = def_headers or ["__none__"]

            self.chunk_ids.append(cid)
            self.chunk_records[cid] = chunk
            content_corpus.append(c_toks)
            ident_corpus.append(i_toks)
            title_corpus.append(t_toks)
            def_corpus.append(d_toks)

        self.bm25_content = BM25Okapi(content_corpus)
        self.bm25_identifiers = BM25Okapi(ident_corpus)
        self.bm25_titles = BM25Okapi(title_corpus)
        self.bm25_definitions = BM25Okapi(def_corpus)

        stats = {
            "index_version": BM25_INDEX_VERSION,
            "indexed_chunks": len(self.chunk_ids),
            "tokenizer": "tdl_aware_v1",
            "fields": ["content", "identifiers", "section_titles", "code_definitions"],
            "index_file": self.index_file.as_posix(),
        }
        if save:
            self.save_index(stats)
        return stats

    def build_from_jsonl(
        self,
        chunks_path: Path = DEFAULT_CHUNKS_PATH,
        *,
        save: bool = True,
    ) -> dict[str, Any]:
        if not chunks_path.exists():
            raise FileNotFoundError(f"Chunks JSONL not found: {chunks_path}")
        chunks: list[dict[str, Any]] = []
        with chunks_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    chunks.append(json.loads(line))
        return self.build_index(chunks, save=save)

    def save_index(self, metadata: dict[str, Any] | None = None) -> None:
        self.index_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "index_version": BM25_INDEX_VERSION,
            "chunk_ids": self.chunk_ids,
            "chunk_records": self.chunk_records,
            "bm25_content": self.bm25_content,
            "bm25_identifiers": self.bm25_identifiers,
            "bm25_titles": self.bm25_titles,
            "bm25_definitions": self.bm25_definitions,
        }
        with self.index_file.open("wb") as fh:
            pickle.dump(payload, fh, protocol=pickle.HIGHEST_PROTOCOL)

        meta = metadata or {
            "index_version": BM25_INDEX_VERSION,
            "indexed_chunks": len(self.chunk_ids),
        }
        with self.meta_file.open("w", encoding="utf-8", newline="\n") as fh:
            json.dump(meta, fh, indent=2, ensure_ascii=False)
            fh.write("\n")

    def load_index(self) -> bool:
        """Load persisted BM25 index from disk. Returns False if missing/stale."""
        if not self.index_file.exists():
            return False
        with self.index_file.open("rb") as fh:
            payload = pickle.load(fh)
        if payload.get("index_version") != BM25_INDEX_VERSION:
            return False
        self.chunk_ids = payload["chunk_ids"]
        self.chunk_records = payload["chunk_records"]
        self.bm25_content = payload["bm25_content"]
        self.bm25_identifiers = payload["bm25_identifiers"]
        self.bm25_titles = payload["bm25_titles"]
        self.bm25_definitions = payload["bm25_definitions"]
        return True

    def get_chunk(self, chunk_id: str) -> dict[str, Any] | None:
        return self.chunk_records.get(chunk_id)

    def get_stats(self) -> dict[str, Any]:
        meta: dict[str, Any] = {}
        if self.meta_file.exists():
            meta = json.loads(self.meta_file.read_text(encoding="utf-8"))
        return {
            "index_version": BM25_INDEX_VERSION,
            "index_exists": self.index_file.exists(),
            "loaded": self.is_loaded,
            "indexed_chunks": len(self.chunk_ids) if self.is_loaded else meta.get("indexed_chunks", 0),
            "index_dir": self.index_dir.as_posix(),
            "metadata": meta,
        }

    def search(
        self,
        query: str,
        *,
        top_k: int = 10,
        content_types: list[str] | None = None,
        section_ids: list[str] | None = None,
        include_manual_review: bool = True,
    ) -> list[dict[str, Any]]:
        """Search multi-field BM25 indexes and return ranked chunk hits."""
        if not self.is_loaded:
            if not self.load_index():
                raise RuntimeError(
                    f"BM25 index not found at {self.index_file}. Run rebuild first."
                )

        assert self.bm25_content is not None
        assert self.bm25_identifiers is not None
        assert self.bm25_titles is not None
        assert self.bm25_definitions is not None

        q_tokens, ident_tokens = tokenize_query(query)
        if not q_tokens:
            return []

        content_scores = self.bm25_content.get_scores(q_tokens)
        ident_scores = (
            self.bm25_identifiers.get_scores(ident_tokens)
            if ident_tokens
            else [0.0] * len(self.chunk_ids)
        )
        title_scores = self.bm25_titles.get_scores(q_tokens)
        def_query_toks = [t for t in q_tokens if t.startswith("[")]
        def_scores = (
            self.bm25_definitions.get_scores(def_query_toks)
            if def_query_toks
            else [0.0] * len(self.chunk_ids)
        )

        # Combine weighted field scores so exact identifiers & definitions outrank common prose.
        scored: list[tuple[float, str]] = []
        allowed_types = set(content_types) if content_types else None
        allowed_secs = set(section_ids) if section_ids else None

        for idx, cid in enumerate(self.chunk_ids):
            rec = self.chunk_records[cid]
            if allowed_types and rec.get("content_type") not in allowed_types:
                continue
            if allowed_secs and rec.get("section_id") not in allowed_secs:
                continue
            if not include_manual_review and rec.get("needs_manual_review"):
                continue

            combined = (
                float(content_scores[idx]) * 1.0
                + float(ident_scores[idx]) * 2.2
                + float(title_scores[idx]) * 1.3
                + float(def_scores[idx]) * 2.5
            )
            if combined > 0.0:
                scored.append((combined, cid))

        scored.sort(key=lambda item: (-item[0], item[1]))
        results: list[dict[str, Any]] = []
        for rank, (score, cid) in enumerate(scored[:top_k], start=1):
            rec = self.chunk_records[cid]
            results.append(
                {
                    "chunk_id": cid,
                    "rank": rank,
                    "bm25_score": round(score, 4),
                    "record": rec,
                }
            )
        return results


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build or query TIA TDL-aware BM25 index.")
    parser.add_argument("--chunks", type=Path, default=DEFAULT_CHUNKS_PATH)
    parser.add_argument("--index-dir", type=Path, default=DEFAULT_BM25_DIR)
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--query", type=str, default=None)
    parser.add_argument("--top-k", type=int, default=5)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    engine = TDLKeywordSearch(index_dir=args.index_dir)
    if args.rebuild or not engine.load_index():
        stats = engine.build_from_jsonl(args.chunks, save=True)
        print("Built BM25 index:", json.dumps(stats))
    if args.query:
        hits = engine.search(args.query, top_k=args.top_k)
        for h in hits:
            rec = h["record"]
            print(
                f"#{h['rank']} score={h['bm25_score']} {h['chunk_id']} "
                f"[{rec['content_type']}] {rec['section_title']!r} p.{rec['source_pdf_pages']}"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())

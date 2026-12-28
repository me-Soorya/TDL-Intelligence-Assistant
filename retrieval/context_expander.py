"""Metadata-driven context expansion for retrieved TDL chunks."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_CHUNKS_PATH = Path("knowledge_base/chunks/all_chunks.jsonl")
DEFAULT_STRUCTURE_PATH = Path("knowledge_base/metadata/document_structure.json")


@dataclass
class ExpansionConfig:
    """Configurable limits for metadata-based context expansion."""

    enabled: bool = True
    max_expanded_per_hit: int = 2
    max_total_expanded: int = 8
    max_expanded_chars: int = 4000
    include_parent_context: bool = True


class ContextExpander:
    """Expands retrieved hits using section, parent-section, and example_id links."""

    def __init__(
        self,
        *,
        chunks: list[dict[str, Any]] | None = None,
        structure: dict[str, Any] | None = None,
        chunks_path: Path = DEFAULT_CHUNKS_PATH,
        structure_path: Path = DEFAULT_STRUCTURE_PATH,
    ) -> None:
        if chunks is None:
            chunks = []
            if chunks_path.exists():
                with chunks_path.open("r", encoding="utf-8") as fh:
                    for line in fh:
                        if line.strip():
                            chunks.append(json.loads(line))
        if structure is None and structure_path.exists():
            structure = json.loads(structure_path.read_text(encoding="utf-8"))

        self.chunks_by_id: dict[str, dict[str, Any]] = {}
        self.chunks_by_section: dict[str, list[dict[str, Any]]] = {}
        self.chunks_by_example: dict[str, list[dict[str, Any]]] = {}
        self.chunk_order: dict[str, int] = {}

        for idx, rec in enumerate(chunks):
            cid = rec["chunk_id"]
            self.chunks_by_id[cid] = rec
            self.chunk_order[cid] = idx
            sec_id = rec.get("section_id")
            if sec_id:
                self.chunks_by_section.setdefault(sec_id, []).append(rec)
            ex_id = rec.get("example_id")
            if ex_id:
                self.chunks_by_example.setdefault(ex_id, []).append(rec)
            for rel_ex in rec.get("related_example_ids", []) or []:
                self.chunks_by_example.setdefault(rel_ex, []).append(rec)

        self.sections_by_id: dict[str, dict[str, Any]] = {
            s["section_id"]: s for s in (structure or {}).get("sections", [])
        }

    def _neighbors_in_section(
        self,
        chunk_id: str,
        section_id: str | None,
        *,
        preferred_types: tuple[str, ...] | None = None,
    ) -> list[dict[str, Any]]:
        if not section_id:
            return []
        sec_chunks = self.chunks_by_section.get(section_id, [])
        pos = None
        for i, c in enumerate(sec_chunks):
            if c["chunk_id"] == chunk_id:
                pos = i
                break

        candidates: list[tuple[int, dict[str, Any]]] = []
        for i, c in enumerate(sec_chunks):
            if c["chunk_id"] == chunk_id:
                continue
            if preferred_types and c.get("content_type") not in preferred_types:
                continue
            dist = abs(i - pos) if pos is not None else i
            candidates.append((dist, c))

        candidates.sort(key=lambda item: (item[0], item[1]["chunk_id"]))
        return [c for _, c in candidates]

    def _parent_section_intro(self, parent_section_id: str | None) -> list[dict[str, Any]]:
        if not parent_section_id:
            return []
        parent_chunks = self.chunks_by_section.get(parent_section_id, [])
        return [
            c for c in parent_chunks if c.get("content_type") in ("concept", "syntax")
        ][:1]

    def _candidates_for_hit(
        self,
        hit: dict[str, Any],
        config: ExpansionConfig,
    ) -> list[tuple[dict[str, Any], str]]:
        """Select candidate related chunks with explicit provenance reason."""
        cid = hit["chunk_id"]
        ctype = hit.get("content_type")
        sec_id = hit.get("section_id")
        parent_sec_id = hit.get("parent_section_id")
        ex_id = hit.get("example_id")
        results: list[tuple[dict[str, Any], str]] = []

        if ctype == "concept":
            for c in self._neighbors_in_section(cid, sec_id, preferred_types=("concept", "syntax")):
                results.append((c, "same_section_concept_context"))
            if config.include_parent_context:
                for c in self._parent_section_intro(parent_sec_id):
                    results.append((c, "parent_section_context"))

        elif ctype == "syntax":
            if ex_id:
                for c in self.chunks_by_example.get(ex_id, []):
                    if c["chunk_id"] != cid:
                        results.append((c, "linked_example_id"))
            for c in self._neighbors_in_section(cid, sec_id, preferred_types=("syntax", "concept", "code_example")):
                results.append((c, "same_section_syntax_context"))

        elif ctype == "code_example":
            if ex_id:
                for c in self.chunks_by_example.get(ex_id, []):
                    if c["chunk_id"] != cid:
                        results.append((c, "shared_example_id_explanation"))
            for c in self._neighbors_in_section(cid, sec_id, preferred_types=("concept", "syntax")):
                results.append((c, "same_section_explanation"))
            if config.include_parent_context:
                for c in self._parent_section_intro(parent_sec_id):
                    results.append((c, "parent_section_context"))

        else:
            for c in self._neighbors_in_section(cid, sec_id):
                results.append((c, "same_section_reference_context"))

        return results

    def expand(
        self,
        hits: list[dict[str, Any]],
        *,
        config: ExpansionConfig | None = None,
    ) -> dict[str, Any]:
        """Return original ranked hits alongside deduplicated expanded context chunks."""
        cfg = config or ExpansionConfig()
        if not cfg.enabled or not hits:
            return {
                "primary_results": hits,
                "expanded_context": [],
                "stats": {
                    "primary_count": len(hits),
                    "expanded_count": 0,
                    "expanded_chars": 0,
                    "duplicates_prevented": 0,
                },
            }

        seen_ids: set[str] = {h["chunk_id"] for h in hits}
        expanded_context: list[dict[str, Any]] = []
        total_chars = 0
        duplicates_prevented = 0

        for hit in hits:
            if len(expanded_context) >= cfg.max_total_expanded:
                break
            added_for_hit = 0
            for cand, reason in self._candidates_for_hit(hit, cfg):
                if added_for_hit >= cfg.max_expanded_per_hit:
                    break
                if len(expanded_context) >= cfg.max_total_expanded:
                    break

                cand_id = cand["chunk_id"]
                if cand_id in seen_ids:
                    duplicates_prevented += 1
                    continue

                cand_text = str(cand.get("normalized_content") or cand.get("raw_content") or "")
                if total_chars + len(cand_text) > cfg.max_expanded_chars and expanded_context:
                    continue

                seen_ids.add(cand_id)
                total_chars += len(cand_text)
                added_for_hit += 1
                expanded_context.append(
                    {
                        "chunk_id": cand_id,
                        "expanded_from_chunk_id": hit["chunk_id"],
                        "expanded_from_rank": hit.get("rank"),
                        "expansion_reason": reason,
                        "content_type": cand.get("content_type"),
                        "normalized_content": cand.get("normalized_content", ""),
                        "raw_content": cand.get("raw_content", ""),
                        "section_id": cand.get("section_id"),
                        "section_title": cand.get("section_title"),
                        "parent_section_id": cand.get("parent_section_id"),
                        "source_pdf_pages": cand.get("source_pdf_pages", []),
                        "source_printed_pages": cand.get("source_printed_pages", []),
                        "source_block_references": cand.get("source_block_references", []),
                        "example_id": cand.get("example_id"),
                        "code_id": cand.get("code_id"),
                        "needs_manual_review": bool(cand.get("needs_manual_review", False)),
                    }
                )

        return {
            "primary_results": hits,
            "expanded_context": expanded_context,
            "stats": {
                "primary_count": len(hits),
                "expanded_count": len(expanded_context),
                "expanded_chars": total_chars,
                "duplicates_prevented": duplicates_prevented,
            },
        }

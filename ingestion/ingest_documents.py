"""Multi-document ingestion runner to expand TIA's knowledge base incrementally.

Extracts, structure-parses, and chunks newly added PDFs in `document/source/`
with globally unique, document-prefixed IDs, merges them with the existing
`knowledge_base/chunks/all_chunks.jsonl` (without altering existing chunks),
and leaves incremental embedding + BM25 rebuild ready to run.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ingestion.chunker import build_semantic_chunks
from ingestion.pdf_extractor import ExtractionConfig, extract_pdf_to_jsonl
from ingestion.structure_parser import run_structure_parser

SOURCE_DIR = Path("document/source")
RAW_DIR = Path("knowledge_base/raw")
METADATA_DIR = Path("knowledge_base/metadata")
CHUNKS_DIR = Path("knowledge_base/chunks")


@dataclass(frozen=True)
class DocumentSpec:
    filename: str
    document_id: str
    document_name: str
    edition: str
    product_scope: str
    id_prefix: str


KNOWN_NEW_DOCUMENTS: list[DocumentSpec] = [
    DocumentSpec(
        filename="Tally.ERP 9 - Integration Capabilities.pdf",
        document_id="tally_erp9_integration_capabilities",
        document_name="Tally.ERP 9 - Integration Capabilities",
        edition="2012",
        product_scope="Tally.ERP 9",
        id_prefix="integ",
    ),
    DocumentSpec(
        filename="TDL Enhancements in TallyPrime Release 1.0-DRAFT.pdf",
        document_id="tdl_enhancements_tallyprime_1_0",
        document_name="TDL Enhancements in TallyPrime Release 1.0 (Draft)",
        edition="Release 1.0 Draft",
        product_scope="TallyPrime",
        id_prefix="tp10",
    ),
    DocumentSpec(
        filename="User Manual -auto back up.pdf",
        document_id="user_manual_auto_backup",
        document_name="User Manual - Auto Backup",
        edition="2017",
        product_scope="Tally.ERP 9",
        id_prefix="autobak",
    ),
]


def _slugify(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def _prefix_structure(structure: dict[str, Any], prefix: str) -> dict[str, Any]:
    for sec in structure.get("sections", []):
        sec["section_id"] = f"{prefix}_{sec['section_id']}"
        if sec.get("parent_section_id"):
            sec["parent_section_id"] = f"{prefix}_{sec['parent_section_id']}"
        sec["children_ids"] = [f"{prefix}_{cid}" for cid in sec.get("children_ids", [])]
    return structure


def _prefix_chunk(chunk: dict[str, Any], prefix: str) -> dict[str, Any]:
    chunk["chunk_id"] = f"{prefix}_{chunk['chunk_id']}"
    if chunk.get("code_id"):
        chunk["code_id"] = f"{prefix}_{chunk['code_id']}"
    if chunk.get("example_id"):
        chunk["example_id"] = f"{prefix}_{chunk['example_id']}"
    if chunk.get("related_example_ids"):
        chunk["related_example_ids"] = [
            f"{prefix}_{eid}" for eid in chunk["related_example_ids"]
        ]
    return chunk


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                records.append(json.loads(line))
    return records


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False))
            fh.write("\n")


def ingest_additional_documents(specs: list[DocumentSpec] | None = None) -> dict[str, Any]:
    """Extract, structure-parse, chunk, and merge new PDFs into all_chunks.jsonl."""
    targets = specs or KNOWN_NEW_DOCUMENTS

    # Preserve existing base manual chunks verbatim (filtering out any prior run of these doc_ids).
    target_doc_ids = {s.document_id for s in targets}
    existing_all = [
        c for c in _load_jsonl(CHUNKS_DIR / "all_chunks.jsonl")
        if c.get("document_id") not in target_doc_ids
    ]

    added_chunks: list[dict[str, Any]] = []
    per_doc_stats: list[dict[str, Any]] = []

    for spec in targets:
        pdf_path = SOURCE_DIR / spec.filename
        if not pdf_path.exists():
            print(f"[Skip] Not found: {pdf_path}")
            continue

        raw_jsonl = RAW_DIR / f"{spec.document_id}_pages.jsonl"
        report_json = METADATA_DIR / f"{spec.document_id}_extraction_report.json"
        struct_json = METADATA_DIR / f"{spec.document_id}_structure.json"
        doc_chunks_jsonl = CHUNKS_DIR / f"{spec.document_id}_chunks.jsonl"

        ext_cfg = ExtractionConfig(
            document_id=spec.document_id,
            document_name=spec.document_name,
            edition=spec.edition,
            product_scope=spec.product_scope,
        )
        ext_report = extract_pdf_to_jsonl(
            pdf_path=pdf_path,
            output_jsonl_path=raw_jsonl,
            report_json_path=report_json,
            config=ext_cfg,
        )

        structure = run_structure_parser(raw_jsonl, struct_json)
        structure = _prefix_structure(structure, spec.id_prefix)
        struct_json.write_text(json.dumps(structure, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        pages = _load_jsonl(raw_jsonl)
        bundles = build_semantic_chunks(pages, structure)
        doc_chunks = [_prefix_chunk(c, spec.id_prefix) for c in bundles["all_chunks"]]
        _write_jsonl(doc_chunks_jsonl, doc_chunks)
        added_chunks.extend(doc_chunks)

        stat = {
            "filename": spec.filename,
            "document_id": spec.document_id,
            "product_scope": spec.product_scope,
            "pdf_pages": ext_report["total_pdf_pages"],
            "sections": structure["section_count"],
            "chunks": len(doc_chunks),
            "concepts": len(bundles["concepts"]),
            "syntax": len(bundles["syntax"]),
            "code_examples": len(bundles["code_examples"]),
            "references": len(bundles["references"]),
        }
        per_doc_stats.append(stat)
        print(
            f"[Ingested] {spec.filename}: {stat['pdf_pages']} pages, "
            f"{stat['sections']} sections, {stat['chunks']} chunks ({spec.product_scope})"
        )

    merged_all = existing_all + added_chunks
    _write_jsonl(CHUNKS_DIR / "all_chunks.jsonl", merged_all)

    # Also keep category JSONL files in sync.
    _write_jsonl(CHUNKS_DIR / "concepts.jsonl", [c for c in merged_all if c.get("content_type") == "concept"])
    _write_jsonl(CHUNKS_DIR / "syntax.jsonl", [c for c in merged_all if c.get("content_type") == "syntax"])
    _write_jsonl(CHUNKS_DIR / "code_examples.jsonl", [c for c in merged_all if c.get("content_type") == "code_example"])
    _write_jsonl(CHUNKS_DIR / "references.jsonl", [c for c in merged_all if c.get("content_type") == "reference"])

    summary = {
        "base_chunks_preserved": len(existing_all),
        "new_chunks_added": len(added_chunks),
        "total_merged_chunks": len(merged_all),
        "documents": per_doc_stats,
    }
    print("Merge complete:", json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    ingest_additional_documents()

"""Persistent ChromaDB vector store for TIA Milestone 3.

Stores chunk embeddings, searchable `normalized_content`, and scalar/list
metadata under `knowledge_base/vector_db/` (collection `tdl_erp9_manual`),
reconstructing full original chunk metadata from `all_chunks.jsonl`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import chromadb

DEFAULT_VECTOR_DB_DIR = Path("knowledge_base/vector_db")
DEFAULT_COLLECTION_NAME = "tdl_erp9_manual"
DEFAULT_CHUNKS_PATH = Path("knowledge_base/chunks/all_chunks.jsonl")


def _load_chunk_lookup(chunks_path: Path) -> dict[str, dict[str, Any]]:
    if not chunks_path.exists():
        return {}
    lookup: dict[str, dict[str, Any]] = {}
    with chunks_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rec = json.loads(line)
                cid = rec.get("chunk_id")
                if cid:
                    lookup[cid] = rec
    return lookup


def _chunk_to_chroma_metadata(chunk: dict[str, Any]) -> dict[str, Any]:
    """Convert chunk fields to ChromaDB-compatible scalar/array metadata (no nested dicts)."""
    pdf_pages = [int(p) for p in chunk.get("source_pdf_pages", [])]
    printed_pages = [str(p) for p in chunk.get("source_printed_pages", [])]
    block_refs = [str(r) for r in chunk.get("source_block_references", [])]

    meta: dict[str, Any] = {
        "chunk_id": str(chunk["chunk_id"]),
        "document_id": str(chunk.get("document_id", "tdl_reference_manual_2017_04")),
        "product_scope": str(chunk.get("product_scope", "Tally.ERP 9")),
        "section_id": str(chunk.get("section_id", "")),
        "section_title": str(chunk.get("section_title", "")),
        "parent_section_id": str(chunk.get("parent_section_id") or ""),
        "content_type": str(chunk.get("content_type", "")),
        "code_id": str(chunk.get("code_id") or ""),
        "example_id": str(chunk.get("example_id") or ""),
        "needs_manual_review": bool(chunk.get("needs_manual_review", False)),
        # Store both primary scalar page and full lists/CSV for filtering & traceability.
        "primary_pdf_page": pdf_pages[0] if pdf_pages else 0,
        "source_pdf_pages_csv": ",".join(str(p) for p in pdf_pages),
        "source_printed_pages_csv": ",".join(printed_pages),
        "source_block_references_csv": ",".join(block_refs),
    }
    return meta


def _build_chroma_where(
    *,
    content_types: list[str] | None = None,
    section_ids: list[str] | None = None,
    include_manual_review: bool = True,
) -> dict[str, Any] | None:
    """Build a ChromaDB `where` filter dictionary from retrieval filter options."""
    clauses: list[dict[str, Any]] = []
    if content_types:
        if len(content_types) == 1:
            clauses.append({"content_type": content_types[0]})
        else:
            clauses.append({"content_type": {"$in": list(content_types)}})
    if section_ids:
        if len(section_ids) == 1:
            clauses.append({"section_id": section_ids[0]})
        else:
            clauses.append({"section_id": {"$in": list(section_ids)}})
    if not include_manual_review:
        clauses.append({"needs_manual_review": False})

    if not clauses:
        return None
    if len(clauses) == 1:
        return clauses[0]
    return {"$and": clauses}


class ChromaVectorStore:
    """Persistent local ChromaDB wrapper for TDL manual chunks."""

    def __init__(
        self,
        db_dir: Path = DEFAULT_VECTOR_DB_DIR,
        collection_name: str = DEFAULT_COLLECTION_NAME,
        chunks_path: Path = DEFAULT_CHUNKS_PATH,
    ) -> None:
        self.db_dir = Path(db_dir)
        self.collection_name = collection_name
        self.chunks_path = Path(chunks_path)
        self.db_dir.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=str(self.db_dir))
        self._collection = self._get_or_create_collection()
        self._chunk_lookup: dict[str, dict[str, Any]] | None = None

    def _get_or_create_collection(self) -> Any:
        return self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine", "product_scope": "Tally.ERP 9"},
        )

    def _get_chunk_lookup(self) -> dict[str, dict[str, Any]]:
        if self._chunk_lookup is None:
            self._chunk_lookup = _load_chunk_lookup(self.chunks_path)
        return self._chunk_lookup

    def get_existing_ids(self) -> set[str]:
        """Return all chunk_ids currently persisted in the ChromaDB collection."""
        count = self._collection.count()
        if count == 0:
            return set()
        result = self._collection.get(include=[])
        return set(result.get("ids", []))

    def upsert_chunks(
        self,
        chunks: list[dict[str, Any]],
        embeddings: list[list[float]],
    ) -> int:
        """Upsert a batch of chunks and embeddings using stable chunk_id keys."""
        if not chunks:
            return 0
        if len(chunks) != len(embeddings):
            raise ValueError(
                f"Chunk count ({len(chunks)}) does not match embedding count ({len(embeddings)})."
            )

        ids: list[str] = []
        documents: list[str] = []
        metadatas: list[dict[str, Any]] = []
        vecs: list[list[float]] = []

        for chunk, vec in zip(chunks, embeddings):
            cid = str(chunk["chunk_id"])
            ids.append(cid)
            documents.append(
                str(chunk.get("normalized_content") or chunk.get("raw_content") or "")
            )
            metadatas.append(_chunk_to_chroma_metadata(chunk))
            vecs.append([float(x) for x in vec])

        self._collection.upsert(
            ids=ids,
            embeddings=vecs,
            documents=documents,
            metadatas=metadatas,
        )
        return len(ids)

    def query(
        self,
        query_embedding: list[float],
        *,
        top_k: int = 10,
        content_types: list[str] | None = None,
        section_ids: list[str] | None = None,
        include_manual_review: bool = True,
    ) -> list[dict[str, Any]]:
        """Query ChromaDB by cosine similarity and reconstruct full source metadata."""
        total = self._collection.count()
        if total == 0:
            return []

        n_results = min(max(1, top_k), total)
        where = _build_chroma_where(
            content_types=content_types,
            section_ids=section_ids,
            include_manual_review=include_manual_review,
        )
        res = self._collection.query(
            query_embeddings=[[float(x) for x in query_embedding]],
            n_results=n_results,
            where=where,
            include=["documents", "metadatas", "distances"],
        )

        ids_list = (res.get("ids") or [[]])[0]
        docs_list = (res.get("documents") or [[]])[0]
        metas_list = (res.get("metadatas") or [[]])[0]
        dists_list = (res.get("distances") or [[]])[0]

        lookup = self._get_chunk_lookup()
        hits: list[dict[str, Any]] = []
        for rank, cid in enumerate(ids_list, start=1):
            dist = float(dists_list[rank - 1]) if rank - 1 < len(dists_list) else 0.0
            similarity = round(max(0.0, 1.0 - dist), 4)
            meta = metas_list[rank - 1] if rank - 1 < len(metas_list) else {}
            doc_text = docs_list[rank - 1] if rank - 1 < len(docs_list) else ""

            # Reconstruct full original record from source JSONL when available.
            full_rec = lookup.get(cid)
            if full_rec is None:
                pdf_csv = str(meta.get("source_pdf_pages_csv", ""))
                printed_csv = str(meta.get("source_printed_pages_csv", ""))
                refs_csv = str(meta.get("source_block_references_csv", ""))
                full_rec = {
                    "chunk_id": cid,
                    "document_id": meta.get("document_id", "tdl_reference_manual_2017_04"),
                    "product_scope": meta.get("product_scope", "Tally.ERP 9"),
                    "section_id": meta.get("section_id", ""),
                    "section_title": meta.get("section_title", ""),
                    "parent_section_id": meta.get("parent_section_id") or None,
                    "content_type": meta.get("content_type", ""),
                    "source_pdf_pages": [int(x) for x in pdf_csv.split(",") if x],
                    "source_printed_pages": [x for x in printed_csv.split(",") if x],
                    "source_block_references": [x for x in refs_csv.split(",") if x],
                    "code_id": meta.get("code_id") or None,
                    "example_id": meta.get("example_id") or None,
                    "needs_manual_review": bool(meta.get("needs_manual_review", False)),
                    "normalized_content": doc_text,
                    "raw_content": doc_text,
                }

            hits.append(
                {
                    "chunk_id": cid,
                    "rank": rank,
                    "cosine_distance": round(dist, 4),
                    "similarity": similarity,
                    "record": full_rec,
                }
            )
        return hits

    def get_stats(self) -> dict[str, Any]:
        """Return collection count and metadata breakdown."""
        count = self._collection.count()
        content_types: dict[str, int] = {}
        manual_review_count = 0
        if count > 0:
            data = self._collection.get(include=["metadatas"])
            for meta in data.get("metadatas", []) or []:
                ct = str(meta.get("content_type", "unknown"))
                content_types[ct] = content_types.get(ct, 0) + 1
                if meta.get("needs_manual_review"):
                    manual_review_count += 1

        return {
            "db_dir": self.db_dir.as_posix(),
            "collection_name": self.collection_name,
            "total_records": count,
            "content_type_counts": content_types,
            "manual_review_count": manual_review_count,
        }

    def reset_collection(self) -> None:
        """Delete and recreate the ChromaDB collection explicitly."""
        try:
            self._client.delete_collection(name=self.collection_name)
        except Exception:  # noqa: BLE001
            pass
        self._collection = self._get_or_create_collection()


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Inspect or reset TIA ChromaDB vector store.")
    parser.add_argument("--db-dir", type=Path, default=DEFAULT_VECTOR_DB_DIR)
    parser.add_argument("--collection", default=DEFAULT_COLLECTION_NAME)
    parser.add_argument("--stats", action="store_true")
    parser.add_argument("--reset", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    store = ChromaVectorStore(db_dir=args.db_dir, collection_name=args.collection)
    if args.reset:
        store.reset_collection()
        print(f"Reset collection '{args.collection}' at {args.db_dir.as_posix()}")
    if args.stats or not args.reset:
        print(json.dumps(store.get_stats(), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

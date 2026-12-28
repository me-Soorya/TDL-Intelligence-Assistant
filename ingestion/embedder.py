"""Local Ollama embedding engine for TIA Milestone 3.

Generates document and query embeddings via the local Ollama `/api/embed`
endpoint (`nomic-embed-text` by default), supports resumable batch processing,
validates chunk integrity and embedding dimensions, and persists an ingestion
manifest without duplicating the chunk dataset.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

DEFAULT_CHUNKS_PATH = Path("knowledge_base/chunks/all_chunks.jsonl")
DEFAULT_MANIFEST_PATH = Path("knowledge_base/metadata/embedding_manifest.json")
DEFAULT_OLLAMA_HOST = "http://localhost:11434"
DEFAULT_EMBED_MODEL = "nomic-embed-text"

logger = logging.getLogger(__name__)


class OllamaUnavailableError(RuntimeError):
    """Raised when the local Ollama server cannot be reached or returns an error."""


class EmbeddingDimensionError(ValueError):
    """Raised when returned embedding vectors do not match expected dimensions."""


@dataclass
class EmbedderConfig:
    """Configuration for local Ollama embedding generation."""

    model: str = DEFAULT_EMBED_MODEL
    ollama_host: str = DEFAULT_OLLAMA_HOST
    batch_size: int = 32
    request_timeout: float = 60.0
    retry_count: int = 3
    retry_backoff_seconds: float = 1.5
    max_input_length: int = 6000
    document_prefix: str = "search_document: "
    query_prefix: str = "search_query: "
    expected_dimension: int | None = None


def _content_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _http_json(
    url: str,
    payload: dict[str, Any] | None = None,
    timeout: float = 15.0,
) -> dict[str, Any]:
    """Perform a local HTTP JSON GET or POST request using Python stdlib."""
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data else "GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            return json.loads(raw)
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise OllamaUnavailableError(
            f"Ollama HTTP {exc.code} at {url}: {body[:300]}"
        ) from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise OllamaUnavailableError(
            f"Cannot connect to local Ollama at {url}: {exc}"
        ) from exc


def check_ollama_health(config: EmbedderConfig | None = None) -> dict[str, Any]:
    """Check whether local Ollama is reachable and whether the embedding model exists."""
    cfg = config or EmbedderConfig()
    base = cfg.ollama_host.rstrip("/")
    tags_data = _http_json(f"{base}/api/tags", payload=None, timeout=min(10.0, cfg.request_timeout))
    models = tags_data.get("models", [])
    matched = None
    for m in models:
        name = str(m.get("name", ""))
        if name == cfg.model or name.split(":")[0] == cfg.model.split(":")[0]:
            matched = m
            break

    return {
        "reachable": True,
        "ollama_host": base,
        "requested_model": cfg.model,
        "model_available": matched is not None,
        "model_info": {
            "name": matched.get("name"),
            "digest": matched.get("digest"),
            "details": matched.get("details", {}),
        }
        if matched
        else None,
    }


class OllamaEmbedder:
    """Client for generating document and query embeddings via local Ollama."""

    def __init__(self, config: EmbedderConfig | None = None) -> None:
        self.config = config or EmbedderConfig()
        self._base_url = self.config.ollama_host.rstrip("/")
        self._detected_dimension: int | None = self.config.expected_dimension
        self._model_version_info: dict[str, Any] | None = None

    @property
    def detected_dimension(self) -> int | None:
        return self._detected_dimension

    def get_model_version_info(self) -> dict[str, Any]:
        """Fetch and cache the installed Ollama model version/digest metadata."""
        if self._model_version_info is not None:
            return self._model_version_info
        try:
            health = check_ollama_health(self.config)
            if health.get("model_info"):
                self._model_version_info = health["model_info"]
            else:
                self._model_version_info = {
                    "name": self.config.model,
                    "digest": "unknown",
                    "details": {},
                }
        except OllamaUnavailableError:
            self._model_version_info = {
                "name": self.config.model,
                "digest": "unavailable",
                "details": {},
            }
        return self._model_version_info

    def _request_embed_batch(self, inputs: list[str]) -> list[list[float]]:
        """Call POST /api/embed with retries and dimension verification."""
        url = f"{self._base_url}/api/embed"
        payload = {"model": self.config.model, "input": inputs}

        last_err: Exception | None = None
        for attempt in range(1, max(1, self.config.retry_count) + 1):
            try:
                resp = _http_json(url, payload=payload, timeout=self.config.request_timeout)
                embeddings = resp.get("embeddings")
                if not isinstance(embeddings, list) or len(embeddings) != len(inputs):
                    raise OllamaUnavailableError(
                        f"Unexpected /api/embed response count: expected {len(inputs)}, "
                        f"got {len(embeddings) if isinstance(embeddings, list) else type(embeddings).__name__}"
                    )
                for vec in embeddings:
                    if not isinstance(vec, list) or not vec:
                        raise EmbeddingDimensionError("Received empty embedding vector from Ollama.")
                    dim = len(vec)
                    if self._detected_dimension is None:
                        self._detected_dimension = dim
                    elif dim != self._detected_dimension:
                        raise EmbeddingDimensionError(
                            f"Embedding dimension mismatch: expected {self._detected_dimension}, got {dim}."
                        )
                return embeddings
            except EmbeddingDimensionError:
                raise
            except OllamaUnavailableError as exc:
                last_err = exc
                if attempt < self.config.retry_count:
                    sleep_s = self.config.retry_backoff_seconds * attempt
                    logger.warning(
                        "Ollama embed batch attempt %d/%d failed (%s). Retrying in %.1fs...",
                        attempt,
                        self.config.retry_count,
                        exc,
                        sleep_s,
                    )
                    time.sleep(sleep_s)

        assert last_err is not None
        raise last_err

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed document strings with the configured document prefix."""
        if not texts:
            return []
        prefixed = [f"{self.config.document_prefix}{t}" for t in texts]
        return self._request_embed_batch(prefixed)

    def embed_query(self, query: str) -> list[float]:
        """Embed a single search query with the configured query prefix."""
        cleaned = query.strip()
        if not cleaned:
            raise ValueError("Query must not be empty.")
        prefixed = f"{self.config.query_prefix}{cleaned}"
        return self._request_embed_batch([prefixed])[0]


def load_and_validate_chunks(
    chunks_path: Path = DEFAULT_CHUNKS_PATH,
    max_input_length: int = 6000,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load chunks from JSONL and report missing IDs, duplicates, and oversized chunks."""
    if not chunks_path.exists():
        raise FileNotFoundError(f"Chunks JSONL not found: {chunks_path}")

    valid_chunks: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    duplicate_ids: list[str] = []
    missing_id_lines: list[int] = []
    empty_content_ids: list[str] = []
    oversized_chunks: list[dict[str, Any]] = []

    with chunks_path.open("r", encoding="utf-8") as fh:
        for line_num, raw_line in enumerate(fh, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            record = json.loads(stripped)
            chunk_id = record.get("chunk_id")
            if not chunk_id or not isinstance(chunk_id, str):
                missing_id_lines.append(line_num)
                continue
            if chunk_id in seen_ids:
                duplicate_ids.append(chunk_id)
                continue
            seen_ids.add(chunk_id)

            content = str(record.get("normalized_content") or record.get("raw_content") or "")
            if not content.strip():
                empty_content_ids.append(chunk_id)
                continue

            if len(content) > max_input_length:
                oversized_chunks.append(
                    {
                        "chunk_id": chunk_id,
                        "char_length": len(content),
                        "max_input_length": max_input_length,
                        "section_id": record.get("section_id"),
                    }
                )

            valid_chunks.append(record)

    validation = {
        "total_valid_chunks": len(valid_chunks),
        "duplicate_chunk_ids": duplicate_ids,
        "missing_id_lines": missing_id_lines,
        "empty_content_ids": empty_content_ids,
        "oversized_chunks": oversized_chunks,
    }
    return valid_chunks, validation


def load_manifest(manifest_path: Path) -> dict[str, Any]:
    """Load an existing embedding manifest or return an empty template."""
    if manifest_path.exists():
        return json.loads(manifest_path.read_text(encoding="utf-8"))
    return {
        "manifest_version": "1.0",
        "model": None,
        "model_digest": None,
        "embedding_dimension": None,
        "embedded_chunks": {},
        "failed_chunks": {},
        "oversized_chunks": [],
        "history": [],
    }


def save_manifest(manifest: dict[str, Any], manifest_path: Path) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", encoding="utf-8", newline="\n") as fh:
        json.dump(manifest, fh, indent=2, ensure_ascii=False)
        fh.write("\n")


def run_embedding_ingestion(
    *,
    chunks_path: Path = DEFAULT_CHUNKS_PATH,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    upsert_batch_fn: Callable[[list[dict[str, Any]], list[list[float]]], None],
    existing_ids_fn: Callable[[], set[str]] | None = None,
    embedder: OllamaEmbedder | None = None,
    config: EmbedderConfig | None = None,
    force_rebuild: bool = False,
    progress_callback: Callable[[int, int, int], None] | None = None,
) -> dict[str, Any]:
    """Embed chunks incrementally in batches and upsert into the vector store."""
    cfg = config or (embedder.config if embedder else EmbedderConfig())
    client = embedder or OllamaEmbedder(cfg)

    chunks, validation = load_and_validate_chunks(
        chunks_path, max_input_length=cfg.max_input_length
    )
    manifest = load_manifest(manifest_path) if not force_rebuild else load_manifest(Path("__nonexistent__"))

    # Check dimension consistency if manifest already has a dimension recorded.
    prev_dim = manifest.get("embedding_dimension")
    if prev_dim is not None and client.detected_dimension is None and not force_rebuild:
        client._detected_dimension = int(prev_dim)

    model_info = client.get_model_version_info()
    prev_model = manifest.get("model")
    model_changed = prev_model is not None and prev_model != cfg.model

    embedded_map: dict[str, dict[str, Any]] = manifest.get("embedded_chunks", {})
    store_ids = existing_ids_fn() if (existing_ids_fn and not force_rebuild) else set()

    pending_chunks: list[dict[str, Any]] = []
    skipped_count = 0
    for chunk in chunks:
        cid = chunk["chunk_id"]
        text = str(chunk.get("normalized_content") or chunk.get("raw_content") or "")
        chash = _content_sha256(text)

        prev_entry = embedded_map.get(cid)
        already_in_store = (cid in store_ids) if existing_ids_fn is not None else True
        if (
            not force_rebuild
            and not model_changed
            and prev_entry is not None
            and prev_entry.get("content_hash") == chash
            and already_in_store
        ):
            skipped_count += 1
            continue
        pending_chunks.append(chunk)

    start_time = time.perf_counter()
    newly_embedded = 0
    failed_chunks: dict[str, str] = {} if force_rebuild else dict(manifest.get("failed_chunks", {}))
    fatal_error: str | None = None

    batch_size = max(1, cfg.batch_size)
    total_pending = len(pending_chunks)

    for start_idx in range(0, total_pending, batch_size):
        batch = pending_chunks[start_idx : start_idx + batch_size]
        texts = [
            str(c.get("normalized_content") or c.get("raw_content") or "")
            for c in batch
        ]
        try:
            vectors = client.embed_documents(texts)
            upsert_batch_fn(batch, vectors)
        except (OllamaUnavailableError, EmbeddingDimensionError) as exc:
            # Fall back to single-item isolation only if it's not a server-down/dim error;
            # if Ollama is unreachable, stop cleanly and persist progress so far.
            fatal_error = str(exc)
            logger.error("Stopping embedding batch at index %d: %s", start_idx, exc)
            for c in batch:
                failed_chunks[c["chunk_id"]] = str(exc)
            break
        except Exception as exc:  # noqa: BLE001
            fatal_error = str(exc)
            logger.error("Unexpected upsert failure at batch %d: %s", start_idx, exc)
            for c in batch:
                failed_chunks[c["chunk_id"]] = str(exc)
            break

        now_iso = datetime.now(timezone.utc).isoformat()
        for c, txt in zip(batch, texts):
            cid = c["chunk_id"]
            embedded_map[cid] = {
                "content_hash": _content_sha256(txt),
                "char_count": len(txt),
                "embedded_at": now_iso,
            }
            failed_chunks.pop(cid, None)
            newly_embedded += 1

        # Checkpoint manifest after each batch for resumable recovery.
        manifest["model"] = cfg.model
        manifest["model_digest"] = model_info.get("digest")
        manifest["model_details"] = model_info.get("details", {})
        manifest["embedding_dimension"] = client.detected_dimension
        manifest["last_updated"] = now_iso
        manifest["embedded_chunks"] = embedded_map
        manifest["failed_chunks"] = failed_chunks
        manifest["oversized_chunks"] = validation["oversized_chunks"]
        save_manifest(manifest, manifest_path)

        if progress_callback is not None:
            progress_callback(newly_embedded, total_pending, skipped_count)

    duration_s = round(time.perf_counter() - start_time, 3)

    run_summary = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "status": "failed" if fatal_error and newly_embedded == 0 else ("partial" if fatal_error else "success"),
        "model": cfg.model,
        "model_digest": model_info.get("digest"),
        "embedding_dimension": client.detected_dimension,
        "total_valid_chunks": validation["total_valid_chunks"],
        "skipped_existing": skipped_count,
        "newly_embedded": newly_embedded,
        "failed_count": len(failed_chunks),
        "duplicate_chunk_ids": validation["duplicate_chunk_ids"],
        "oversized_chunk_count": len(validation["oversized_chunks"]),
        "duration_seconds": duration_s,
        "error": fatal_error,
    }

    manifest["model"] = cfg.model
    manifest["model_digest"] = model_info.get("digest")
    manifest["model_details"] = model_info.get("details", {})
    manifest["embedding_dimension"] = client.detected_dimension
    manifest["last_updated"] = run_summary["timestamp"]
    manifest["embedded_chunks"] = embedded_map
    manifest["failed_chunks"] = failed_chunks
    manifest["oversized_chunks"] = validation["oversized_chunks"]
    manifest.setdefault("history", []).append(run_summary)
    save_manifest(manifest, manifest_path)

    return run_summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate local Ollama embeddings and index them into ChromaDB."
    )
    parser.add_argument("--chunks", type=Path, default=DEFAULT_CHUNKS_PATH)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument("--model", default=DEFAULT_EMBED_MODEL)
    parser.add_argument("--host", default=DEFAULT_OLLAMA_HOST)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--max-input-length", type=int, default=6000)
    parser.add_argument("--force-rebuild", action="store_true")
    parser.add_argument("--check-only", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = build_arg_parser().parse_args(argv)
    cfg = EmbedderConfig(
        model=args.model,
        ollama_host=args.host,
        batch_size=args.batch_size,
        request_timeout=args.timeout,
        retry_count=args.retries,
        max_input_length=args.max_input_length,
    )

    if args.check_only:
        try:
            health = check_ollama_health(cfg)
            print(json.dumps(health, indent=2))
            return 0 if health["model_available"] else 1
        except OllamaUnavailableError as exc:
            print(f"Ollama check failed: {exc}", file=sys.stderr)
            return 1

    from retrieval.vector_store import ChromaVectorStore

    store = ChromaVectorStore()
    if args.force_rebuild:
        store.reset_collection()

    def _progress(done: int, total: int, skipped: int) -> None:
        print(f"Embedded {done}/{total} pending chunks (skipped {skipped} existing)...")

    summary = run_embedding_ingestion(
        chunks_path=args.chunks,
        manifest_path=args.manifest,
        upsert_batch_fn=store.upsert_chunks,
        existing_ids_fn=store.get_existing_ids,
        config=cfg,
        force_rebuild=args.force_rebuild,
        progress_callback=_progress,
    )
    print(json.dumps(summary, indent=2))
    return 0 if summary["status"] == "success" else 1


if __name__ == "__main__":
    sys.exit(main())

"""Local Ollama LLM client for TIA Milestone 4 (`qwen2.5-coder:3b`).

Uses Python's standard library (`urllib.request`) to communicate strictly with
the local Ollama `/api/chat` and `/api/tags` endpoints. Supports streaming and
non-streaming chat generation, conversation history, configurable sampling
options, health checks, and explicit error types.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Iterator

DEFAULT_OLLAMA_HOST = "http://localhost:11434"
DEFAULT_LLM_MODEL = "qwen2.5-coder:3b"


class OllamaConnectionError(RuntimeError):
    """Raised when the local Ollama server is unreachable or refuses connections."""


class OllamaModelNotFoundError(RuntimeError):
    """Raised when the requested Ollama model is not installed locally."""


class OllamaTimeoutError(TimeoutError):
    """Raised when an Ollama generation request exceeds its timeout."""


class OllamaGenerationError(RuntimeError):
    """Raised on unexpected HTTP or payload errors from Ollama."""


@dataclass
class OllamaClientConfig:
    """Configuration for local Ollama chat generation."""

    model: str = DEFAULT_LLM_MODEL
    ollama_host: str = DEFAULT_OLLAMA_HOST
    temperature: float = 0.2
    top_p: float = 0.9
    num_predict: int = 1024
    num_ctx: int = 8192
    request_timeout: float = 120.0
    extra_options: dict[str, Any] = field(default_factory=dict)


def _model_matches(installed_name: str, requested_name: str) -> bool:
    if installed_name == requested_name:
        return True
    if ":" not in requested_name and installed_name == f"{requested_name}:latest":
        return True
    return False


class OllamaClient:
    """Synchronous + streaming client for the local Ollama chat API."""

    def __init__(self, config: OllamaClientConfig | None = None) -> None:
        self.config = config or OllamaClientConfig()

    @property
    def base_url(self) -> str:
        return self.config.ollama_host.rstrip("/")

    def _open_request(
        self,
        path: str,
        payload: dict[str, Any] | None = None,
        timeout: float | None = None,
    ) -> Any:
        url = f"{self.base_url}{path}"
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {"Content-Type": "application/json"} if payload is not None else {}
        req = urllib.request.Request(
            url,
            data=data,
            headers=headers,
            method="POST" if data is not None else "GET",
        )
        effective_timeout = timeout if timeout is not None else self.config.request_timeout
        try:
            return urllib.request.urlopen(req, timeout=effective_timeout)
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            if exc.code == 404 or "not found" in body.lower():
                raise OllamaModelNotFoundError(
                    f"Ollama model '{self.config.model}' not found at {url}: {body[:300]}"
                ) from exc
            raise OllamaGenerationError(
                f"Ollama HTTP {exc.code} at {url}: {body[:300]}"
            ) from exc
        except TimeoutError as exc:
            raise OllamaTimeoutError(
                f"Ollama request to {url} timed out after {effective_timeout}s."
            ) from exc
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, TimeoutError):
                raise OllamaTimeoutError(
                    f"Ollama request to {url} timed out after {effective_timeout}s."
                ) from exc
            raise OllamaConnectionError(
                f"Cannot connect to local Ollama at {url}: {exc.reason}"
            ) from exc
        except OSError as exc:
            raise OllamaConnectionError(
                f"Local Ollama connection error at {url}: {exc}"
            ) from exc

    def list_models(self, timeout: float = 10.0) -> list[dict[str, Any]]:
        """Return locally installed Ollama models from /api/tags."""
        with self._open_request("/api/tags", payload=None, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return list(data.get("models", []))

    def check_health(self, model: str | None = None) -> dict[str, Any]:
        """Verify local Ollama connectivity and whether the target LLM is installed."""
        target = model or self.config.model
        try:
            models = self.list_models(timeout=min(10.0, self.config.request_timeout))
        except (OllamaConnectionError, OllamaTimeoutError, OllamaGenerationError) as exc:
            return {
                "reachable": False,
                "ollama_host": self.base_url,
                "requested_model": target,
                "model_available": False,
                "error": str(exc),
                "installed_models": [],
            }

        installed_names = [str(m.get("name", "")) for m in models]
        matched = next(
            (m for m in models if _model_matches(str(m.get("name", "")), target)),
            None,
        )
        return {
            "reachable": True,
            "ollama_host": self.base_url,
            "requested_model": target,
            "model_available": matched is not None,
            "model_info": {
                "name": matched.get("name"),
                "digest": matched.get("digest"),
                "details": matched.get("details", {}),
            }
            if matched
            else None,
            "installed_models": installed_names,
        }

    def _build_chat_payload(
        self,
        messages: list[dict[str, str]],
        *,
        stream: bool,
        model: str | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        num_predict: int | None = None,
        num_ctx: int | None = None,
    ) -> dict[str, Any]:
        options: dict[str, Any] = {
            "temperature": self.config.temperature if temperature is None else temperature,
            "top_p": self.config.top_p if top_p is None else top_p,
            "num_predict": self.config.num_predict if num_predict is None else num_predict,
            "num_ctx": self.config.num_ctx if num_ctx is None else num_ctx,
        }
        options.update(self.config.extra_options)
        return {
            "model": model or self.config.model,
            "messages": messages,
            "stream": stream,
            "options": options,
        }

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        model: str | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        num_predict: int | None = None,
        num_ctx: int | None = None,
    ) -> dict[str, Any]:
        """Generate a complete non-streaming response from /api/chat."""
        payload = self._build_chat_payload(
            messages,
            stream=False,
            model=model,
            temperature=temperature,
            top_p=top_p,
            num_predict=num_predict,
            num_ctx=num_ctx,
        )
        with self._open_request("/api/chat", payload=payload) as resp:
            raw = resp.read().decode("utf-8")
        data = json.loads(raw)
        if "error" in data:
            err_msg = str(data["error"])
            if "not found" in err_msg.lower():
                raise OllamaModelNotFoundError(err_msg)
            raise OllamaGenerationError(err_msg)

        msg = data.get("message") or {}
        return {
            "content": str(msg.get("content", "")),
            "model": str(data.get("model", payload["model"])),
            "done": bool(data.get("done", True)),
            "eval_count": data.get("eval_count"),
            "prompt_eval_count": data.get("prompt_eval_count"),
            "total_duration": data.get("total_duration"),
        }

    def stream_chat(
        self,
        messages: list[dict[str, str]],
        *,
        model: str | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        num_predict: int | None = None,
        num_ctx: int | None = None,
    ) -> Iterator[str]:
        """Yield incremental text tokens from local Ollama /api/chat (NDJSON)."""
        payload = self._build_chat_payload(
            messages,
            stream=True,
            model=model,
            temperature=temperature,
            top_p=top_p,
            num_predict=num_predict,
            num_ctx=num_ctx,
        )
        with self._open_request("/api/chat", payload=payload) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                chunk = json.loads(line)
                if "error" in chunk:
                    err_msg = str(chunk["error"])
                    if "not found" in err_msg.lower():
                        raise OllamaModelNotFoundError(err_msg)
                    raise OllamaGenerationError(err_msg)
                msg = chunk.get("message") or {}
                delta = str(msg.get("content", ""))
                if delta:
                    yield delta
                if chunk.get("done"):
                    break

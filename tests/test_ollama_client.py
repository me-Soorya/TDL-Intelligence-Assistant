"""Unit tests for local Ollama LLM client (`llm/ollama_client.py`)."""

from __future__ import annotations

import io
import json
import unittest
import urllib.error
from unittest.mock import patch

from llm.ollama_client import (
    OllamaClient,
    OllamaClientConfig,
    OllamaConnectionError,
    OllamaModelNotFoundError,
    OllamaTimeoutError,
)


class _FakeHTTPResponse:
    def __init__(self, body: bytes) -> None:
        self._buf = io.BytesIO(body)

    def read(self) -> bytes:
        return self._buf.read()

    def __iter__(self):
        return iter(self._buf)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class TestOllamaClient(unittest.TestCase):
    """Verify health checks, non-streaming, streaming, and error handling."""

    def test_health_check_and_model_availability(self) -> None:
        tags = {
            "models": [
                {"name": "qwen2.5-coder:3b", "digest": "f72c60", "details": {"parameter_size": "3.1B"}},
                {"name": "nomic-embed-text:latest", "digest": "0a109f", "details": {}},
            ]
        }
        client = OllamaClient(OllamaClientConfig(model="qwen2.5-coder:3b"))
        with patch("urllib.request.urlopen", return_value=_FakeHTTPResponse(json.dumps(tags).encode("utf-8"))):
            health = client.check_health()
        self.assertTrue(health["reachable"])
        self.assertTrue(health["model_available"])
        self.assertEqual(health["model_info"]["name"], "qwen2.5-coder:3b")

    def test_non_streaming_and_streaming_chat(self) -> None:
        client = OllamaClient(OllamaClientConfig(model="qwen2.5-coder:3b"))
        non_stream_payload = {
            "model": "qwen2.5-coder:3b",
            "message": {"role": "assistant", "content": "[Report : My Report]"},
            "done": True,
            "eval_count": 10,
        }
        with patch(
            "urllib.request.urlopen",
            return_value=_FakeHTTPResponse(json.dumps(non_stream_payload).encode("utf-8")),
        ):
            res = client.chat([{"role": "user", "content": "Hi"}])
        self.assertEqual(res["content"], "[Report : My Report]")
        self.assertTrue(res["done"])

        stream_lines = (
            b'{"message": {"content": "Hello "}, "done": false}\n'
            b'{"message": {"content": "TDL"}, "done": true}\n'
        )
        with patch("urllib.request.urlopen", return_value=_FakeHTTPResponse(stream_lines)):
            tokens = list(client.stream_chat([{"role": "user", "content": "Hi"}]))
        self.assertEqual("".join(tokens), "Hello TDL")

    def test_connection_model_not_found_and_timeout_errors(self) -> None:
        client = OllamaClient(OllamaClientConfig(model="missing:model"))

        with patch("urllib.request.urlopen", side_effect=urllib.error.URLError("Connection refused")):
            health = client.check_health()
            self.assertFalse(health["reachable"])
            with self.assertRaises(OllamaConnectionError):
                client.chat([{"role": "user", "content": "Hi"}])

        err_404 = urllib.error.HTTPError(
            url="http://localhost:11434/api/chat",
            code=404,
            msg="Not Found",
            hdrs=None,
            fp=io.BytesIO(b'{"error":"model \'missing:model\' not found"}'),
        )
        with patch("urllib.request.urlopen", side_effect=err_404):
            with self.assertRaises(OllamaModelNotFoundError):
                client.chat([{"role": "user", "content": "Hi"}])

        with patch("urllib.request.urlopen", side_effect=TimeoutError("timed out")):
            with self.assertRaises(OllamaTimeoutError):
                client.chat([{"role": "user", "content": "Hi"}])


if __name__ == "__main__":
    unittest.main()

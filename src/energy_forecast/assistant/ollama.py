"""Minimal client for a local Ollama server, with model fallback.

The assistant is optional: the dashboard works without it, and every number it
shows is computed in Python (:mod:`energy_forecast.assistant.facts`). The model
only puts those facts into words, which is what a 3-4 B model does reliably.
On this task (a 10-fact briefing, English and French) qwen3.5:4b kept every number
exact; phi4-mini leaked fact numbers and mixed up periods in French; llama3.2:3b
and mistral:7b made arithmetic errors or invented values (docs/assistant.md).
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any

import httpx


class AssistantUnavailable(RuntimeError):
    """Ollama is not running, or none of the configured models is installed."""


class OllamaClient:
    """Chat with the first installed model of a preference list.

    Args:
        base_url: Ollama server, e.g. ``http://localhost:11434``.
        models: Preferred models, best first.
        timeout: Seconds for one request (the first call also loads the model).
        transport: Optional httpx transport, used by the tests.
    """

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        models: list[str] | None = None,
        timeout: float = 120.0,
        transport: httpx.BaseTransport | None = None,
    ):
        self.models = models or ["qwen3.5:4b", "phi4-mini:latest"]
        self._client = httpx.Client(
            base_url=base_url.rstrip("/"), timeout=timeout, transport=transport
        )

    def installed(self) -> list[str]:
        """Names of the models installed on the server.

        Raises:
            AssistantUnavailable: The server cannot be reached.
        """
        try:
            r = self._client.get("/api/tags", timeout=5)
            r.raise_for_status()
        except httpx.HTTPError as exc:
            raise AssistantUnavailable(f"Ollama is not reachable: {exc}") from exc
        return [m["name"] for m in r.json().get("models", [])]

    def pick_model(self) -> str:
        """First preferred model that is installed.

        Raises:
            AssistantUnavailable: None of them is installed.
        """
        have = set(self.installed())
        for m in self.models:
            if m in have or f"{m}:latest" in have:
                return m
        raise AssistantUnavailable(
            f"none of {self.models} is installed; run: ollama pull {self.models[0]}"
        )

    def _body(self, model: str, messages: list[dict[str, str]], stream: bool) -> dict[str, Any]:
        return {
            "model": model,
            "messages": messages,
            "stream": stream,
            "think": False,  # reasoning models would spend the budget thinking
            "options": {"temperature": 0.2, "num_predict": 500},
        }

    def chat(self, messages: list[dict[str, str]], model: str | None = None) -> str:
        """Return the full reply to a conversation."""
        model = model or self.pick_model()
        try:
            r = self._client.post("/api/chat", json=self._body(model, messages, False))
            r.raise_for_status()
        except httpx.HTTPError as exc:
            raise AssistantUnavailable(f"chat with {model} failed: {exc}") from exc
        return str(r.json()["message"]["content"]).strip()

    def stream(self, messages: list[dict[str, str]], model: str | None = None) -> Iterator[str]:
        """Yield the reply piece by piece (for a typing effect in the dashboard)."""
        model = model or self.pick_model()
        try:
            with self._client.stream(
                "POST", "/api/chat", json=self._body(model, messages, True)
            ) as r:
                r.raise_for_status()
                for line in r.iter_lines():
                    if not line:
                        continue
                    chunk = json.loads(line)
                    piece = chunk.get("message", {}).get("content", "")
                    if piece:
                        yield piece
                    if chunk.get("done"):
                        break
        except httpx.HTTPError as exc:
            raise AssistantUnavailable(f"chat with {model} failed: {exc}") from exc

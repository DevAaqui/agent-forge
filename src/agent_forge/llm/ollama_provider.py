"""Ollama adapter talking to the local REST API (``POST /api/chat``) with ``httpx``.

No SDK needed: Ollama's chat endpoint accepts OpenAI-style function tools and returns
``message.tool_calls`` with already-decoded arguments. Use a tool-capable model
(e.g. ``llama3.1``, ``qwen2.5``).
"""

from __future__ import annotations

import os
import uuid
from collections.abc import Sequence
from typing import Any

import httpx

from agent_forge.llm.base import LLMProvider, ProviderError, split_system
from agent_forge.llm.openai_provider import parse_arguments, to_openai_tools
from agent_forge.llm.types import LLMResponse, Message, StopReason, ToolCall, ToolSpec, Usage

DEFAULT_MODEL = "llama3.1"
DEFAULT_HOST = "http://localhost:11434"

_DONE_REASONS: dict[str, StopReason] = {"stop": "end_turn", "length": "max_tokens"}


def to_ollama_messages(messages: Sequence[Message], system: str | None) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    if system:
        out.append({"role": "system", "content": system})
    for message in messages:
        if message.role == "user":
            out.append({"role": "user", "content": message.content})
        elif message.role == "assistant":
            entry: dict[str, Any] = {"role": "assistant", "content": message.content}
            if message.tool_calls:
                entry["tool_calls"] = [
                    {"function": {"name": c.name, "arguments": c.arguments}}
                    for c in message.tool_calls
                ]
            out.append(entry)
        elif message.role == "tool":
            out.extend(
                {"role": "tool", "content": r.content, "tool_name": r.name}
                for r in message.tool_results
            )
    return out


def from_ollama_response(data: dict[str, Any]) -> LLMResponse:
    message = data.get("message", {})
    calls: list[ToolCall] = []
    for raw in message.get("tool_calls") or []:
        fn = raw.get("function", {})
        args = fn.get("arguments", {})
        if isinstance(args, str):
            args = parse_arguments(args)
        calls.append(
            ToolCall(
                id=raw.get("id") or f"call_{uuid.uuid4().hex[:8]}", name=fn["name"], arguments=args
            )
        )
    stop: StopReason = (
        "tool_use" if calls else _DONE_REASONS.get(data.get("done_reason", ""), "other")
    )
    return LLMResponse(
        text=message.get("content", ""),
        tool_calls=calls,
        stop_reason=stop,
        usage=Usage(
            input_tokens=data.get("prompt_eval_count", 0),
            output_tokens=data.get("eval_count", 0),
        ),
        model=data.get("model", ""),
    )


class OllamaProvider(LLMProvider):
    """Local models served by Ollama."""

    name = "ollama"

    def __init__(
        self,
        model: str | None = None,
        *,
        host: str | None = None,
        http_client: httpx.Client | None = None,
        timeout_s: float = 120.0,
    ) -> None:
        self.model = model or os.getenv("OLLAMA_MODEL") or DEFAULT_MODEL
        self.host = (host or os.getenv("OLLAMA_HOST") or DEFAULT_HOST).rstrip("/")
        self._http = http_client or httpx.Client(timeout=timeout_s)

    def complete(
        self,
        messages: Sequence[Message],
        *,
        system: str | None = None,
        tools: Sequence[ToolSpec] = (),
        max_tokens: int | None = None,
    ) -> LLMResponse:
        system_prompt, rest = split_system(messages, system)
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": to_ollama_messages(rest, system_prompt),
            "stream": False,
            "options": {"num_predict": max_tokens or 4096},
        }
        if tools:
            payload["tools"] = to_openai_tools(tools)
        try:
            response = self._http.post(f"{self.host}/api/chat", json=payload)
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise ProviderError(f"Ollama request to {self.host} failed: {exc}") from exc
        return from_ollama_response(response.json())

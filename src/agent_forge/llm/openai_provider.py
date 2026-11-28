"""OpenAI adapter using the official ``openai`` SDK (Chat Completions with tools).

Install with ``pip install 'agent-forge[openai]'``.
"""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from typing import Any

from agent_forge.llm.base import LLMProvider, ProviderError, split_system
from agent_forge.llm.types import LLMResponse, Message, StopReason, ToolCall, ToolSpec, Usage

DEFAULT_MODEL = "gpt-4.1-mini"

_FINISH_REASONS: dict[str, StopReason] = {
    "stop": "end_turn",
    "tool_calls": "tool_use",
    "length": "max_tokens",
    "content_filter": "refusal",
}


def to_openai_messages(messages: Sequence[Message], system: str | None) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    if system:
        out.append({"role": "system", "content": system})
    for message in messages:
        if message.role == "user":
            out.append({"role": "user", "content": message.content})
        elif message.role == "assistant":
            entry: dict[str, Any] = {"role": "assistant", "content": message.content or None}
            if message.tool_calls:
                entry["tool_calls"] = [
                    {
                        "id": c.id,
                        "type": "function",
                        "function": {"name": c.name, "arguments": json.dumps(c.arguments)},
                    }
                    for c in message.tool_calls
                ]
            out.append(entry)
        elif message.role == "tool":
            # OpenAI expects one message per tool result.
            out.extend(
                {"role": "tool", "tool_call_id": r.call_id, "content": r.content}
                for r in message.tool_results
            )
    return out


def to_openai_tools(tools: Sequence[ToolSpec]) -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": t.name,
                "description": t.description,
                "parameters": t.input_schema,
            },
        }
        for t in tools
    ]


def parse_arguments(raw: str | None) -> dict[str, Any]:
    """Decode tool-call arguments. Malformed JSON is passed through so the tool's
    validation layer can report the problem back to the model instead of crashing."""
    if not raw:
        return {}
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        return {"_invalid_json": raw}
    return value if isinstance(value, dict) else {"_invalid_json": raw}


def from_openai_response(response: Any) -> LLMResponse:
    choice = response.choices[0]
    message = choice.message
    calls = [
        ToolCall(id=c.id, name=c.function.name, arguments=parse_arguments(c.function.arguments))
        for c in (message.tool_calls or [])
    ]
    usage = Usage()
    if response.usage is not None:
        usage = Usage(
            input_tokens=response.usage.prompt_tokens or 0,
            output_tokens=response.usage.completion_tokens or 0,
        )
    stop: StopReason = (
        "refusal" if message.refusal else _FINISH_REASONS.get(choice.finish_reason or "", "other")
    )
    return LLMResponse(
        text=message.content or message.refusal or "",
        tool_calls=calls,
        stop_reason=stop,
        usage=usage,
        model=response.model,
    )


class OpenAIProvider(LLMProvider):
    """OpenAI chat models with function calling."""

    name = "openai"

    def __init__(self, model: str | None = None, *, client: Any | None = None) -> None:
        self.model = model or os.getenv("OPENAI_MODEL") or DEFAULT_MODEL
        if client is None:
            try:
                import openai
            except ImportError as exc:  # pragma: no cover - depends on optional extra
                raise ProviderError(
                    "The OpenAI provider needs the optional dependency: "
                    "pip install 'agent-forge[openai]'"
                ) from exc
            client = openai.OpenAI()
        self._client = client

    def complete(
        self,
        messages: Sequence[Message],
        *,
        system: str | None = None,
        tools: Sequence[ToolSpec] = (),
        max_tokens: int | None = None,
    ) -> LLMResponse:
        system_prompt, rest = split_system(messages, system)
        params: dict[str, Any] = {
            "model": self.model,
            "messages": to_openai_messages(rest, system_prompt),
            "max_completion_tokens": max_tokens or 4096,
        }
        if tools:
            params["tools"] = to_openai_tools(tools)
        try:
            response = self._client.chat.completions.create(**params)
        except Exception as exc:  # the SDK's error hierarchy is optional here
            raise ProviderError(f"OpenAI request failed: {exc}") from exc
        return from_openai_response(response)

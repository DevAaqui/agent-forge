"""Anthropic (Claude) adapter using the official ``anthropic`` SDK and the Messages API.

Notes on the translation:

* Tool results go back as ``tool_result`` blocks inside a single ``user`` message, which
  keeps parallel tool use working (splitting them discourages parallel calls).
* Assistant turns are replayed from the raw content blocks Claude returned. Current
  Claude models think adaptively, and their ``thinking`` blocks must be passed back
  unchanged on the next request; rebuilding the turn from text + tool calls would drop
  them.
* For models that support it, server-side refusal fallback is enabled by default
  (``fallbacks="default"``): if a request is declined by a safety classifier the API
  re-runs it on a fallback model inside the same call.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from typing import Any

import anthropic

from agent_forge.llm.base import LLMProvider, ProviderError, split_system
from agent_forge.llm.types import LLMResponse, Message, StopReason, ToolCall, ToolSpec, Usage

DEFAULT_MODEL = "claude-sonnet-5-5"
# Non-streaming requests: large enough for adaptive thinking plus an answer, small
# enough to stay well inside SDK HTTP timeouts.
DEFAULT_MAX_TOKENS = 16000
FALLBACK_BETA = "server-side-fallback-2026-07-01"
#: Models that accept ``fallbacks="default"``.
FALLBACK_MODELS = frozenset(
    {
        "claude-sonnet-5-5",
        "claude-opus-5-5",
        "claude-opus-5",
        "claude-fable-5-2",
        "claude-fable-5-1",
    }
)

_STOP_REASONS: dict[str, StopReason] = {
    "end_turn": "end_turn",
    "stop_sequence": "end_turn",
    "tool_use": "tool_use",
    "max_tokens": "max_tokens",
    "refusal": "refusal",
}


def to_anthropic_messages(messages: Sequence[Message]) -> list[dict[str, Any]]:
    """Translate neutral messages into Messages API ``messages`` params."""
    out: list[dict[str, Any]] = []
    for message in messages:
        if message.role == "user":
            out.append({"role": "user", "content": message.content})
        elif message.role == "assistant":
            raw = message.provider_data.get("anthropic", {}).get("content")
            if raw is not None:
                out.append({"role": "assistant", "content": raw})
                continue
            blocks: list[dict[str, Any]] = []
            if message.content:
                blocks.append({"type": "text", "text": message.content})
            blocks.extend(
                {"type": "tool_use", "id": c.id, "name": c.name, "input": c.arguments}
                for c in message.tool_calls
            )
            out.append({"role": "assistant", "content": blocks})
        elif message.role == "tool":
            out.append(
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": r.call_id,
                            "content": r.content,
                            "is_error": r.is_error,
                        }
                        for r in message.tool_results
                    ],
                }
            )
        else:  # pragma: no cover - split_system removes these first
            raise ValueError(f"unexpected role {message.role!r}")
    return out


def to_anthropic_tools(tools: Sequence[ToolSpec]) -> list[dict[str, Any]]:
    return [
        {"name": t.name, "description": t.description, "input_schema": t.input_schema}
        for t in tools
    ]


def from_anthropic_response(response: Any) -> LLMResponse:
    """Normalize an ``anthropic`` ``Message`` / ``BetaMessage``."""
    texts: list[str] = []
    calls: list[ToolCall] = []
    for block in response.content:
        if block.type == "text":
            texts.append(block.text)
        elif block.type == "tool_use":
            calls.append(ToolCall(id=block.id, name=block.name, arguments=dict(block.input)))
    usage = Usage(
        input_tokens=response.usage.input_tokens or 0,
        output_tokens=response.usage.output_tokens or 0,
    )
    raw_content = [block.to_dict(exclude_none=True) for block in response.content]
    return LLMResponse(
        text="".join(texts),
        tool_calls=calls,
        stop_reason=_STOP_REASONS.get(response.stop_reason or "", "other"),
        usage=usage,
        model=response.model,
        provider_data={"anthropic": {"content": raw_content}},
    )


class AnthropicProvider(LLMProvider):
    """Claude via the Messages API with native tool use."""

    name = "anthropic"

    def __init__(
        self,
        model: str | None = None,
        *,
        client: anthropic.Anthropic | None = None,
        effort: str | None = None,
        refusal_fallback: bool | None = None,
        max_retries: int = 2,
    ) -> None:
        """Create the adapter.

        Args:
            model: Model ID. Defaults to ``$ANTHROPIC_MODEL`` or ``claude-sonnet-5-5``.
            client: Pre-built SDK client (useful for tests or custom base URLs).
            effort: Optional ``output_config.effort`` (``low`` ... ``max``).
            refusal_fallback: Enable server-side refusal fallback. ``None`` means
                "on for models that support it".
            max_retries: SDK-level retries for 429/5xx/connection errors.
        """
        self.model = model or os.getenv("ANTHROPIC_MODEL") or DEFAULT_MODEL
        # Credentials resolve from the environment (ANTHROPIC_API_KEY, or an
        # `ant auth login` profile); nothing is hard-coded here.
        self._client = client or anthropic.Anthropic(max_retries=max_retries)
        self.effort = effort
        self.refusal_fallback = (
            self.model in FALLBACK_MODELS if refusal_fallback is None else refusal_fallback
        )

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
            "max_tokens": max_tokens or DEFAULT_MAX_TOKENS,
            "messages": to_anthropic_messages(rest),
        }
        if system_prompt:
            params["system"] = system_prompt
        if tools:
            params["tools"] = to_anthropic_tools(tools)
        if self.effort:
            params["output_config"] = {"effort": self.effort}

        try:
            if self.refusal_fallback:
                response = self._client.beta.messages.create(
                    **params, betas=[FALLBACK_BETA], fallbacks="default"
                )
            else:
                response = self._client.messages.create(**params)
        except anthropic.APIStatusError as exc:
            raise ProviderError(f"Anthropic API error {exc.status_code}: {exc.message}") from exc
        except anthropic.APIConnectionError as exc:
            raise ProviderError(f"Could not reach the Anthropic API: {exc}") from exc
        return from_anthropic_response(response)

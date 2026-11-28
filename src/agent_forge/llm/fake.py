"""A scripted provider for deterministic, offline tests and demos.

``FakeProvider`` replays a list of steps. Each step is either

* an :class:`LLMResponse` returned as-is,
* a plain string, returned as a final text answer, or
* a callable ``(messages, tools) -> LLMResponse | str`` for responses that depend on
  the conversation so far (e.g. echoing a tool result back).

Every call is recorded in :attr:`FakeProvider.calls` so tests can assert on exactly
what the agent sent to the model.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

from agent_forge.llm.base import LLMProvider, ProviderError
from agent_forge.llm.types import LLMResponse, Message, ToolCall, ToolSpec, Usage

ScriptFn = Callable[[list[Message], list[ToolSpec]], "LLMResponse | str"]
Step = LLMResponse | str | ScriptFn

_ids = itertools.count(1)


class ScriptExhaustedError(ProviderError):
    """The agent asked for more turns than the script provides."""


@dataclass
class RecordedCall:
    """A snapshot of one ``complete`` call."""

    messages: list[Message]
    system: str | None
    tools: list[ToolSpec] = field(default_factory=list)


def reply(text: str) -> LLMResponse:
    """A final text answer."""
    return LLMResponse(text=text, stop_reason="end_turn")


def tool_call(
    name: str, arguments: dict[str, Any] | None = None, *, thought: str = ""
) -> LLMResponse:
    """A turn that calls a single tool, optionally with some visible reasoning text."""
    return tool_calls((name, arguments or {}), thought=thought)


def tool_calls(*calls: tuple[str, dict[str, Any]], thought: str = "") -> LLMResponse:
    """A turn that requests several tool calls at once (parallel tool use)."""
    return LLMResponse(
        text=thought,
        tool_calls=[
            ToolCall(id=f"call_{next(_ids)}", name=name, arguments=args) for name, args in calls
        ],
        stop_reason="tool_use",
    )


def last_tool_results(messages: Sequence[Message]) -> list[str]:
    """Helper for script callables: the contents of the most recent tool message."""
    for message in reversed(messages):
        if message.role == "tool":
            return [r.content for r in message.tool_results]
    return []


def _estimate_tokens(text: str) -> int:
    # Rough 4-chars-per-token heuristic so traces show plausible (clearly fake) numbers.
    return max(1, len(text) // 4) if text else 0


class FakeProvider(LLMProvider):
    """Replays a fixed script of responses."""

    name = "fake"

    def __init__(self, script: Iterable[Step], *, model: str = "fake-model") -> None:
        self.model = model
        self._script: list[Step] = list(script)
        self._cursor = 0
        self.calls: list[RecordedCall] = []

    @property
    def remaining(self) -> int:
        return len(self._script) - self._cursor

    def complete(
        self,
        messages: Sequence[Message],
        *,
        system: str | None = None,
        tools: Sequence[ToolSpec] = (),
        max_tokens: int | None = None,
    ) -> LLMResponse:
        history = [m.model_copy(deep=True) for m in messages]
        self.calls.append(RecordedCall(messages=history, system=system, tools=list(tools)))
        if self._cursor >= len(self._script):
            raise ScriptExhaustedError(
                f"FakeProvider script exhausted after {len(self._script)} step(s)"
            )
        step = self._script[self._cursor]
        self._cursor += 1

        result = step(history, list(tools)) if callable(step) else step
        response = reply(result) if isinstance(result, str) else result.model_copy(deep=True)

        prompt_text = (system or "") + "".join(
            m.content
            + "".join(str(c.arguments) for c in m.tool_calls)
            + "".join(r.content for r in m.tool_results)
            for m in messages
        )
        response.usage = Usage(
            input_tokens=_estimate_tokens(prompt_text),
            output_tokens=_estimate_tokens(response.text) + 10 * len(response.tool_calls),
        )
        response.model = self.model
        return response

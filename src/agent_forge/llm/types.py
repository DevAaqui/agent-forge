"""Provider-neutral message and response types.

Every provider adapter translates between these types and its own wire format, so
agents never touch a vendor SDK directly. The shapes are intentionally small:

* a conversation is a list of :class:`Message`;
* an assistant turn may carry :class:`ToolCall` objects;
* the results of those calls travel back in a single ``role="tool"`` message.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

Role = Literal["system", "user", "assistant", "tool"]
StopReason = Literal["end_turn", "tool_use", "max_tokens", "refusal", "other"]


class ToolCall(BaseModel):
    """A request from the model to invoke a tool."""

    id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class ToolResult(BaseModel):
    """The outcome of executing a :class:`ToolCall`, sent back to the model."""

    call_id: str
    name: str
    content: str
    is_error: bool = False


class ToolSpec(BaseModel):
    """What the model sees about a tool: a name, a description and a JSON schema."""

    name: str
    description: str
    input_schema: dict[str, Any]


class Usage(BaseModel):
    """Token accounting for one or more LLM calls."""

    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def __add__(self, other: Usage) -> Usage:
        return Usage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
        )


class Message(BaseModel):
    """One entry in a conversation.

    ``provider_data`` holds opaque, provider-specific payloads keyed by provider name
    (for example the raw Anthropic content blocks, which must be replayed verbatim so
    thinking blocks survive multi-turn tool use). Adapters only read their own key, so
    a conversation can still be handed to a different provider.
    """

    role: Role
    content: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tool_results: list[ToolResult] = Field(default_factory=list)
    provider_data: dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def system(cls, content: str) -> Message:
        return cls(role="system", content=content)

    @classmethod
    def user(cls, content: str) -> Message:
        return cls(role="user", content=content)

    @classmethod
    def assistant(cls, content: str = "", tool_calls: list[ToolCall] | None = None) -> Message:
        return cls(role="assistant", content=content, tool_calls=tool_calls or [])

    @classmethod
    def tool(cls, results: list[ToolResult]) -> Message:
        return cls(role="tool", tool_results=results)


class LLMResponse(BaseModel):
    """A normalized model response."""

    text: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    stop_reason: StopReason = "end_turn"
    usage: Usage = Field(default_factory=Usage)
    model: str = ""
    provider_data: dict[str, Any] = Field(default_factory=dict)

    def to_message(self) -> Message:
        """Convert to the assistant message that should be appended to the history."""
        return Message(
            role="assistant",
            content=self.text,
            tool_calls=list(self.tool_calls),
            provider_data=dict(self.provider_data),
        )

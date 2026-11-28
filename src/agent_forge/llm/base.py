"""The provider interface every LLM adapter implements."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

from agent_forge.llm.types import LLMResponse, Message, ToolSpec


class ProviderError(RuntimeError):
    """Raised when a provider cannot produce a response."""


class LLMProvider(ABC):
    """A chat model with native tool calling.

    Implementations are synchronous on purpose: it keeps the agent loops readable.
    Concurrency (parallel tool calls, parallel workers) is handled with threads at the
    orchestration layer instead.
    """

    #: Short identifier, e.g. ``"anthropic"``.
    name: str = "provider"
    #: Model identifier sent to the backend.
    model: str = ""

    @abstractmethod
    def complete(
        self,
        messages: Sequence[Message],
        *,
        system: str | None = None,
        tools: Sequence[ToolSpec] = (),
        max_tokens: int | None = None,
    ) -> LLMResponse:
        """Run one model turn and return a normalized response."""

    def __repr__(self) -> str:
        return f"{type(self).__name__}(model={self.model!r})"


def split_system(
    messages: Sequence[Message], system: str | None
) -> tuple[str | None, list[Message]]:
    """Fold any ``role="system"`` messages into a single system prompt.

    Several APIs take the system prompt as a separate parameter; this lets callers put
    it either in ``system=`` or in the message list.
    """
    parts = [system] if system else []
    rest: list[Message] = []
    for message in messages:
        if message.role == "system":
            parts.append(message.content)
        else:
            rest.append(message)
    return ("\n\n".join(parts) or None), rest

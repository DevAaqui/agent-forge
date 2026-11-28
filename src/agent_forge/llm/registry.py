"""Construct providers by name (used by the CLI and the examples)."""

from __future__ import annotations

from agent_forge.llm.base import LLMProvider

PROVIDERS = ("anthropic", "openai", "ollama", "fake")


def get_provider(name: str, model: str | None = None) -> LLMProvider:
    """Return a provider instance for ``name``.

    ``fake`` returns an empty script; callers that want an offline demo should build a
    :class:`~agent_forge.llm.fake.FakeProvider` with a script instead.
    """
    match name:
        case "anthropic":
            from agent_forge.llm.anthropic_provider import AnthropicProvider

            return AnthropicProvider(model)
        case "openai":
            from agent_forge.llm.openai_provider import OpenAIProvider

            return OpenAIProvider(model)
        case "ollama":
            from agent_forge.llm.ollama_provider import OllamaProvider

            return OllamaProvider(model)
        case "fake":
            from agent_forge.llm.fake import FakeProvider

            return FakeProvider([], model=model or "fake-model")
        case _:
            raise ValueError(f"unknown provider {name!r}; choose one of {', '.join(PROVIDERS)}")

"""Construct providers by name (used by the CLI and the examples)."""

from __future__ import annotations

from collections.abc import Iterable

from agent_forge.llm.base import LLMProvider
from agent_forge.llm.fake import FakeProvider, Step

PROVIDERS = ("anthropic", "openai", "ollama", "fake")


def get_provider(
    name: str, model: str | None = None, *, fake_script: Iterable[Step] = ()
) -> LLMProvider:
    """Return a provider instance for ``name``.

    ``fake_script`` is only used when ``name == "fake"``; it lets examples run the same
    code path offline with a scripted model and online with a real one.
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
            return FakeProvider(fake_script, model=model or "fake-model")
        case _:
            raise ValueError(f"unknown provider {name!r}; choose one of {', '.join(PROVIDERS)}")

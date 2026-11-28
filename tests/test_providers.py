"""Provider adapters, tested offline against recorded response shapes."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from anthropic.types.beta import BetaMessage
from openai.types.chat import ChatCompletion

from agent_forge.llm import FakeProvider, Message, ToolCall, ToolResult, ToolSpec, get_provider
from agent_forge.llm.anthropic_provider import (
    AnthropicProvider,
    from_anthropic_response,
    to_anthropic_messages,
)
from agent_forge.llm.fake import ScriptExhaustedError
from agent_forge.llm.ollama_provider import OllamaProvider
from agent_forge.llm.openai_provider import OpenAIProvider, to_openai_messages

TOOL = ToolSpec(
    name="calculator",
    description="Evaluate arithmetic.",
    input_schema={"type": "object", "properties": {"expression": {"type": "string"}}},
)
CONVERSATION = [
    Message.system("Be terse."),
    Message.user("What is 2+2?"),
    Message.assistant(
        "Calculating.", [ToolCall(id="t1", name="calculator", arguments={"expression": "2+2"})]
    ),
    Message.tool([ToolResult(call_id="t1", name="calculator", content="4")]),
]

ANTHROPIC_RESPONSE = {
    "id": "msg_1",
    "type": "message",
    "role": "assistant",
    "model": "claude-sonnet-5-5",
    "content": [
        {"type": "thinking", "thinking": "", "signature": "sig-abc"},
        {"type": "text", "text": "Let me check."},
        {"type": "tool_use", "id": "toolu_1", "name": "calculator", "input": {"expression": "2+2"}},
    ],
    "stop_reason": "tool_use",
    "stop_sequence": None,
    "usage": {"input_tokens": 120, "output_tokens": 30},
}


class RecordingMessages:
    def __init__(self) -> None:
        self.kwargs: dict[str, Any] = {}

    def create(self, **kwargs: Any) -> BetaMessage:
        self.kwargs = kwargs
        return BetaMessage.model_validate(ANTHROPIC_RESPONSE)


def stub_anthropic_client() -> SimpleNamespace:
    return SimpleNamespace(
        messages=RecordingMessages(), beta=SimpleNamespace(messages=RecordingMessages())
    )


# -- Anthropic -------------------------------------------------------------------------


def test_anthropic_message_translation() -> None:
    out = to_anthropic_messages(CONVERSATION[1:])
    assert out[0] == {"role": "user", "content": "What is 2+2?"}
    assert out[1]["content"] == [
        {"type": "text", "text": "Calculating."},
        {"type": "tool_use", "id": "t1", "name": "calculator", "input": {"expression": "2+2"}},
    ]
    assert out[2] == {
        "role": "user",
        "content": [
            {"type": "tool_result", "tool_use_id": "t1", "content": "4", "is_error": False}
        ],
    }


def test_anthropic_response_keeps_raw_blocks_for_replay() -> None:
    response = from_anthropic_response(BetaMessage.model_validate(ANTHROPIC_RESPONSE))
    assert response.text == "Let me check."
    assert response.stop_reason == "tool_use"
    assert response.tool_calls == [
        ToolCall(id="toolu_1", name="calculator", arguments={"expression": "2+2"})
    ]
    assert response.usage.input_tokens == 120

    replayed = to_anthropic_messages([response.to_message()])[0]["content"]
    assert replayed[0] == {"type": "thinking", "thinking": "", "signature": "sig-abc"}
    assert [b["type"] for b in replayed] == ["thinking", "text", "tool_use"]


def test_anthropic_provider_uses_refusal_fallback_on_supported_models() -> None:
    client = stub_anthropic_client()
    provider = AnthropicProvider(client=client)  # type: ignore[arg-type]
    assert provider.model == "claude-sonnet-5-5"
    provider.complete(CONVERSATION, tools=[TOOL])

    sent = client.beta.messages.kwargs
    assert sent["betas"] == ["server-side-fallback-2026-07-01"]
    assert sent["fallbacks"] == "default"
    assert sent["system"] == "Be terse."
    assert sent["tools"][0]["input_schema"] == TOOL.input_schema
    assert sent["max_tokens"] == 16000
    assert client.messages.kwargs == {}


def test_anthropic_provider_plain_endpoint_and_effort() -> None:
    client = stub_anthropic_client()
    provider = AnthropicProvider("claude-haiku-5-5", client=client, effort="low")  # type: ignore[arg-type]
    provider.complete([Message.user("hi")], max_tokens=256)
    sent = client.messages.kwargs
    assert sent["model"] == "claude-haiku-5-5"
    assert sent["output_config"] == {"effort": "low"}
    assert sent["max_tokens"] == 256
    assert "betas" not in sent
    assert "system" not in sent
    assert "tools" not in sent


# -- OpenAI ----------------------------------------------------------------------------


def test_openai_translation_and_parsing() -> None:
    out = to_openai_messages(CONVERSATION[1:], "Be terse.")
    assert out[0] == {"role": "system", "content": "Be terse."}
    assert out[2]["tool_calls"][0]["function"] == {
        "name": "calculator",
        "arguments": json.dumps({"expression": "2+2"}),
    }
    assert out[3] == {"role": "tool", "tool_call_id": "t1", "content": "4"}

    completion = ChatCompletion.model_validate(
        {
            "id": "c1",
            "object": "chat.completion",
            "created": 0,
            "model": "gpt-test",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "c_1",
                                "type": "function",
                                "function": {"name": "calculator", "arguments": "{not json"},
                            }
                        ],
                    },
                }
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        }
    )
    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kw: completion))
    )
    response = OpenAIProvider("gpt-test", client=client).complete(
        [Message.user("hi")], tools=[TOOL]
    )
    assert response.stop_reason == "tool_use"
    # Malformed JSON is passed on so the tool's validation can explain it to the model.
    assert response.tool_calls[0].arguments == {"_invalid_json": "{not json"}
    assert response.usage.output_tokens == 5


# -- Ollama ----------------------------------------------------------------------------


def test_ollama_round_trip_over_http() -> None:
    seen: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "model": "llama3.1",
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"function": {"name": "calculator", "arguments": {"expression": "2+2"}}}
                    ],
                },
                "done_reason": "stop",
                "prompt_eval_count": 50,
                "eval_count": 7,
            },
        )

    provider = OllamaProvider(http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    response = provider.complete(CONVERSATION, tools=[TOOL])

    assert seen["stream"] is False
    assert seen["messages"][0] == {"role": "system", "content": "Be terse."}
    assert seen["messages"][-1] == {"role": "tool", "content": "4", "tool_name": "calculator"}
    assert seen["tools"][0]["function"]["name"] == "calculator"
    assert response.stop_reason == "tool_use"
    assert response.tool_calls[0].arguments == {"expression": "2+2"}
    assert response.usage.input_tokens == 50


# -- Fake + registry -------------------------------------------------------------------


def test_fake_provider_records_calls_and_exhausts() -> None:
    provider = FakeProvider(["only answer"])
    assert provider.complete([Message.user("q")], system="s").text == "only answer"
    assert provider.calls[0].system == "s"
    with pytest.raises(ScriptExhaustedError):
        provider.complete([Message.user("again")])


def test_registry() -> None:
    assert get_provider("fake").name == "fake"
    with pytest.raises(ValueError, match="unknown provider"):
        get_provider("nope")

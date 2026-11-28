from __future__ import annotations

from agent_forge.agents import ReActAgent, stop_on_tool
from agent_forge.llm import FakeProvider, LLMResponse, reply, tool_call, tool_calls
from agent_forge.llm.fake import last_tool_results
from agent_forge.memory import EpisodicMemory
from agent_forge.tools import calculator, tool


def test_tool_then_final_answer() -> None:
    provider = FakeProvider(
        [
            tool_call("calculator", {"expression": "17 * 23"}, thought="Let me compute."),
            lambda messages, tools: f"It is {last_tool_results(messages)[0]}.",
        ]
    )
    result = ReActAgent(provider, [calculator]).run("What is 17 * 23?")

    assert result.output == "It is 391."
    assert result.stop_reason == "final_answer"
    assert result.steps == 2
    assert [m.role for m in result.messages] == ["user", "assistant", "tool", "assistant"]
    assert provider.calls[0].tools[0].name == "calculator"
    assert result.usage.total_tokens > 0
    assert result.usage == result.trace.usage

    thoughts = result.trace.find("thought")
    assert [t.output for t in thoughts] == ["Let me compute."]


def test_invalid_arguments_let_the_model_self_correct() -> None:
    provider = FakeProvider(
        [
            tool_call("calculator", {"expr": "1 + 1"}),
            tool_call("calculator", {"expression": "1 + 1"}),
            reply("2"),
        ]
    )
    result = ReActAgent(provider, [calculator]).run("1 + 1?")
    first_feedback = provider.calls[1].messages[-1].tool_results[0]
    assert first_feedback.is_error
    assert "expression: Field required" in first_feedback.content
    assert result.output == "2"


def test_max_steps_bounds_the_loop() -> None:
    provider = FakeProvider([tool_call("calculator", {"expression": "1"}, thought="again")] * 5)
    result = ReActAgent(provider, [calculator], max_steps=3).run("loop forever")
    assert result.stop_reason == "max_steps"
    assert result.steps == 3
    assert len(provider.calls) == 3
    assert "Stopped after 3 steps" in result.output
    assert "again" in result.output


def test_stop_on_terminal_tool() -> None:
    @tool
    def submit_answer(answer: str) -> str:
        """Submit the final answer."""
        return answer

    provider = FakeProvider([tool_call("submit_answer", {"answer": "42"}), reply("unused")])
    result = ReActAgent(provider, [submit_answer], stop_when=stop_on_tool("submit_answer")).run("?")
    assert result.stop_reason == "stop_condition"
    assert result.output == "42"
    assert provider.remaining == 1


def test_refusal_stops_the_run() -> None:
    provider = FakeProvider([LLMResponse(text="I can't help with that.", stop_reason="refusal")])
    result = ReActAgent(provider).run("something disallowed")
    assert result.stop_reason == "refusal"
    assert result.output == "I can't help with that."


def test_parallel_calls_come_back_in_one_tool_message() -> None:
    provider = FakeProvider(
        [
            tool_calls(
                ("calculator", {"expression": "2+2"}), ("calculator", {"expression": "3*3"})
            ),
            reply("4 and 9"),
        ]
    )
    result = ReActAgent(provider, [calculator]).run("2+2 and 3*3")
    tool_message = result.messages[2]
    assert [r.content for r in tool_message.tool_results] == ["4", "9"]


def test_episodic_memory_is_recalled_and_recorded() -> None:
    memory = EpisodicMemory()
    memory.record("convert 100 USD to EUR", "Used the fx_rate tool; 92 EUR.")
    provider = FakeProvider([reply("done")])
    ReActAgent(provider, memory=memory).run("convert 250 USD to EUR")

    assert "Relevant experience" in (provider.calls[0].system or "")
    assert "fx_rate" in (provider.calls[0].system or "")
    assert len(memory.store) == 2


def test_history_trimming_keeps_tool_pairs() -> None:
    provider = FakeProvider(
        [tool_call("calculator", {"expression": "1+1"}, thought="x" * 400) for _ in range(4)]
        + [reply("ok")]
    )
    ReActAgent(provider, [calculator], max_history_chars=600).run("task")
    last_context = provider.calls[-1].messages
    assert last_context[0].content == "task"
    assert "omitted" in last_context[1].content
    roles = [m.role for m in last_context[2:]]
    assert roles[0] == "assistant"
    assert all(roles[i + 1] == "tool" for i, r in enumerate(roles) if r == "assistant")

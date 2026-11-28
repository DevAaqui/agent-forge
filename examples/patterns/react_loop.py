"""ReAct loop: the model calls tools until it can answer.

uv run python examples/patterns/react_loop.py            # offline, scripted model
uv run python examples/patterns/react_loop.py anthropic  # real model
"""

from __future__ import annotations

import sys

from agent_forge import ReActAgent, get_provider, render_trace
from agent_forge.agents import AgentResult
from agent_forge.llm import reply, tool_call
from agent_forge.llm.fake import last_tool_results
from agent_forge.tools import calculator, current_time

TASK = "How many seconds are there in 3.5 days? Then tell me the current UTC time."

SCRIPT = [
    tool_call(
        "calculator", {"expression": "3.5 * 24 * 60 * 60"}, thought="Convert days to seconds."
    ),
    tool_call("current_time"),
    lambda messages, tools: reply(
        f"3.5 days is 302400 seconds, and it is now {last_tool_results(messages)[0]} UTC."
    ),
]


def main(provider_name: str = "fake") -> AgentResult:
    provider = get_provider(provider_name, fake_script=SCRIPT)
    agent = ReActAgent(provider, [calculator, current_time], max_steps=6)
    result = agent.run(TASK)
    assert result.trace is not None
    render_trace(result.trace)
    print(f"\n[{result.stop_reason} after {result.steps} steps] {result.output}")
    return result


if __name__ == "__main__":
    main(*sys.argv[1:2])

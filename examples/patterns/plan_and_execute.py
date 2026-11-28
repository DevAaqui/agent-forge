"""Plan-and-execute: a planner writes the steps, a ReAct executor runs each one.

uv run python examples/patterns/plan_and_execute.py [anthropic|openai|ollama]
"""

from __future__ import annotations

import sys

from agent_forge import PlanAndExecuteAgent, ReActAgent, get_provider, render_trace
from agent_forge.agents import AgentResult
from agent_forge.llm import reply, tool_call
from agent_forge.llm.fake import last_tool_results
from agent_forge.tools import calculator

TASK = (
    "My monthly costs are rent 1450, groceries 380 and transport 95. "
    "What is the total, and what percentage of it is rent?"
)

PLANNER_SCRIPT = [
    reply(
        '{"steps": ["Add up the three monthly costs", "Compute rent as a percentage of the total"]}'
    ),
    reply("Your monthly total is 1925, and rent is about 75.3% of it."),
]
EXECUTOR_SCRIPT = [
    tool_call("calculator", {"expression": "1450 + 380 + 95"}),
    lambda m, t: reply(f"Total: {last_tool_results(m)[0]}"),
    tool_call("calculator", {"expression": "round(1450 / 1925 * 100, 1)"}),
    lambda m, t: reply(f"Rent share: {last_tool_results(m)[0]}%"),
]


def main(provider_name: str = "fake") -> AgentResult:
    planner = get_provider(provider_name, fake_script=PLANNER_SCRIPT)
    executor = ReActAgent(
        get_provider(provider_name, fake_script=EXECUTOR_SCRIPT), [calculator], name="executor"
    )
    result = PlanAndExecuteAgent(planner, executor).run(TASK)
    assert result.trace is not None
    render_trace(result.trace)
    print("\nPlan:", result.metadata["plan"])
    print("Answer:", result.output)
    return result


if __name__ == "__main__":
    main(*sys.argv[1:2])

"""Supervisor / workers: workers are exposed to the supervisor as delegate_to_* tools.

    uv run python examples/patterns/supervisor.py [anthropic|openai|ollama]

See ``examples/research_assistant.py`` for a fuller version with a document corpus.
"""

from __future__ import annotations

import sys

from agent_forge import (
    ReActAgent,
    ReflectionAgent,
    SupervisorAgent,
    Worker,
    get_provider,
    render_trace,
)
from agent_forge.agents import AgentResult
from agent_forge.llm import tool_call, tool_calls
from agent_forge.llm.fake import last_tool_results
from agent_forge.tools import calculator

TASK = (
    "A team ships 14 features per sprint with 6 engineers. Work out features per engineer per "
    "sprint, and write a two-sentence note for the team about what that number does and does "
    "not tell us."
)

SUPERVISOR_SCRIPT = [
    tool_calls(
        ("delegate_to_analyst", {"task": "Compute 14 / 6 rounded to 2 decimals."}),
        (
            "delegate_to_writer",
            {
                "task": "Write two sentences for an engineering team explaining that "
                "'features per engineer per sprint' is a rough throughput signal, not a "
                "measure of individual performance or feature size."
            },
        ),
        thought="The calculation and the framing are independent; delegate both now.",
    ),
    lambda m, t: "Features per engineer per sprint: {}.\n\n{}".format(*last_tool_results(m)),
]
ANALYST_SCRIPT = [
    tool_call("calculator", {"expression": "round(14 / 6, 2)"}),
    lambda m, t: last_tool_results(m)[0],
]
WRITER_SCRIPT = [
    "This number is a rough signal of team throughput over time. It says nothing about "
    "individual performance or about how large or valuable each feature was."
]
CRITIC_SCRIPT = ['{"score": 9, "approved": true, "feedback": "Clear and balanced."}']


def main(provider_name: str = "fake") -> AgentResult:
    analyst = ReActAgent(
        get_provider(provider_name, fake_script=ANALYST_SCRIPT), [calculator], name="analyst"
    )
    writer = ReflectionAgent(
        get_provider(provider_name, fake_script=WRITER_SCRIPT),
        get_provider(provider_name, fake_script=CRITIC_SCRIPT),
        name="writer",
        max_rounds=2,
    )
    supervisor = SupervisorAgent(
        get_provider(provider_name, fake_script=SUPERVISOR_SCRIPT),
        [
            Worker("analyst", "Exact calculations with a calculator.", analyst),
            Worker("writer", "Clear, careful prose; reviews its own drafts.", writer),
        ],
    )
    result = supervisor.run(TASK)
    assert result.trace is not None
    render_trace(result.trace)
    print("\nDelegations:", result.metadata["delegations"])
    print(result.output)
    return result


if __name__ == "__main__":
    main(*sys.argv[1:2])

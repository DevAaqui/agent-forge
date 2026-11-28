"""Router: one cheap classification call, then a focused specialist.

    uv run python examples/patterns/router.py [anthropic|openai|ollama]

See ``examples/customer_support.py`` for a fuller version with tools and approvals.
"""

from __future__ import annotations

import sys

from agent_forge import ReActAgent, Route, RouterAgent, get_provider, render_trace
from agent_forge.agents import AgentResult
from agent_forge.llm import tool_call
from agent_forge.llm.fake import last_tool_results
from agent_forge.tools import calculator

TASK = "If I invest 2000 at 5% annual interest compounded yearly, what do I have after 3 years?"

CLASSIFIER_SCRIPT = ['{"route": "math", "reason": "Needs an exact compound-interest calculation."}']
MATH_SCRIPT = [
    tool_call("calculator", {"expression": "2000 * (1 + 0.05) ** 3"}),
    lambda m, t: f"After 3 years you would have {last_tool_results(m)[0]}.",
]


def main(provider_name: str = "fake") -> AgentResult:
    router = RouterAgent(
        get_provider(provider_name, fake_script=CLASSIFIER_SCRIPT),
        [
            Route(
                "math",
                "Anything that needs exact arithmetic or financial calculation.",
                ReActAgent(
                    get_provider(provider_name, fake_script=MATH_SCRIPT), [calculator], name="math"
                ),
            ),
            Route(
                "chat",
                "Small talk and general questions that need no tools.",
                ReActAgent(
                    get_provider(provider_name, fake_script=["Happy to chat!"]), name="chat"
                ),
            ),
        ],
        fallback="chat",
    )
    result = router.run(TASK)
    assert result.trace is not None
    render_trace(result.trace)
    print(f"\nRouted to {result.metadata['route']!r}: {result.output}")
    return result


if __name__ == "__main__":
    main(*sys.argv[1:2])

"""Reflection: draft, critique as JSON, revise until the critic approves.

uv run python examples/patterns/reflection.py [anthropic|openai|ollama]
"""

from __future__ import annotations

import sys

from agent_forge import ReflectionAgent, get_provider, render_trace
from agent_forge.agents import AgentResult

TASK = (
    "Write a git commit message (subject line under 60 characters plus a short body) for a "
    "change that adds retry-with-backoff to an HTTP client."
)

GENERATOR_SCRIPT = [
    "Fixed stuff in http client",
    "Add retry with exponential backoff to HTTP client\n\n"
    "Retries connection errors and 5xx responses up to 3 times, doubling the delay\n"
    "each attempt. Non-retryable 4xx errors are raised immediately.",
]
CRITIC_SCRIPT = [
    '{"score": 3, "approved": false, "feedback": "Subject is vague and past tense; '
    'use the imperative mood, name the feature, and add a body explaining the behaviour."}',
    '{"score": 9, "approved": true, "feedback": "Clear subject and informative body."}',
]


def main(provider_name: str = "fake") -> AgentResult:
    agent = ReflectionAgent(
        get_provider(provider_name, fake_script=GENERATOR_SCRIPT),
        get_provider(provider_name, fake_script=CRITIC_SCRIPT),
        max_rounds=3,
    )
    result = agent.run(TASK)
    assert result.trace is not None
    render_trace(result.trace)
    print(f"\n[{result.stop_reason} after {result.steps} round(s)]\n{result.output}")
    return result


if __name__ == "__main__":
    main(*sys.argv[1:2])

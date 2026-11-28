"""Wiring for the CLI: build each pattern, and scripted FakeProvider runs for offline demos.

``agent-forge run <pattern> "<task>" --provider fake`` uses the scripts below, so every
pattern can be tried (and its trace inspected) without an API key. The scripted model
reacts to the task only in a trivial way (it pulls an arithmetic expression out of it),
and every scripted answer is labelled as such.
"""

from __future__ import annotations

import re
from collections.abc import Callable

from agent_forge.agents import (
    Agent,
    PlanAndExecuteAgent,
    ReActAgent,
    ReflectionAgent,
    Route,
    RouterAgent,
    SupervisorAgent,
    Worker,
)
from agent_forge.llm.base import LLMProvider
from agent_forge.llm.fake import FakeProvider, Step, last_tool_results, reply, tool_call, tool_calls
from agent_forge.llm.types import LLMResponse, Message, ToolSpec
from agent_forge.memory.scratchpad import Scratchpad
from agent_forge.tools.approval import Approver
from agent_forge.tools.builtins import calculator, current_time
from agent_forge.tools.sandbox import make_python_tool

PATTERNS = ("react", "plan", "reflect", "router", "supervisor")
ProviderFactory = Callable[[str], LLMProvider]

_EXPRESSION = re.compile(r"\(?\d[\d.]*\)?(?:\s*(?:\*\*|[-+*/%^])\s*\(?\d[\d.]*\)?)+")


def find_expression(text: str) -> str:
    match = _EXPRESSION.search(text)
    return match.group(0).replace("^", "**").strip() if match else "17 * 23"


def _first_user(messages: list[Message]) -> str:
    return next((m.content for m in messages if m.role == "user"), "")


def _calc_then_answer() -> list[Step]:
    def call_calculator(messages: list[Message], tools: list[ToolSpec]) -> LLMResponse:
        expression = find_expression(_first_user(messages))
        return tool_call(
            "calculator", {"expression": expression}, thought="I'll compute this exactly."
        )

    def answer(messages: list[Message], tools: list[ToolSpec]) -> str:
        results = last_tool_results(messages)
        return f"(scripted demo) The calculator returned {results[0] if results else '?'}."

    return [call_calculator, answer]


def _critique(score: int, feedback: str) -> str:
    approved = "true" if score >= 8 else "false"
    return f'{{"score": {score}, "approved": {approved}, "feedback": "{feedback}"}}'


def _route(messages: list[Message], tools: list[ToolSpec]) -> str:
    task = _first_user(messages)
    route = "math" if _EXPRESSION.search(task) else "writing"
    return f'{{"route": "{route}", "reason": "(scripted demo) keyword match"}}'


def _delegate_both(messages: list[Message], tools: list[ToolSpec]) -> LLMResponse:
    expression = find_expression(_first_user(messages))
    return tool_calls(
        ("delegate_to_analyst", {"task": f"Compute {expression} exactly."}),
        ("delegate_to_writer", {"task": f"Explain in one paragraph what {expression} means."}),
        thought="Two independent sub-tasks: I'll delegate both at once.",
    )


DEMO_SCRIPTS: dict[str, Callable[[], list[Step]]] = {
    "react": _calc_then_answer,
    "math": _calc_then_answer,
    "analyst": _calc_then_answer,
    "planner": lambda: [
        reply('{"steps": ["Compute the numeric result", "Explain what the result means"]}'),
        reply("(scripted demo) Final answer synthesized from both step results."),
    ],
    "executor": lambda: [
        *_calc_then_answer(),
        reply("(scripted demo) The result is a plain product; no units are involved."),
    ],
    "generator": lambda: [
        reply("(scripted demo) First draft: a short answer."),
        reply("(scripted demo) Revised draft: a short answer with a concrete example."),
    ],
    "critic": lambda: [
        reply(_critique(5, "Add a concrete example.")),
        reply(_critique(9, "Good.")),
    ],
    "classifier": lambda: [_route],
    "supervisor": lambda: [
        _delegate_both,
        reply("(scripted demo) Combined the analyst's number with the writer's explanation."),
    ],
}


def demo_provider_factory() -> ProviderFactory:
    """A factory returning a fresh scripted provider per role."""

    def factory(role: str) -> LLMProvider:
        return FakeProvider(DEMO_SCRIPTS[role](), model=f"scripted-{role}")

    return factory


def build_agent(
    pattern: str,
    providers: ProviderFactory,
    *,
    approver: Approver | None = None,
    max_steps: int = 10,
) -> Agent:
    """Assemble one of the :data:`PATTERNS` with a sensible default toolset."""
    python = make_python_tool(timeout_s=10)
    match pattern:
        case "react":
            pad = Scratchpad()
            return ReActAgent(
                providers("react"),
                [calculator, current_time, python, *pad.as_tools()],
                approver=approver,
                max_steps=max_steps,
            )
        case "plan":
            return PlanAndExecuteAgent(
                providers("planner"),
                ReActAgent(
                    providers("executor"),
                    [calculator, python],
                    name="executor",
                    approver=approver,
                    max_steps=max_steps,
                ),
            )
        case "reflect":
            return ReflectionAgent(providers("generator"), providers("critic"))
        case "router":
            return RouterAgent(
                providers("classifier"),
                [
                    Route(
                        "math",
                        "Questions that need exact arithmetic or calculation.",
                        ReActAgent(
                            providers("math"), [calculator], name="math", max_steps=max_steps
                        ),
                    ),
                    Route(
                        "writing",
                        "Explanations, drafting and any other writing.",
                        ReflectionAgent(providers("generator"), providers("critic"), name="writer"),
                    ),
                ],
                fallback="writing",
            )
        case "supervisor":
            return SupervisorAgent(
                providers("supervisor"),
                [
                    Worker(
                        "analyst",
                        "Does exact calculations and can run Python code.",
                        ReActAgent(
                            providers("analyst"),
                            [calculator, python],
                            name="analyst",
                            approver=approver,
                            max_steps=max_steps,
                        ),
                    ),
                    Worker(
                        "writer",
                        "Writes clear, well-structured prose and self-reviews it.",
                        ReflectionAgent(providers("generator"), providers("critic"), name="writer"),
                    ),
                ],
                max_steps=max_steps,
            )
        case _:
            raise ValueError(f"unknown pattern {pattern!r}; choose one of {', '.join(PATTERNS)}")

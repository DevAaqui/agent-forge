"""Supervisor / worker orchestration.

A supervisor agent coordinates a team of worker agents. Each worker is exposed to the
supervisor *as a tool* (``delegate_to_<worker>``), so delegation reuses the exact same
machinery as any other tool call:

* the supervisor's ReAct loop decides who to call, with what sub-task, and when it is
  done;
* independent delegations requested in the same turn run in parallel threads;
* each worker runs its own loop with its own tools, and its spans nest under the
  supervisor's tool call in the trace;
* the worker's final answer comes back to the supervisor as the tool result.

Workers never talk to each other directly; everything flows through the supervisor,
which keeps the system easy to reason about and to trace.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from agent_forge.agents.base import Agent, AgentResult
from agent_forge.agents.react import ReActAgent
from agent_forge.llm.base import LLMProvider
from agent_forge.tools.base import Tool, ToolInputError
from agent_forge.tracing.tracer import Tracer

SUPERVISOR_PROMPT = """You are a supervisor coordinating a team of specialist workers. \
Break the task into sub-tasks and delegate each one to the most suitable worker using the \
delegate_to_* tools. Give workers complete, self-contained instructions: they cannot see \
the conversation. Delegate independent sub-tasks in the same turn so they run in parallel. \
Review what workers return, delegate follow-ups if something is missing, then write the \
final answer yourself.

Workers:
{workers}"""


@dataclass
class Worker:
    name: str
    description: str
    agent: Agent


class DelegateTool(Tool):
    """Wraps a worker agent as a tool with a single ``task`` argument."""

    def __init__(self, worker: Worker) -> None:
        self.worker = worker
        self.name = f"delegate_to_{re.sub(r'[^a-zA-Z0-9_]', '_', worker.name)}"
        self.description = f"Delegate a sub-task to the {worker.name} worker. {worker.description}"

    @property
    def input_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "task": {
                    "type": "string",
                    "description": "Complete, self-contained instructions for the worker.",
                }
            },
            "required": ["task"],
            "additionalProperties": False,
        }

    def run(self, arguments: dict[str, Any]) -> str:
        task = arguments.get("task")
        if not isinstance(task, str) or not task.strip():
            raise ToolInputError("'task' must be a non-empty string")
        # No tracer argument: the worker joins the active trace via context.
        result: AgentResult = self.worker.agent.run(task)
        if result.stop_reason in ("final_answer", "approved", "stop_condition"):
            return result.output
        return f"[worker stopped early: {result.stop_reason}] {result.output}"


class SupervisorAgent(Agent):
    def __init__(
        self,
        provider: LLMProvider,
        workers: Sequence[Worker],
        *,
        name: str = "supervisor",
        description: str = "Coordinates specialist worker agents.",
        max_steps: int = 8,
        parallel_delegation: bool = True,
    ) -> None:
        if not workers:
            raise ValueError("a supervisor needs at least one worker")
        self.workers = list(workers)
        self.name = name
        self.description = description
        roster = "\n".join(f"- {w.name}: {w.description}" for w in self.workers)
        self._loop = ReActAgent(
            provider,
            tools=[DelegateTool(w) for w in self.workers],
            name=name,
            system_prompt=SUPERVISOR_PROMPT.format(workers=roster),
            max_steps=max_steps,
            parallel_tool_calls=parallel_delegation,
        )

    def run(self, task: str, *, tracer: Tracer | None = None) -> AgentResult:
        result = self._loop.run(task, tracer=self._tracer(tracer))
        delegations = [
            {"worker": c.name.removeprefix("delegate_to_"), "task": c.arguments.get("task")}
            for m in result.messages
            for c in m.tool_calls
        ]
        return result.model_copy(
            update={"metadata": {**result.metadata, "delegations": delegations}}
        )

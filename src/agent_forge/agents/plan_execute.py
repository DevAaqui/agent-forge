"""Plan-and-Execute: decide the steps up front, then work through them one by one.

Compared with a plain ReAct loop, an explicit plan keeps long tasks on track, makes
progress inspectable, and lets a cheaper/faster model execute the individual steps.

1. **Plan**: a planner model turns the task into a short JSON list of steps.
2. **Execute**: each step is handed to an executor agent (a :class:`ReActAgent` with
   tools), together with the overall goal and the results of the earlier steps.
3. **Synthesize**: a final call combines the step results into one answer.

This implementation plans once. Re-planning after each step (adapting the plan to
surprises) is a natural extension: call the planner again with the results so far.
"""

from __future__ import annotations

import re

from pydantic import BaseModel, Field

from agent_forge.agents.base import Agent, AgentResult
from agent_forge.llm.base import LLMProvider
from agent_forge.llm.types import Message, Usage
from agent_forge.structured import parse_json_model
from agent_forge.tracing.tracer import Tracer

PLANNER_PROMPT = """You are a planner. Break the user's task into a short sequence of \
concrete, self-contained steps that an assistant with tools can execute one at a time. \
Use at most {max_steps} steps; fewer is better. Do not solve the task yourself.

Reply with JSON only, in this shape: {{"steps": ["first step", "second step"]}}"""

SYNTHESIZER_PROMPT = """You write the final answer for a task that was solved in steps. \
Using only the step results provided, answer the original task directly and concisely."""


class Plan(BaseModel):
    steps: list[str] = Field(min_length=1)


class StepRecord(BaseModel):
    step: str
    output: str
    stop_reason: str


def _fallback_plan(text: str) -> Plan | None:
    """Accept a numbered or bulleted list if the model ignored the JSON instruction."""
    steps = [
        m.group(1).strip() for m in re.finditer(r"^\s*(?:\d+[.)]|[-*])\s+(.+)$", text, re.MULTILINE)
    ]
    return Plan(steps=steps) if steps else None


class PlanAndExecuteAgent(Agent):
    def __init__(
        self,
        planner: LLMProvider,
        executor: Agent,
        *,
        synthesizer: LLMProvider | None = None,
        name: str = "plan_and_execute",
        description: str = "Plans multi-step tasks, then executes each step with tools.",
        max_plan_steps: int = 6,
    ) -> None:
        self.planner = planner
        self.executor = executor
        self.synthesizer = synthesizer or planner
        self.name = name
        self.description = description
        self.max_plan_steps = max_plan_steps

    def plan(self, task: str, tracer: Tracer) -> tuple[Plan, Usage]:
        with tracer.span("llm", f"planner:{self.planner.model}", input=task) as span:
            response = self.planner.complete(
                [Message.user(task)],
                system=PLANNER_PROMPT.format(max_steps=self.max_plan_steps),
            )
            span.usage = response.usage
            span.set_output(response.text)
        plan = (
            parse_json_model(response.text, Plan)
            or _fallback_plan(response.text)
            or Plan(steps=[task])  # degrade gracefully to a single-step plan
        )
        plan.steps = plan.steps[: self.max_plan_steps]
        tracer.event("decision", "plan", output=plan.steps)
        return plan, response.usage

    def run(self, task: str, *, tracer: Tracer | None = None) -> AgentResult:
        tracer = self._tracer(tracer)
        with tracer.span("agent", self.name, input=task) as agent_span:
            plan, usage = self.plan(task, tracer)
            records: list[StepRecord] = []
            for index, step in enumerate(plan.steps, 1):
                done = "\n".join(
                    f"{i}. {r.step}\n   Result: {r.output}" for i, r in enumerate(records, 1)
                )
                prompt = (
                    f"Overall goal: {task}\n\n"
                    f"Completed steps:\n{done or '(none yet)'}\n\n"
                    f"Your current step ({index}/{len(plan.steps)}): {step}\n"
                    "Do only this step and report its result."
                )
                with tracer.span("step", f"plan step {index}: {step}"):
                    result = self.executor.run(prompt, tracer=tracer)
                usage = usage + result.usage
                records.append(
                    StepRecord(step=step, output=result.output, stop_reason=result.stop_reason)
                )

            summary = "\n\n".join(
                f"Step {i}: {r.step}\nResult: {r.output}" for i, r in enumerate(records, 1)
            )
            with tracer.span("llm", f"synthesizer:{self.synthesizer.model}") as span:
                final = self.synthesizer.complete(
                    [Message.user(f"Task: {task}\n\n{summary}")], system=SYNTHESIZER_PROMPT
                )
                span.usage = final.usage
                span.set_output(final.text)
            usage = usage + final.usage
            agent_span.set_output(final.text)

        return AgentResult(
            output=final.text,
            stop_reason="final_answer",
            steps=len(records),
            usage=usage,
            metadata={"plan": plan.steps, "step_results": [r.model_dump() for r in records]},
            trace=tracer.trace,
        )

"""ReAct: the core agent loop (reason → act → observe → repeat).

The original ReAct paper had the model emit "Thought / Action / Observation" text that
was parsed with regexes. With native tool calling the loop is the same but sturdier:

1. Send the conversation and the tool schemas to the model.
2. If the response contains tool calls, execute them (in parallel when there are
   several), append the results, and go back to 1. Any text the model wrote alongside
   the calls is its visible reasoning, recorded as a ``thought`` span.
3. If the response has no tool calls, that text is the final answer.

The loop always terminates, for one of these reasons:

* ``final_answer``: the model replied without requesting tools;
* ``max_steps``: the step budget ran out (protects against loops and runaway cost);
* ``stop_condition``: a caller-supplied predicate fired, e.g. a "submit" tool was called;
* ``refusal`` / ``max_tokens``: the provider stopped the turn.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

from agent_forge.agents.base import Agent, AgentResult, AgentStopReason
from agent_forge.llm.base import LLMProvider
from agent_forge.llm.types import LLMResponse, Message, ToolResult, Usage
from agent_forge.memory.episodic import EpisodicMemory
from agent_forge.memory.scratchpad import trim_history
from agent_forge.tools.approval import Approver
from agent_forge.tools.base import Tool
from agent_forge.tools.executor import ToolExecutor
from agent_forge.tracing.tracer import Tracer

DEFAULT_SYSTEM_PROMPT = """You are a capable assistant that solves tasks step by step using \
the tools provided. Use a tool whenever it gives a more reliable answer than guessing (for \
example, arithmetic or looking something up). When several tool calls do not depend on each \
other, request them together in one turn. If a tool returns an error, read it and correct \
your call. When you have enough information, reply with the final answer and no tool calls."""

StopCondition = Callable[[LLMResponse, list[ToolResult]], bool]


def stop_on_tool(name: str) -> StopCondition:
    """Stop the loop as soon as ``name`` has been called successfully.

    Useful for a terminal "submit_answer" tool: the tool's result becomes the output.
    """

    def condition(response: LLMResponse, results: list[ToolResult]) -> bool:
        return any(r.name == name and not r.is_error for r in results)

    return condition


class ReActAgent(Agent):
    def __init__(
        self,
        provider: LLMProvider,
        tools: Sequence[Tool] = (),
        *,
        name: str = "react",
        description: str = "General-purpose tool-using agent.",
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        max_steps: int = 10,
        parallel_tool_calls: bool = True,
        approver: Approver | None = None,
        stop_when: StopCondition | None = None,
        memory: EpisodicMemory | None = None,
        max_history_chars: int | None = None,
        max_tokens: int | None = None,
    ) -> None:
        if max_steps < 1:
            raise ValueError("max_steps must be >= 1")
        self.provider = provider
        self.tools = list(tools)
        self.name = name
        self.description = description
        self.system_prompt = system_prompt
        self.max_steps = max_steps
        self.parallel_tool_calls = parallel_tool_calls
        self.approver = approver
        self.stop_when = stop_when
        self.memory = memory
        self.max_history_chars = max_history_chars
        self.max_tokens = max_tokens

    def _system_prompt(self, task: str) -> str:
        if self.memory is None:
            return self.system_prompt
        context = self.memory.context_for(task)
        return f"{self.system_prompt}\n\n{context}" if context else self.system_prompt

    def run(
        self,
        task: str,
        *,
        tracer: Tracer | None = None,
        history: Sequence[Message] = (),
    ) -> AgentResult:
        tracer = self._tracer(tracer)
        executor = ToolExecutor(self.tools, approver=self.approver, tracer=tracer)
        messages: list[Message] = [*history, Message.user(task)]
        usage = Usage()

        def finish(output: str, reason: AgentStopReason, steps: int) -> AgentResult:
            agent_span.set_output(output)
            agent_span.metadata["stop_reason"] = reason
            if self.memory is not None:
                with tracer.span("memory", "record episode"):
                    self.memory.record(task, output, messages)
            return AgentResult(
                output=output,
                stop_reason=reason,
                steps=steps,
                usage=usage,
                messages=messages,
                trace=tracer.trace,
            )

        with tracer.span("agent", self.name, input=task) as agent_span:
            system = self._system_prompt(task)
            for step in range(1, self.max_steps + 1):
                with tracer.span("step", f"step {step}"):
                    context = (
                        trim_history(messages, self.max_history_chars)
                        if self.max_history_chars
                        else messages
                    )
                    with tracer.span(
                        "llm",
                        f"{self.provider.name}:{self.provider.model}",
                        input=context[-1].content,
                    ) as llm_span:
                        response = self.provider.complete(
                            context, system=system, tools=executor.specs, max_tokens=self.max_tokens
                        )
                        llm_span.usage = response.usage
                        llm_span.metadata["stop_reason"] = response.stop_reason
                        llm_span.set_output(
                            [f"{c.name}({c.arguments})" for c in response.tool_calls]
                            if response.tool_calls
                            else response.text
                        )
                    usage = usage + response.usage
                    messages.append(response.to_message())

                    if response.stop_reason == "refusal":
                        return finish(
                            response.text or "The model declined this request.", "refusal", step
                        )
                    if not response.tool_calls:
                        reason: AgentStopReason = (
                            "max_tokens" if response.stop_reason == "max_tokens" else "final_answer"
                        )
                        return finish(response.text, reason, step)

                    if response.text.strip():
                        tracer.event("thought", "reasoning", output=response.text)
                    results = executor.execute_many(
                        response.tool_calls, parallel=self.parallel_tool_calls
                    )
                    messages.append(Message.tool(results))

                    if self.stop_when is not None and self.stop_when(response, results):
                        return finish(results[-1].content, "stop_condition", step)

            last_text = next(
                (m.content for m in reversed(messages) if m.role == "assistant" and m.content), ""
            )
            output = f"Stopped after {self.max_steps} steps without a final answer."
            if last_text:
                output += f" Last reasoning: {last_text}"
            return finish(output, "max_steps", self.max_steps)

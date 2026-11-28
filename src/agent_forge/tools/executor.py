"""Executes tool calls: lookup, approval, validation, error feedback, tracing, parallelism.

The executor is where "the model asked for X" turns into "X happened". It never raises
for a bad tool call. Unknown tools, invalid arguments, denied approvals and exceptions
all become ``ToolResult(is_error=True)`` with a message written for the model, so the
agent loop can keep going and the model can correct itself.

Parallel execution: when a model emits several tool calls in one turn they are
independent by construction (the model has not seen any of their results yet), so
:meth:`ToolExecutor.execute_many` runs them on a thread pool. Approvals are resolved
*serially first*, so a human is never asked two questions at once, and results are
returned in the original order.
"""

from __future__ import annotations

import contextvars
from collections.abc import Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor

from agent_forge.llm.types import ToolCall, ToolResult, ToolSpec
from agent_forge.tools.approval import Approver, deny_all, normalize
from agent_forge.tools.base import Tool, ToolInputError
from agent_forge.tracing.tracer import Tracer

MAX_RESULT_CHARS = 20_000


def _truncate(text: str, limit: int = MAX_RESULT_CHARS) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n... [truncated {len(text) - limit} characters]"


class ToolExecutor:
    """Runs tool calls against a fixed set of tools."""

    def __init__(
        self,
        tools: Iterable[Tool],
        *,
        approver: Approver | None = None,
        tracer: Tracer | None = None,
        max_workers: int = 8,
    ) -> None:
        self.tools: dict[str, Tool] = {}
        for t in tools:
            if t.name in self.tools:
                raise ValueError(f"duplicate tool name {t.name!r}")
            self.tools[t.name] = t
        self.approver: Approver = approver or deny_all
        self.tracer = tracer or Tracer("tools")
        self.max_workers = max_workers

    @property
    def specs(self) -> list[ToolSpec]:
        return [t.spec for t in self.tools.values()]

    # -- approval -----------------------------------------------------------------

    def _check_approval(self, call: ToolCall) -> ToolResult | None:
        """Return an error result if the call is not approved, else ``None``."""
        tool = self.tools.get(call.name)
        if tool is None or not tool.requires_approval:
            return None
        decision = normalize(self.approver(call, tool))
        self.tracer.event(
            "decision",
            f"approval: {call.name}",
            output={"approved": decision.approved, "reason": decision.reason},
        )
        if decision.approved:
            return None
        return ToolResult(
            call_id=call.id,
            name=call.name,
            content=(
                f"The user denied permission to run '{call.name}'. Reason: {decision.reason}. "
                "Do not retry the same call; choose another approach or explain what you need."
            ),
            is_error=True,
        )

    # -- execution ----------------------------------------------------------------

    def _run(self, call: ToolCall) -> ToolResult:
        with self.tracer.span("tool", call.name, input=call.arguments, call_id=call.id) as span:
            tool = self.tools.get(call.name)
            if tool is None:
                available = ", ".join(sorted(self.tools)) or "(none)"
                result = ToolResult(
                    call_id=call.id,
                    name=call.name,
                    content=f"Unknown tool '{call.name}'. Available tools: {available}.",
                    is_error=True,
                )
            else:
                try:
                    content = tool.run(call.arguments)
                    result = ToolResult(call_id=call.id, name=call.name, content=_truncate(content))
                except ToolInputError as exc:
                    result = ToolResult(
                        call_id=call.id,
                        name=call.name,
                        content=f"{exc}\nFix the arguments and call the tool again.",
                        is_error=True,
                    )
                except Exception as exc:  # tool bugs must not crash the agent loop
                    result = ToolResult(
                        call_id=call.id,
                        name=call.name,
                        content=f"Tool '{call.name}' failed: {type(exc).__name__}: {exc}",
                        is_error=True,
                    )
            span.set_output(result.content)
            span.metadata["is_error"] = result.is_error
            return result

    def execute(self, call: ToolCall) -> ToolResult:
        return self._check_approval(call) or self._run(call)

    def execute_many(self, calls: Sequence[ToolCall], *, parallel: bool = True) -> list[ToolResult]:
        """Execute calls (concurrently if ``parallel``), preserving order."""
        results: list[ToolResult | None] = [self._check_approval(c) for c in calls]
        pending = [i for i, r in enumerate(results) if r is None]

        if parallel and len(pending) > 1:
            with ThreadPoolExecutor(max_workers=min(self.max_workers, len(pending))) as pool:
                # Copy the context per task so spans nest under the current step.
                futures = {
                    i: pool.submit(contextvars.copy_context().run, self._run, calls[i])
                    for i in pending
                }
                for i, future in futures.items():
                    results[i] = future.result()
        else:
            for i in pending:
                results[i] = self._run(calls[i])
        return [r for r in results if r is not None]

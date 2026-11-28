"""Human-in-the-loop approval for dangerous tools.

Tools created with ``requires_approval=True`` are never executed until an *approver*
says yes. An approver is any callable ``(call, tool) -> ApprovalDecision | bool``.
Denials are not exceptions: they are returned to the model as an error tool result
("the user denied this action because ..."), so the agent can adapt its plan.

Without an approver, flagged tools are denied. Failing closed is the safe default.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt

from agent_forge.llm.types import ToolCall

if TYPE_CHECKING:
    from agent_forge.tools.base import Tool


@dataclass(frozen=True)
class ApprovalDecision:
    approved: bool
    reason: str = ""


class Approver(Protocol):
    def __call__(self, call: ToolCall, tool: Tool) -> ApprovalDecision | bool: ...


def auto_approve(call: ToolCall, tool: Tool) -> ApprovalDecision:
    """Approve everything. Only for tests and trusted, sandboxed environments."""
    return ApprovalDecision(True, "auto-approved")


def deny_all(call: ToolCall, tool: Tool) -> ApprovalDecision:
    return ApprovalDecision(False, "no approver is configured for dangerous tools")


class PolicyApprover:
    """Approve automatically when a rule allows it, otherwise defer to another approver.

    Example: auto-approve refunds under $50, ask a human for anything larger::

        PolicyApprover(lambda call: call.arguments["amount"] < 50, fallback=ConsoleApprover())
    """

    def __init__(
        self,
        rule: Callable[[ToolCall], bool],
        *,
        fallback: Approver = deny_all,
        reason: str = "allowed by policy",
    ) -> None:
        self.rule = rule
        self.fallback = fallback
        self.reason = reason

    def __call__(self, call: ToolCall, tool: Tool) -> ApprovalDecision | bool:
        if self.rule(call):
            return ApprovalDecision(True, self.reason)
        return self.fallback(call, tool)


class ConsoleApprover:
    """Ask a human in the terminal: approve, deny, or deny with a note for the model."""

    def __init__(self, console: Console | None = None) -> None:
        self.console = console or Console()

    def __call__(self, call: ToolCall, tool: Tool) -> ApprovalDecision:
        args = json.dumps(call.arguments, indent=2, default=str)
        self.console.print(
            Panel(
                f"[bold]{tool.name}[/]\n{tool.description}\n\n[dim]arguments:[/]\n{args}",
                title="[bold yellow]Approval required[/]",
                border_style="yellow",
            )
        )
        answer = Prompt.ask(
            "Allow this call?", choices=["y", "n"], default="n", console=self.console
        )
        if answer == "y":
            return ApprovalDecision(True, "approved by user")
        note = Prompt.ask("Reason to give the agent (optional)", default="", console=self.console)
        return ApprovalDecision(False, note or "denied by user")


def normalize(decision: ApprovalDecision | bool) -> ApprovalDecision:
    if isinstance(decision, ApprovalDecision):
        return decision
    return ApprovalDecision(bool(decision), "approved" if decision else "denied")

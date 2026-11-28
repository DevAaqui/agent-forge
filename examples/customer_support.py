"""Customer support: route each ticket to a specialist, with human approval for refunds.

* A **router** classifies the ticket as billing, technical or general.
* The **billing** agent can look up invoices and issue refunds. ``issue_refund`` is
  flagged ``requires_approval``: refunds up to $50 are auto-approved by policy, larger
  ones go to a human (in the terminal), or are denied when running non-interactively.
* The **technical** agent searches a small help-center knowledge base.
* The **general** agent answers without tools.

All customer data here is made up.

    uv run python examples/customer_support.py                        # offline, scripted
    uv run python examples/customer_support.py anthropic "My invoice INV-1002 charged me twice"
"""

from __future__ import annotations

import sys
from collections.abc import Sequence
from typing import Any

from agent_forge import ReActAgent, Route, RouterAgent, get_provider, render_trace, tool
from agent_forge.agents import AgentResult
from agent_forge.llm import tool_call
from agent_forge.llm.fake import Step, last_tool_results
from agent_forge.llm.types import Message, ToolCall, ToolSpec
from agent_forge.memory import VectorMemory
from agent_forge.tools import (
    Approver,
    ConsoleApprover,
    FunctionTool,
    PolicyApprover,
    Tool,
    deny_all,
)

DEFAULT_TICKET = (
    "Hi, I was charged twice for invoice INV-1001 this month. Can I get the duplicate back?"
)
AUTO_REFUND_LIMIT = 50.0

INVOICES: dict[str, dict[str, Any]] = {
    "INV-1001": {"customer": "Dana", "amount": 29.0, "status": "paid", "note": "duplicate charge"},
    "INV-1002": {"customer": "Lee", "amount": 240.0, "status": "paid", "note": ""},
}
HELP_CENTER = [
    "To reset your password, open Settings > Security and choose 'Send reset link'.",
    "Error 502 during upload usually means the file exceeds the 25 MB limit; compress it.",
    "Two-factor codes expire after 30 seconds; check that your phone's clock is synced.",
    "The desktop app requires macOS 13+ or Windows 10+; older versions crash on start.",
]
refunds_issued: list[dict[str, object]] = []


@tool
def lookup_invoice(invoice_id: str) -> dict[str, Any]:
    """Look up an invoice by id (e.g. "INV-1001")."""
    if invoice_id not in INVOICES:
        raise KeyError(f"no invoice {invoice_id}")
    return {"invoice_id": invoice_id, **INVOICES[invoice_id]}


@tool(requires_approval=True)
def issue_refund(invoice_id: str, amount: float, reason: str) -> str:
    """Refund part or all of an invoice. Requires approval.

    Args:
        invoice_id: The invoice to refund.
        amount: Amount in USD; must not exceed the invoice amount.
        reason: Short justification recorded with the refund.
    """
    invoice = INVOICES.get(invoice_id)
    if invoice is None:
        raise KeyError(f"no invoice {invoice_id}")
    if not 0 < amount <= invoice["amount"]:
        raise ValueError(f"amount must be between 0 and {invoice['amount']}")
    refunds_issued.append({"invoice_id": invoice_id, "amount": amount, "reason": reason})
    return f"Refund of ${amount:.2f} issued for {invoice_id}."


def build_kb_tool() -> FunctionTool:
    kb = VectorMemory()
    for article in HELP_CENTER:
        kb.add(article)

    @tool
    def search_help_center(query: str) -> str:
        """Search help-center articles for troubleshooting steps."""
        hits = kb.search(query, k=2)
        return "\n".join(f"- {h.record.text}" for h in hits) or "No articles found."

    return search_help_center


def refund_approver(interactive: bool) -> Approver:
    def small_refund(call: ToolCall) -> bool:
        return float(call.arguments.get("amount", 0)) <= AUTO_REFUND_LIMIT

    return PolicyApprover(
        small_refund,
        fallback=ConsoleApprover() if interactive else deny_all,
        reason=f"refund within the ${AUTO_REFUND_LIMIT:.0f} auto-approval policy",
    )


# -- offline scripts --------------------------------------------------------------------


def _classify(messages: list[Message], tools: list[ToolSpec]) -> str:
    text = messages[0].content.lower()
    if any(w in text for w in ("charge", "invoice", "refund", "bill")):
        route = "billing"
    elif any(w in text for w in ("error", "crash", "password", "login", "bug")):
        route = "technical"
    else:
        route = "general"
    return f'{{"route": "{route}", "reason": "(scripted) keyword match"}}'


BILLING_SCRIPT = [
    tool_call("lookup_invoice", {"invoice_id": "INV-1001"}),
    tool_call(
        "issue_refund",
        {"invoice_id": "INV-1001", "amount": 29.0, "reason": "duplicate charge"},
        thought="The invoice notes a duplicate charge of $29, within policy.",
    ),
    lambda m, t: f"Sorry about that! {last_tool_results(m)[0]} It should appear in 3-5 days.",
]
TECHNICAL_SCRIPT = [
    tool_call("search_help_center", {"query": "error during upload"}),
    lambda m, t: "Here's what usually fixes it:\n" + last_tool_results(m)[0],
]
GENERAL_SCRIPT = ["Thanks for reaching out! How can I help?"]


def build_support_desk(provider_name: str, *, interactive: bool = False) -> RouterAgent:
    def specialist(name: str, script: list[Step], tools: Sequence[Tool], prompt: str) -> ReActAgent:
        return ReActAgent(
            get_provider(provider_name, fake_script=script),
            tools,
            name=name,
            system_prompt=prompt,
            approver=refund_approver(interactive),
            max_steps=6,
        )

    return RouterAgent(
        get_provider(provider_name, fake_script=[_classify]),
        [
            Route(
                "billing",
                "Charges, invoices, refunds and payment questions.",
                specialist(
                    "billing",
                    BILLING_SCRIPT,
                    [lookup_invoice, issue_refund],
                    "You are a billing specialist. Always look up the invoice before acting. "
                    "Only refund what the invoice supports, and tell the customer the outcome.",
                ),
            ),
            Route(
                "technical",
                "Errors, crashes, login and other product problems.",
                specialist(
                    "technical",
                    TECHNICAL_SCRIPT,
                    [build_kb_tool()],
                    "You are a support engineer. Search the help center and give concrete steps.",
                ),
            ),
            Route(
                "general",
                "Anything else: greetings, feedback, account questions.",
                specialist("general", GENERAL_SCRIPT, [], "You are a friendly support agent."),
            ),
        ],
        fallback="general",
    )


def main(provider_name: str = "fake", ticket: str = DEFAULT_TICKET) -> AgentResult:
    desk = build_support_desk(
        provider_name, interactive=provider_name != "fake" and sys.stdin.isatty()
    )
    result = desk.run(ticket)
    assert result.trace is not None
    render_trace(result.trace, preview_chars=90)
    print(f"\n[route: {result.metadata['route']}] {result.output}")
    print("refunds issued:", refunds_issued)
    return result


if __name__ == "__main__":
    main(*sys.argv[1:3])

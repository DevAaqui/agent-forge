"""Pretty terminal rendering of traces with ``rich``."""

from __future__ import annotations

import json
from typing import Any

from rich.console import Console
from rich.markup import escape
from rich.tree import Tree

from agent_forge.tracing.tracer import Span, Trace

_KIND_STYLE = {
    "agent": "bold magenta",
    "step": "bold blue",
    "llm": "cyan",
    "tool": "green",
    "thought": "yellow",
    "decision": "bold yellow",
    "memory": "bright_black",
}


def _preview(value: Any, limit: int = 120) -> str:
    if value is None:
        return ""
    text = value if isinstance(value, str) else json.dumps(value, default=str)
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _label(span: Span, preview_chars: int) -> str:
    style = _KIND_STYLE.get(span.kind, "white")
    parts = [f"[{style}]{span.kind}[/] {escape(span.name)}"]
    if span.kind not in ("thought", "decision"):
        parts.append(f"[dim]{span.duration_ms:,.0f} ms[/]")
    if span.usage:
        parts.append(f"[dim]{span.usage.input_tokens} in / {span.usage.output_tokens} out tok[/]")
    if span.error:
        parts.append(f"[bold red]error: {escape(span.error)}[/]")
    elif span.metadata.get("is_error"):
        parts.append("[red]tool error[/]")
    label = "  ".join(parts)
    if span.kind == "tool" and span.input is not None:
        label += f"\n[dim]args:[/] {escape(_preview(span.input, preview_chars))}"
    if span.output is not None:
        label += f"\n[dim]→[/] {escape(_preview(span.output, preview_chars))}"
    return label


def build_tree(trace: Trace, *, preview_chars: int = 120) -> Tree:
    usage = trace.usage
    root = Tree(
        f"[bold]trace[/] {escape(trace.name)}  [dim]{trace.duration_ms:,.0f} ms · "
        f"{len(trace.find('llm'))} LLM calls · {len(trace.find('tool'))} tool calls · "
        f"{usage.input_tokens} in / {usage.output_tokens} out tokens[/]"
    )

    def attach(node: Tree, parent_id: str | None) -> None:
        for span in sorted(trace.children(parent_id), key=lambda s: s.started_at):
            attach(node.add(_label(span, preview_chars)), span.id)

    attach(root, None)
    return root


def render_trace(trace: Trace, console: Console | None = None, *, preview_chars: int = 120) -> None:
    """Print a trace as a tree: agents → steps → LLM calls, thoughts and tool calls."""
    (console or Console()).print(build_tree(trace, preview_chars=preview_chars))

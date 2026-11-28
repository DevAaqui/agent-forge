"""``agent-forge`` command-line interface."""

from __future__ import annotations

import sys
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import typer
from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from agent_forge.demo import PATTERNS, ProviderFactory, build_agent, demo_provider_factory
from agent_forge.llm.base import LLMProvider, ProviderError
from agent_forge.llm.registry import get_provider
from agent_forge.tools.approval import Approver, ConsoleApprover, auto_approve, deny_all
from agent_forge.tracing import Trace, Tracer, render_trace

app = typer.Typer(
    help="Run LLM agent patterns from scratch, inspect their traces, and serve tools over MCP.",
    no_args_is_help=True,
    add_completion=False,
)
mcp_app = typer.Typer(help="The agent-forge MCP server.", no_args_is_help=True)
trace_app = typer.Typer(help="Inspect saved traces.", no_args_is_help=True)
app.add_typer(mcp_app, name="mcp")
app.add_typer(trace_app, name="trace")

console = Console()


class Pattern(StrEnum):
    react = "react"
    plan = "plan"
    reflect = "reflect"
    router = "router"
    supervisor = "supervisor"


class ProviderName(StrEnum):
    anthropic = "anthropic"
    openai = "openai"
    ollama = "ollama"
    fake = "fake"


class ApprovalMode(StrEnum):
    ask = "ask"
    auto = "auto"
    deny = "deny"


assert {p.value for p in Pattern} == set(PATTERNS)


@app.command()
def run(
    pattern: Annotated[Pattern, typer.Argument(help="Agent pattern to run.")],
    task: Annotated[str, typer.Argument(help="The task for the agent.")],
    provider: Annotated[
        ProviderName,
        typer.Option("--provider", "-p", help="LLM backend. 'fake' = offline scripted demo."),
    ] = ProviderName.anthropic,
    model: Annotated[
        str | None, typer.Option("--model", "-m", help="Override the model id.")
    ] = None,
    max_steps: Annotated[int, typer.Option(help="Step budget for tool loops.")] = 10,
    approve: Annotated[
        ApprovalMode, typer.Option(help="How to handle tools flagged as dangerous.")
    ] = ApprovalMode.ask,
    trace_out: Annotated[
        Path | None, typer.Option("--trace-out", help="Write the trace as JSON to this path.")
    ] = None,
    show_trace: Annotated[bool, typer.Option(help="Render the trace tree after the run.")] = True,
) -> None:
    """Run an agent PATTERN on TASK."""
    load_dotenv()
    factory: ProviderFactory
    if provider is ProviderName.fake:
        factory = demo_provider_factory()
    else:
        try:
            shared = get_provider(provider.value, model)
        except ProviderError as exc:
            console.print(f"[red]{exc}[/]")
            raise typer.Exit(1) from exc

        def factory(role: str) -> LLMProvider:
            return shared  # providers are stateless, so every role can share one

    approver: Approver = {
        ApprovalMode.ask: ConsoleApprover(console),
        ApprovalMode.auto: auto_approve,
        ApprovalMode.deny: deny_all,
    }[approve]
    agent = build_agent(pattern.value, factory, approver=approver, max_steps=max_steps)

    tracer = Tracer(f"{pattern.value}: {task[:60]}")
    try:
        result = agent.run(task, tracer=tracer)
    except ProviderError as exc:
        console.print(f"[red]Provider error:[/] {exc}")
        if trace_out:
            tracer.trace.save(trace_out)
        raise typer.Exit(1) from exc

    if show_trace:
        render_trace(tracer.trace, console)
    usage = tracer.trace.usage
    console.print(
        Panel(
            result.output,
            title=f"[bold]{pattern.value}[/] · {result.stop_reason}",
            subtitle=f"{usage.input_tokens} in / {usage.output_tokens} out tokens",
            border_style="green"
            if result.stop_reason in ("final_answer", "approved")
            else "yellow",
        )
    )
    if trace_out:
        console.print(f"[dim]trace written to {tracer.trace.save(trace_out)}[/]")


@app.command()
def providers() -> None:
    """List supported providers and their default models."""
    from agent_forge.llm import anthropic_provider, ollama_provider, openai_provider

    table = Table("provider", "default model", "configure with")
    table.add_row(
        "anthropic", anthropic_provider.DEFAULT_MODEL, "ANTHROPIC_API_KEY, ANTHROPIC_MODEL"
    )
    table.add_row("openai", openai_provider.DEFAULT_MODEL, "OPENAI_API_KEY, OPENAI_MODEL")
    table.add_row("ollama", ollama_provider.DEFAULT_MODEL, "OLLAMA_HOST, OLLAMA_MODEL")
    table.add_row("fake", "scripted", "nothing (offline)")
    console.print(table)


@trace_app.command("show")
def trace_show(
    path: Annotated[Path, typer.Argument(exists=True, dir_okay=False, help="Trace JSON file.")],
    preview_chars: Annotated[int, typer.Option(help="Characters of input/output to show.")] = 120,
) -> None:
    """Pretty-print a saved trace."""
    render_trace(Trace.load(path), console, preview_chars=preview_chars)


@mcp_app.command("serve")
def mcp_serve(
    root: Annotated[
        Path | None, typer.Option(help="Sandbox directory for notes and file search.")
    ] = None,
) -> None:
    """Run the MCP server over stdio (for Claude Desktop, Claude Code, or MCPToolset)."""
    from agent_forge.mcp.server import main

    main(["--root", str(root)] if root else [])


@mcp_app.command("tools")
def mcp_tools(
    root: Annotated[Path | None, typer.Option(help="Sandbox directory.")] = None,
) -> None:
    """Start the server as a subprocess, connect as a client, and list its tools."""
    from agent_forge.mcp.client import MCPToolset

    args = ["-m", "agent_forge.mcp.server", *(["--root", str(root)] if root else [])]
    with MCPToolset.stdio(sys.executable, args) as toolset:
        table = Table("tool", "description", "arguments")
        for t in toolset.tools:
            props = ", ".join(t.input_schema.get("properties", {}))
            table.add_row(t.name, t.description.splitlines()[0], props)
        console.print(table)


if __name__ == "__main__":
    app()

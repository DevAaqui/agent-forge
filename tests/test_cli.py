from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from agent_forge.cli import app
from agent_forge.demo import PATTERNS, find_expression

runner = CliRunner()


@pytest.mark.parametrize("pattern", PATTERNS)
def test_every_pattern_runs_offline(pattern: str, tmp_path: Path) -> None:
    trace_path = tmp_path / f"{pattern}.json"
    result = runner.invoke(
        app, ["run", pattern, "What is 12 * (7 + 5)?", "-p", "fake", "--trace-out", str(trace_path)]
    )
    assert result.exit_code == 0, result.output
    assert "scripted demo" in result.output
    trace = json.loads(trace_path.read_text())
    assert trace["spans"], "trace should not be empty"


def test_trace_show(tmp_path: Path) -> None:
    trace_path = tmp_path / "t.json"
    runner.invoke(app, ["run", "react", "2 + 3", "-p", "fake", "--trace-out", str(trace_path)])
    result = runner.invoke(app, ["trace", "show", str(trace_path)])
    assert result.exit_code == 0
    assert "tool calculator" in result.output


def test_providers_command() -> None:
    result = runner.invoke(app, ["providers"])
    assert result.exit_code == 0
    assert "claude-sonnet-5-5" in result.output


def test_mcp_tools_command(tmp_path: Path) -> None:
    result = runner.invoke(app, ["mcp", "tools", "--root", str(tmp_path)])
    assert result.exit_code == 0, result.output
    assert "search_files" in result.output


def test_find_expression() -> None:
    assert find_expression("What is 2^8 - 1?") == "2**8 - 1"
    assert find_expression("no numbers here") == "17 * 23"

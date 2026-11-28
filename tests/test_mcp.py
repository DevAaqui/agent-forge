from __future__ import annotations

import json
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

from agent_forge.agents import ReActAgent
from agent_forge.llm import FakeProvider, ToolCall, tool_call
from agent_forge.llm.fake import last_tool_results
from agent_forge.mcp.client import MCPToolset
from agent_forge.mcp.server import build_server
from agent_forge.tools import ToolExecutor

EXPECTED_TOOLS = {
    "add_note",
    "list_notes",
    "search_notes",
    "delete_note",
    "calculate",
    "search_files",
    "read_file",
}


@pytest.fixture
def sandbox(tmp_path: Path) -> Path:
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "agents.md").write_text(
        "# Agents\nAn agent is an LLM in a loop with tools.\n"
    )
    (tmp_path / "data.csv").write_text("a,b\n1,2\n")
    return tmp_path


@pytest.fixture
def toolset(sandbox: Path) -> Iterator[MCPToolset]:
    with MCPToolset(build_server(sandbox)) as ts:
        yield ts


def run(toolset: MCPToolset, name: str, **arguments: object) -> tuple[bool, str]:
    result = ToolExecutor(toolset.tools).execute(ToolCall(id="1", name=name, arguments=arguments))
    return result.is_error, result.content


def test_lists_tools_with_schemas(toolset: MCPToolset) -> None:
    tools = {t.name: t for t in toolset.tools}
    assert set(tools) == EXPECTED_TOOLS
    assert tools["calculate"].input_schema["required"] == ["expression"]
    assert tools["add_note"].description.startswith("Save a note")


def test_notes_lifecycle(toolset: MCPToolset, sandbox: Path) -> None:
    error, content = run(
        toolset, "add_note", title="Groceries", body="eggs and milk", tags=["Home"]
    )
    assert not error
    note = json.loads(content)
    assert note["tags"] == ["home"]

    run(toolset, "add_note", title="Standup", body="discuss the agent tracing work")
    _, found = run(toolset, "search_notes", query="tracing agents")
    assert "Standup" in found
    assert "Groceries" not in found
    _, listed = run(toolset, "list_notes", tag="home")
    assert "Groceries" in listed
    assert "Standup" not in listed

    assert (sandbox / ".agent-forge-notes.json").exists()
    assert not run(toolset, "delete_note", note_id=note["id"])[0]
    error, content = run(toolset, "delete_note", note_id=note["id"])
    assert error
    assert "no note with id" in content


def test_calculator_and_errors(toolset: MCPToolset) -> None:
    assert run(toolset, "calculate", expression="2 ** 10 / 4") == (False, "256.0")
    error, content = run(toolset, "calculate", expression="1 / 0")
    assert error
    assert "division by zero" in content
    error, content = run(toolset, "calculate")
    assert error
    assert "expression" in content


def test_file_search_is_confined_to_the_sandbox(toolset: MCPToolset) -> None:
    _, found = run(toolset, "search_files", pattern="*.md", contains="loop")
    assert '"path": "docs/agents.md"' in found
    assert '"line": 2' in found
    assert not run(toolset, "read_file", path="docs/agents.md")[0]

    error, content = run(toolset, "read_file", path="../../etc/passwd")
    assert error
    assert "outside the sandbox root" in content
    error, content = run(toolset, "read_file", path="missing.txt")
    assert error
    assert "is not a file" in content


def test_file_search_skips_symlinks_that_escape_the_sandbox(tmp_path: Path) -> None:
    root = tmp_path / "root"
    outside = tmp_path / "outside"
    root.mkdir()
    outside.mkdir()
    (outside / "secret.txt").write_text("secret api_key=hunter2\n")
    (root / "notes.txt").write_text("nothing secret here\n")
    (root / "leak.txt").symlink_to(outside / "secret.txt")
    (root / "inner.txt").symlink_to(root / "notes.txt")

    with MCPToolset(build_server(root)) as ts:
        _, found = run(ts, "search_files", pattern="*.txt", contains="secret")
        assert "hunter2" not in found
        assert "leak.txt" not in found
        assert '"path": "inner.txt"' in found
        assert '"path": "notes.txt"' in found
        error, content = run(ts, "read_file", path="leak.txt")
        assert error
        assert "outside the sandbox root" in content


def test_agent_uses_mcp_tools(toolset: MCPToolset) -> None:
    provider = FakeProvider(
        [
            tool_call("calculate", {"expression": "6 * 7"}),
            lambda m, t: f"The server says {last_tool_results(m)[0]}",
        ]
    )
    result = ReActAgent(provider, toolset.tools).run("6 * 7 via MCP")
    assert result.output == "The server says 42.0"


def test_prefix_and_approval_flags(sandbox: Path) -> None:
    with MCPToolset(build_server(sandbox), prefix="ws_", approval_required={"delete_note"}) as ts:
        tools = {t.name: t for t in ts.tools}
        assert "ws_calculate" in tools
        assert tools["ws_delete_note"].requires_approval
        assert not tools["ws_add_note"].requires_approval


def test_stdio_transport(sandbox: Path) -> None:
    args = ["-m", "agent_forge.mcp.server", "--root", str(sandbox)]
    with MCPToolset.stdio(sys.executable, args) as ts:
        assert {t.name for t in ts.tools} == EXPECTED_TOOLS
        assert run(ts, "calculate", expression="1 + 1") == (False, "2.0")


def test_using_a_closed_toolset_fails_clearly(sandbox: Path) -> None:
    ts = MCPToolset(build_server(sandbox))
    with pytest.raises(RuntimeError, match="not connected"):
        ts.call("calculate", {"expression": "1"})

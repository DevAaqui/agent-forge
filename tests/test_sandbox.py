from __future__ import annotations

import pytest

from agent_forge.llm.types import ToolCall
from agent_forge.tools import ToolExecutor, auto_approve, make_python_tool, run_python


def test_captures_stdout() -> None:
    result = run_python("print(sum(range(10)))")
    assert result.ok
    assert result.stdout.strip() == "45"
    assert "[exit code 0]" in result.to_text()


def test_reports_exceptions() -> None:
    result = run_python("raise ValueError('boom')")
    assert result.exit_code == 1
    assert "ValueError: boom" in result.stderr


def test_timeout_kills_the_process() -> None:
    result = run_python("while True:\n    pass", timeout_s=1)
    assert result.timed_out
    assert result.duration_s < 5
    assert "timed out" in result.to_text()


def test_environment_is_scrubbed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SUPER_SECRET_TOKEN", "hunter2")
    result = run_python("import os; print(os.environ.get('SUPER_SECRET_TOKEN'))")
    assert result.stdout.strip() == "None"


def test_runs_in_a_throwaway_directory() -> None:
    result = run_python("import os; open('out.txt', 'w').write('hi'); print(os.getcwd())")
    assert "agent-forge-sandbox-" in result.stdout


def test_output_is_truncated() -> None:
    result = run_python("print('x' * 50_000)", max_output_chars=1000)
    assert "truncated" in result.stdout
    assert len(result.stdout) < 1100


def test_python_tool_requires_approval_by_default() -> None:
    python = make_python_tool()
    call = ToolCall(id="1", name="run_python", arguments={"code": "print(6 * 7)"})
    assert python.requires_approval
    assert ToolExecutor([python]).execute(call).is_error
    approved = ToolExecutor([python], approver=auto_approve).execute(call)
    assert "42" in approved.content

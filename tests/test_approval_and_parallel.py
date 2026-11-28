from __future__ import annotations

import time

from agent_forge.agents import ReActAgent
from agent_forge.llm import FakeProvider, reply, tool_call
from agent_forge.llm.types import ToolCall
from agent_forge.tools import (
    ApprovalDecision,
    PolicyApprover,
    ToolExecutor,
    auto_approve,
    tool,
)
from agent_forge.tracing import Tracer

deleted: list[str] = []


@tool(requires_approval=True)
def delete_file(path: str) -> str:
    """Delete a file."""
    deleted.append(path)
    return f"deleted {path}"


def setup_function() -> None:
    deleted.clear()


def test_flagged_tools_are_denied_without_an_approver() -> None:
    result = ToolExecutor([delete_file]).execute(
        ToolCall(id="1", name="delete_file", arguments={"path": "a"})
    )
    assert result.is_error
    assert "denied permission" in result.content
    assert deleted == []


def test_auto_approve_runs_the_tool() -> None:
    executor = ToolExecutor([delete_file], approver=auto_approve)
    result = executor.execute(ToolCall(id="1", name="delete_file", arguments={"path": "a"}))
    assert not result.is_error
    assert deleted == ["a"]


def test_policy_approver_with_human_fallback() -> None:
    asked: list[str] = []

    def human(call: ToolCall, _tool: object) -> ApprovalDecision:
        asked.append(call.arguments["path"])
        return ApprovalDecision(False, "not that one")

    approver = PolicyApprover(lambda c: c.arguments["path"].startswith("/tmp/"), fallback=human)
    executor = ToolExecutor([delete_file], approver=approver)
    ok = executor.execute(ToolCall(id="1", name="delete_file", arguments={"path": "/tmp/x"}))
    denied = executor.execute(ToolCall(id="2", name="delete_file", arguments={"path": "/etc/x"}))
    assert not ok.is_error
    assert denied.is_error
    assert "not that one" in denied.content
    assert deleted == ["/tmp/x"]
    assert asked == ["/etc/x"]


def test_denial_is_fed_back_to_the_model_and_traced() -> None:
    provider = FakeProvider(
        [tool_call("delete_file", {"path": "report.pdf"}), reply("I could not delete it.")]
    )
    tracer = Tracer()
    agent = ReActAgent(provider, [delete_file], approver=lambda c, t: False)
    result = agent.run("Delete report.pdf", tracer=tracer)

    assert result.output == "I could not delete it."
    tool_message = provider.calls[1].messages[-1]
    assert tool_message.role == "tool"
    assert tool_message.tool_results[0].is_error
    assert "denied" in tool_message.tool_results[0].content
    decisions = tracer.trace.find("decision")
    assert decisions[0].output == {"approved": False, "reason": "denied"}
    assert deleted == []


@tool
def slow_lookup(key: str) -> str:
    """Simulated I/O-bound lookup."""
    time.sleep(0.3)
    return key.upper()


CALLS = [ToolCall(id=str(i), name="slow_lookup", arguments={"key": k}) for i, k in enumerate("abc")]


def test_parallel_execution_is_concurrent_and_ordered() -> None:
    executor = ToolExecutor([slow_lookup])
    start = time.perf_counter()
    results = executor.execute_many(CALLS, parallel=True)
    elapsed = time.perf_counter() - start
    assert [r.content for r in results] == ["A", "B", "C"]
    assert elapsed < 0.8  # three 0.3 s calls overlapped (sequential would be >= 0.9 s)


def test_sequential_execution_for_comparison() -> None:
    start = time.perf_counter()
    ToolExecutor([slow_lookup]).execute_many(CALLS, parallel=False)
    assert time.perf_counter() - start >= 0.9


def test_parallel_tool_spans_nest_under_the_current_span() -> None:
    tracer = Tracer()
    executor = ToolExecutor([slow_lookup], tracer=tracer)
    with tracer.span("step", "parent") as parent:
        executor.execute_many(CALLS, parallel=True)
    tool_spans = tracer.trace.find("tool")
    assert len(tool_spans) == 3
    assert {s.parent_id for s in tool_spans} == {parent.id}

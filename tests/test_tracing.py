from __future__ import annotations

from pathlib import Path

import pytest
from rich.console import Console

from agent_forge.agents import ReActAgent
from agent_forge.llm import FakeProvider, Usage, reply, tool_call
from agent_forge.tools import calculator
from agent_forge.tracing import Trace, Tracer, render_trace


def test_spans_nest_and_record_errors() -> None:
    tracer = Tracer("demo")
    with tracer.span("agent", "outer") as outer:
        with tracer.span("llm", "call") as llm:
            llm.usage = Usage(input_tokens=10, output_tokens=5)
        tracer.event("thought", "hmm", output="thinking")
        with pytest.raises(RuntimeError), tracer.span("tool", "broken"):
            raise RuntimeError("bad")

    spans = {s.name: s for s in tracer.trace.spans}
    assert spans["call"].parent_id == outer.id
    assert spans["hmm"].parent_id == outer.id
    assert spans["broken"].error == "RuntimeError: bad"
    assert spans["outer"].duration_ms >= spans["call"].duration_ms
    assert tracer.trace.usage == Usage(input_tokens=10, output_tokens=5)
    assert Tracer.current() is None


def test_agent_trace_round_trips_through_json(tmp_path: Path) -> None:
    provider = FakeProvider([tool_call("calculator", {"expression": "2*21"}), reply("42")])
    result = ReActAgent(provider, [calculator]).run("2*21?")
    assert result.trace is not None
    path = result.trace.save(tmp_path / "trace.json")

    loaded = Trace.load(path)
    assert loaded == result.trace
    kinds = [s.kind for s in loaded.spans]
    assert kinds.count("llm") == 2
    assert kinds.count("tool") == 1
    tool_span = loaded.find("tool")[0]
    assert tool_span.input == {"expression": "2*21"}
    assert tool_span.output == "42"
    assert tool_span.metadata["is_error"] is False


def test_render_trace() -> None:
    provider = FakeProvider(
        [tool_call("calculator", {"expression": "1+1"}, thought="adding"), reply("2")]
    )
    tracer = Tracer("render-me")
    ReActAgent(provider, [calculator]).run("1+1", tracer=tracer)

    console = Console(record=True, width=120)
    render_trace(tracer.trace, console)
    text = console.export_text()
    assert "trace render-me" in text
    assert "2 LLM calls · 1 tool calls" in text
    assert "tool calculator" in text
    assert "thought reasoning" in text
    assert 'args: {"expression": "1+1"}' in text

from __future__ import annotations

from pathlib import Path

import numpy as np

from agent_forge.llm import FakeProvider, Message, ToolCall, ToolResult
from agent_forge.memory import (
    EpisodicMemory,
    HashingEmbedder,
    Scratchpad,
    VectorMemory,
    trim_history,
)


def test_hashing_embedder_is_deterministic_and_normalized() -> None:
    embedder = HashingEmbedder(dim=256)
    a, b = embedder.embed(["Agents call tools in a loop", "Agents call tools in a loop"])
    assert np.allclose(a, b)
    assert np.isclose(np.linalg.norm(a), 1.0)
    assert embedder.embed([""])[0].sum() == 0


def test_vector_memory_ranks_relevant_records_first() -> None:
    memory = VectorMemory()
    memory.add("The user prefers answers in metric units", kind="preference")
    memory.add("Paris is the capital of France")
    memory.add("Invoices are emailed on the first business day of the month")

    hits = memory.search("which units does the user prefer?", k=2)
    assert hits[0].record.text.startswith("The user prefers")
    assert hits[0].record.metadata == {"kind": "preference"}
    assert all(h.score > 0 for h in hits)
    assert memory.search("quantum chromodynamics") == []


def test_vector_memory_persists_and_deletes(tmp_path: Path) -> None:
    path = tmp_path / "memory.json"
    memory = VectorMemory(path=path)
    keep = memory.add("refunds take five business days")
    drop = memory.add("temporary note")
    assert memory.delete(drop.id)

    reloaded = VectorMemory(path=path)
    assert [r.id for r in reloaded.records] == [keep.id]
    assert reloaded.search("how long do refunds take")[0].record.id == keep.id


def test_memory_tools() -> None:
    memory = VectorMemory()
    remember, recall = memory.as_tools()
    assert remember.run({"text": "Aaron's favourite language is Rust"}).startswith("Stored memory")
    assert "Rust" in recall.run({"query": "favourite language"})
    assert recall.run({"query": "zebra migration"}) == "No relevant memories."


def test_scratchpad_tools_and_eviction() -> None:
    pad = Scratchpad(max_notes=2)
    write, read = pad.as_tools()
    for note in ["a", "b", "c"]:
        write.run({"note": note})
    assert read.run({}) == "1. b\n2. c"


def _turn(i: int) -> list[Message]:
    call = ToolCall(id=f"c{i}", name="t", arguments={})
    return [
        Message.assistant("x" * 100, [call]),
        Message.tool([ToolResult(call_id=f"c{i}", name="t", content="y" * 100)]),
    ]


def test_trim_history_never_orphans_tool_results() -> None:
    history = [Message.user("task"), *[m for i in range(5) for m in _turn(i)]]
    trimmed = trim_history(history, max_chars=500)
    assert trimmed[0].content == "task"
    assert "omitted" in trimmed[1].content
    assert trimmed[2].role == "assistant"
    assert trimmed[-1].role == "tool"
    assert len(trimmed) < len(history)
    assert trim_history(history, max_chars=10_000) == history


def test_episodic_memory_with_llm_summarizer() -> None:
    summarizer = FakeProvider(["User wanted a CSV summary; describe_dataset worked well."])
    memory = EpisodicMemory(summarizer=summarizer)
    summary = memory.record("Summarize sales.csv", "Revenue grew 12%.", [Message.user("hi")])
    assert summary.startswith("User wanted a CSV summary")
    assert "TASK: Summarize sales.csv" in summarizer.calls[0].messages[0].content
    assert "describe_dataset" in memory.context_for("csv summary of sales data")

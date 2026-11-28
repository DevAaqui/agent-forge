"""Episodic memory: summaries of past runs, recalled when a similar task comes up.

After a run, :meth:`EpisodicMemory.record` condenses the transcript into a short episode
("what was asked, what was done, what came out, what to remember"), using an LLM when
one is configured or a deterministic fallback otherwise. Episodes live in a
:class:`VectorMemory`, so :meth:`EpisodicMemory.context_for` can inject the most relevant
past experience into the next run's system prompt.
"""

from __future__ import annotations

from collections.abc import Sequence

from agent_forge.llm.base import LLMProvider
from agent_forge.llm.types import Message
from agent_forge.memory.vector import MemoryHit, VectorMemory

SUMMARY_PROMPT = """You maintain an agent's episodic memory. Summarize the run below in at \
most 3 sentences: what the user asked, which tools/approach worked (or failed), and the \
outcome. Write it so it is useful the next time a similar task comes up. Reply with the \
summary only."""


def render_transcript(messages: Sequence[Message], *, max_chars: int = 6000) -> str:
    lines: list[str] = []
    for m in messages:
        if m.role == "tool":
            lines.extend(f"TOOL RESULT {r.name}: {r.content[:300]}" for r in m.tool_results)
        else:
            if m.content:
                lines.append(f"{m.role.upper()}: {m.content}")
            lines.extend(f"TOOL CALL {c.name}({c.arguments})" for c in m.tool_calls)
    text = "\n".join(lines)
    return text if len(text) <= max_chars else text[-max_chars:]


class EpisodicMemory:
    def __init__(
        self, store: VectorMemory | None = None, summarizer: LLMProvider | None = None
    ) -> None:
        self.store = store or VectorMemory()
        self.summarizer = summarizer

    def summarize(self, task: str, outcome: str, messages: Sequence[Message]) -> str:
        if self.summarizer is not None:
            response = self.summarizer.complete(
                [
                    Message.user(
                        f"TASK: {task}\n\n{render_transcript(messages)}\n\nOUTCOME: {outcome}"
                    )
                ],
                system=SUMMARY_PROMPT,
                max_tokens=1024,
            )
            if response.text.strip():
                return response.text.strip()
        tools = sorted({c.name for m in messages for c in m.tool_calls})
        used = f" using {', '.join(tools)}" if tools else " without tools"
        return f"Task: {task.rstrip('.?! ')}. Solved{used}. Outcome: {outcome[:300]}"

    def record(self, task: str, outcome: str, messages: Sequence[Message] = ()) -> str:
        summary = self.summarize(task, outcome, messages)
        self.store.add(summary, kind="episode", task=task)
        return summary

    def recall(self, task: str, *, k: int = 3) -> list[MemoryHit]:
        return self.store.search(task, k=k, min_score=0.1)

    def context_for(self, task: str, *, k: int = 3) -> str:
        hits = self.recall(task, k=k)
        if not hits:
            return ""
        lines = "\n".join(f"- {h.record.text}" for h in hits)
        return f"Relevant experience from earlier tasks:\n{lines}"

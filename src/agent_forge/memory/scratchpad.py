"""Short-term memory: a per-run scratchpad and a context-window trimmer.

* :class:`Scratchpad` is working memory the agent controls explicitly through two tools
  (``scratchpad_write`` / ``scratchpad_read``), useful for keeping intermediate findings
  without re-deriving them.
* :func:`trim_history` keeps a conversation inside a budget by dropping the oldest
  turns, while never separating a tool call from its result (providers reject orphaned
  tool results).
"""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence

from agent_forge.llm.types import Message
from agent_forge.tools.base import FunctionTool


class Scratchpad:
    """A bounded list of notes. Oldest notes are evicted first."""

    def __init__(self, max_notes: int = 50) -> None:
        self._notes: deque[str] = deque(maxlen=max_notes)

    def write(self, note: str) -> None:
        self._notes.append(note.strip())

    def read(self) -> list[str]:
        return list(self._notes)

    def clear(self) -> None:
        self._notes.clear()

    def render(self) -> str:
        if not self._notes:
            return "(scratchpad is empty)"
        return "\n".join(f"{i}. {note}" for i, note in enumerate(self._notes, 1))

    def as_tools(self) -> list[FunctionTool]:
        def scratchpad_write(note: str) -> str:
            """Save a short note to your scratchpad for later in this task.

            Args:
                note: The fact, intermediate result or reminder to keep.
            """
            self.write(note)
            return f"Saved. Scratchpad has {len(self._notes)} note(s)."

        def scratchpad_read() -> str:
            """Read every note currently on your scratchpad."""
            return self.render()

        return [FunctionTool(scratchpad_write), FunctionTool(scratchpad_read)]


def _size(message: Message) -> int:
    return (
        len(message.content)
        + sum(len(str(c.arguments)) + len(c.name) for c in message.tool_calls)
        + sum(len(r.content) for r in message.tool_results)
    )


def trim_history(messages: Sequence[Message], max_chars: int) -> list[Message]:
    """Drop the oldest turns until the history fits in ``max_chars`` (a cheap proxy
    for tokens).

    The first message (the task) is always kept. The history is only cut right before
    a user or assistant message, never before a tool message, so every tool result stays
    next to the assistant turn that requested it.

    Trimming rewrites history: it invalidates provider prompt caches and any reasoning
    blocks a provider asked to have replayed, so agents only do it when configured to.
    """
    messages = list(messages)
    if sum(_size(m) for m in messages) <= max_chars or len(messages) <= 2:
        return messages
    head, rest = messages[0], messages[1:]
    budget = max_chars - _size(head)
    cut_points = [i for i, m in enumerate(rest) if i > 0 and m.role != "tool"]
    if not cut_points:
        return messages
    # Fall back to the most recent turn even if it alone exceeds the budget.
    cut = next((i for i in cut_points if sum(_size(m) for m in rest[i:]) <= budget), cut_points[-1])
    note = Message.user(f"[{cut} earlier message(s) omitted to save context]")
    return [head, note, *rest[cut:]]

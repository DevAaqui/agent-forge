"""Structured tracing for agent runs.

A :class:`Trace` is a flat list of :class:`Span` records linked by ``parent_id``. Agents
open spans for every step, LLM call, tool call and "thought" (visible reasoning text),
recording inputs, outputs, token usage and latency. The trace serializes to JSON and can
be rendered as a tree in the terminal (see :mod:`agent_forge.tracing.render`).

Nesting is tracked with :mod:`contextvars`, so a worker agent run from inside a tool
call (or on a worker thread, as long as the context is copied) lands under the right
parent automatically.
"""

from __future__ import annotations

import contextvars
import json
import threading
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from agent_forge.llm.types import Usage

SpanKind = Literal["agent", "step", "llm", "tool", "thought", "decision", "memory"]

_current_span: contextvars.ContextVar[Span | None] = contextvars.ContextVar(
    "agent_forge_span", default=None
)
_current_tracer: contextvars.ContextVar[Tracer | None] = contextvars.ContextVar(
    "agent_forge_tracer", default=None
)


def _jsonable(value: Any) -> Any:
    """Best-effort conversion to something JSON-serializable."""
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    try:
        json.dumps(value)
    except TypeError:
        if isinstance(value, dict):
            return {str(k): _jsonable(v) for k, v in value.items()}
        if isinstance(value, list | tuple | set):
            return [_jsonable(v) for v in value]
        return repr(value)
    return value


class Span(BaseModel):
    """One unit of work inside a trace."""

    id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    parent_id: str | None = None
    kind: SpanKind
    name: str
    started_at: float = Field(default_factory=time.time)
    duration_ms: float = 0.0
    input: Any = None
    output: Any = None
    error: str | None = None
    usage: Usage | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    def set_output(self, output: Any) -> None:
        self.output = _jsonable(output)


class Trace(BaseModel):
    """All spans recorded for one top-level run."""

    id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    name: str
    started_at: float = Field(default_factory=time.time)
    spans: list[Span] = Field(default_factory=list)

    def children(self, parent_id: str | None) -> list[Span]:
        return [s for s in self.spans if s.parent_id == parent_id]

    def find(self, kind: SpanKind) -> list[Span]:
        return [s for s in self.spans if s.kind == kind]

    @property
    def usage(self) -> Usage:
        total = Usage()
        for span in self.spans:
            if span.kind == "llm" and span.usage:
                total = total + span.usage
        return total

    @property
    def duration_ms(self) -> float:
        roots = self.children(None)
        return sum(s.duration_ms for s in roots)

    def to_json(self, *, indent: int | None = 2) -> str:
        return self.model_dump_json(indent=indent)

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_json(), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: str | Path) -> Trace:
        return cls.model_validate_json(Path(path).read_text(encoding="utf-8"))


class Tracer:
    """Records spans into a :class:`Trace`. Thread-safe."""

    def __init__(self, name: str = "run") -> None:
        self.trace = Trace(name=name)
        self._lock = threading.Lock()

    @staticmethod
    def current() -> Tracer | None:
        """The tracer of the innermost active span in this context, if any."""
        return _current_tracer.get()

    def _add(self, span: Span) -> Span:
        with self._lock:
            self.trace.spans.append(span)
        return span

    @contextmanager
    def span(
        self, kind: SpanKind, name: str, *, input: Any = None, **metadata: Any
    ) -> Iterator[Span]:
        """Time a block of work and record it as a child of the current span."""
        parent = _current_span.get()
        span = self._add(
            Span(
                kind=kind,
                name=name,
                parent_id=parent.id if parent else None,
                input=_jsonable(input),
                metadata=_jsonable(metadata),
            )
        )
        span_token = _current_span.set(span)
        tracer_token = _current_tracer.set(self)
        start = time.perf_counter()
        try:
            yield span
        except BaseException as exc:
            span.error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            span.duration_ms = round((time.perf_counter() - start) * 1000, 3)
            _current_span.reset(span_token)
            _current_tracer.reset(tracer_token)

    def event(self, kind: SpanKind, name: str, *, output: Any = None, **metadata: Any) -> Span:
        """Record an instantaneous span (e.g. a thought or a routing decision)."""
        parent = _current_span.get()
        return self._add(
            Span(
                kind=kind,
                name=name,
                parent_id=parent.id if parent else None,
                output=_jsonable(output),
                metadata=_jsonable(metadata),
            )
        )

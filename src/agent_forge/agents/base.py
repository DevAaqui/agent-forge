"""Shared agent interface and result type."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from agent_forge.llm.types import Message, Usage
from agent_forge.tracing.tracer import Trace, Tracer

AgentStopReason = Literal[
    "final_answer",  # the model answered without requesting more tools
    "max_steps",  # step budget exhausted
    "stop_condition",  # a caller-supplied stop condition fired
    "refusal",  # the model declined the request
    "max_tokens",  # the model hit its output limit mid-answer
    "approved",  # reflection: the critic accepted the draft
    "max_rounds",  # reflection: revision budget exhausted
]


class AgentResult(BaseModel):
    """What every agent returns."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    output: str
    stop_reason: AgentStopReason
    steps: int = 0
    usage: Usage = Field(default_factory=Usage)
    messages: list[Message] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    trace: Trace | None = None


class Agent(ABC):
    """An agent turns a task into an :class:`AgentResult`.

    ``tracer`` is optional: when omitted the agent joins the tracer of the enclosing
    run (if it is executing inside another agent, e.g. as a supervisor's worker) or
    starts a new trace.
    """

    name: str = "agent"
    description: str = ""

    @abstractmethod
    def run(self, task: str, *, tracer: Tracer | None = None) -> AgentResult: ...

    def _tracer(self, tracer: Tracer | None) -> Tracer:
        return tracer or Tracer.current() or Tracer(self.name)

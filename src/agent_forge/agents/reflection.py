"""Reflection: draft → critique → revise, until the critic is satisfied.

A generator writes a draft. A critic (often the same model with a different prompt, or
a stronger/cheaper one) scores it against the task and gives concrete feedback. The
generator revises using that feedback. The loop stops when the critic approves, the
score reaches ``threshold``, or ``max_rounds`` revisions have been made.

The critic replies in JSON so the loop can make decisions on a score instead of
pattern-matching prose. If the critique cannot be parsed, it is treated as "not
approved" and its raw text is used as feedback.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from agent_forge.agents.base import Agent, AgentResult, AgentStopReason
from agent_forge.llm.base import LLMProvider
from agent_forge.llm.types import LLMResponse, Message, Usage
from agent_forge.structured import parse_json_model
from agent_forge.tracing.tracer import Tracer

GENERATOR_PROMPT = "You are a careful writer. Produce the best possible response to the task."

CRITIC_PROMPT = """You are a demanding reviewer. Evaluate the draft against the task: \
correctness, completeness, clarity, and whether it follows every instruction. Be specific.

Reply with JSON only:
{"score": <integer 1-10>, "approved": <true|false>, "feedback": "<what to fix, concretely>"}"""


class Critique(BaseModel):
    score: int = Field(ge=1, le=10)
    approved: bool
    feedback: str = ""


class ReflectionAgent(Agent):
    def __init__(
        self,
        generator: LLMProvider,
        critic: LLMProvider | None = None,
        *,
        name: str = "reflection",
        description: str = "Drafts, self-critiques and revises written answers.",
        generator_prompt: str = GENERATOR_PROMPT,
        critic_prompt: str = CRITIC_PROMPT,
        max_rounds: int = 3,
        threshold: int = 8,
    ) -> None:
        self.generator = generator
        self.critic = critic or generator
        self.name = name
        self.description = description
        self.generator_prompt = generator_prompt
        self.critic_prompt = critic_prompt
        self.max_rounds = max_rounds
        self.threshold = threshold

    def _call(
        self, tracer: Tracer, label: str, provider: LLMProvider, prompt: str, system: str
    ) -> LLMResponse:
        with tracer.span("llm", f"{label}:{provider.model}") as span:
            response = provider.complete([Message.user(prompt)], system=system)
            span.usage = response.usage
            span.set_output(response.text)
        return response

    def critique(self, task: str, draft: str, tracer: Tracer) -> tuple[Critique, Usage]:
        response = self._call(
            tracer,
            "critic",
            self.critic,
            f"TASK:\n{task}\n\nDRAFT:\n{draft}",
            self.critic_prompt,
        )
        critique = parse_json_model(response.text, Critique) or Critique(
            score=1, approved=False, feedback=response.text.strip() or "Critique was unparseable."
        )
        return critique, response.usage

    def run(self, task: str, *, tracer: Tracer | None = None) -> AgentResult:
        tracer = self._tracer(tracer)
        history: list[dict[str, object]] = []
        with tracer.span("agent", self.name, input=task) as agent_span:
            draft_response = self._call(
                tracer, "draft", self.generator, task, self.generator_prompt
            )
            draft, usage = draft_response.text, draft_response.usage
            reason: AgentStopReason = "max_rounds"
            rounds = 0
            for rounds in range(1, self.max_rounds + 1):
                with tracer.span("step", f"reflection round {rounds}"):
                    critique, critique_usage = self.critique(task, draft, tracer)
                    usage = usage + critique_usage
                    tracer.event("decision", "critique", output=critique.model_dump())
                    history.append({"draft": draft, **critique.model_dump()})
                    if critique.approved or critique.score >= self.threshold:
                        reason = "approved"
                        break
                    revision = self._call(
                        tracer,
                        "revise",
                        self.generator,
                        f"TASK:\n{task}\n\nYOUR PREVIOUS DRAFT:\n{draft}\n\n"
                        f"REVIEWER FEEDBACK:\n{critique.feedback}\n\n"
                        "Write an improved version that addresses every point. "
                        "Reply with the revised response only.",
                        self.generator_prompt,
                    )
                    draft, usage = revision.text, usage + revision.usage
            agent_span.set_output(draft)
            agent_span.metadata["stop_reason"] = reason

        return AgentResult(
            output=draft,
            stop_reason=reason,
            steps=rounds,
            usage=usage,
            metadata={"rounds": history},
            trace=tracer.trace,
        )

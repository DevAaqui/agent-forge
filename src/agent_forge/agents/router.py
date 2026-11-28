"""Router: classify the request, then delegate to the specialist that handles it.

Routing keeps each specialist small (focused prompt, only the tools it needs), which
tends to beat one giant agent on both quality and cost. The classifier makes a single
cheap LLM call that returns a route name as JSON; an unknown or unparseable answer goes
to the ``fallback`` route instead of failing.
"""

from __future__ import annotations

from dataclasses import dataclass

from pydantic import BaseModel

from agent_forge.agents.base import Agent, AgentResult
from agent_forge.llm.base import LLMProvider
from agent_forge.llm.types import Message
from agent_forge.structured import parse_json_model
from agent_forge.tracing.tracer import Tracer

CLASSIFIER_PROMPT = """You route requests to the right specialist. Available routes:

{routes}

Pick exactly one route for the user's request. Reply with JSON only:
{{"route": "<route name>", "reason": "<one short sentence>"}}"""


@dataclass
class Route:
    name: str
    description: str
    agent: Agent


class RouteDecision(BaseModel):
    route: str
    reason: str = ""


class RouterAgent(Agent):
    def __init__(
        self,
        classifier: LLMProvider,
        routes: list[Route],
        *,
        fallback: str | None = None,
        name: str = "router",
        description: str = "Classifies requests and hands them to a specialist.",
    ) -> None:
        if not routes:
            raise ValueError("at least one route is required")
        self.classifier = classifier
        self.routes = {r.name: r for r in routes}
        self.fallback = fallback or routes[0].name
        if self.fallback not in self.routes:
            raise ValueError(f"fallback route {self.fallback!r} is not defined")
        self.name = name
        self.description = description

    def classify(self, task: str, tracer: Tracer) -> tuple[RouteDecision, bool]:
        """Return the decision and whether the classifier's answer was usable."""
        listing = "\n".join(f"- {r.name}: {r.description}" for r in self.routes.values())
        with tracer.span("llm", f"classifier:{self.classifier.model}", input=task) as span:
            response = self.classifier.complete(
                [Message.user(task)],
                system=CLASSIFIER_PROMPT.format(routes=listing),
                max_tokens=1024,
            )
            span.usage = response.usage
            span.set_output(response.text)
        decision = parse_json_model(response.text, RouteDecision)
        if decision is None or decision.route not in self.routes:
            fallback = RouteDecision(route=self.fallback, reason="unusable classifier output")
            return fallback, False
        return decision, True

    def run(self, task: str, *, tracer: Tracer | None = None) -> AgentResult:
        tracer = self._tracer(tracer)
        with tracer.span("agent", self.name, input=task) as agent_span:
            decision, valid = self.classify(task, tracer)
            tracer.event("decision", f"route → {decision.route}", output=decision.model_dump())
            result = self.routes[decision.route].agent.run(task, tracer=tracer)
            agent_span.set_output(result.output)

        return result.model_copy(
            update={
                "metadata": {
                    **result.metadata,
                    "route": decision.route,
                    "route_reason": decision.reason,
                    "route_fallback": not valid,
                },
                "trace": tracer.trace,
            }
        )

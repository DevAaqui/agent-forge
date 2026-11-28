from __future__ import annotations

from agent_forge.agents import (
    PlanAndExecuteAgent,
    ReActAgent,
    ReflectionAgent,
    Route,
    RouterAgent,
    SupervisorAgent,
    Worker,
)
from agent_forge.llm import FakeProvider, reply, tool_call, tool_calls
from agent_forge.llm.fake import last_tool_results
from agent_forge.tools import calculator
from agent_forge.tracing import Tracer

# -- plan and execute ------------------------------------------------------------------


def test_plan_and_execute_runs_each_step_with_context() -> None:
    planner = FakeProvider(
        ['```json\n{"steps": ["compute 6*7", "double it"]}\n```', reply("Final: 84")]
    )
    executor_llm = FakeProvider(
        [
            tool_call("calculator", {"expression": "6*7"}),
            lambda m, t: f"step result {last_tool_results(m)[0]}",
            reply("84"),
        ]
    )
    agent = PlanAndExecuteAgent(planner, ReActAgent(executor_llm, [calculator], name="executor"))
    result = agent.run("Compute 6*7 and double it")

    assert result.output == "Final: 84"
    assert result.metadata["plan"] == ["compute 6*7", "double it"]
    assert [r["output"] for r in result.metadata["step_results"]] == ["step result 42", "84"]
    second_step_prompt = executor_llm.calls[2].messages[0].content
    assert "Completed steps:\n1. compute 6*7\n   Result: step result 42" in second_step_prompt
    assert "current step (2/2): double it" in second_step_prompt
    assert "Result: 84" in planner.calls[1].messages[0].content


def test_plan_falls_back_to_numbered_list_then_single_step() -> None:
    planner = FakeProvider(["1. first\n2. second", reply("done")])
    executor = ReActAgent(FakeProvider([reply("a"), reply("b")]))
    assert PlanAndExecuteAgent(planner, executor).run("x").metadata["plan"] == ["first", "second"]

    planner = FakeProvider(["I would just do it.", reply("done")])
    executor = ReActAgent(FakeProvider([reply("a")]))
    assert PlanAndExecuteAgent(planner, executor).run("the task").metadata["plan"] == ["the task"]


# -- reflection ------------------------------------------------------------------------


def test_reflection_revises_until_approved() -> None:
    generator = FakeProvider([reply("draft 1"), reply("draft 2")])
    critic = FakeProvider(
        [
            reply('{"score": 4, "approved": false, "feedback": "add an example"}'),
            reply('Sure! {"score": 9, "approved": true, "feedback": "good"}'),
        ]
    )
    result = ReflectionAgent(generator, critic).run("Explain recursion")
    assert result.output == "draft 2"
    assert result.stop_reason == "approved"
    assert result.steps == 2
    assert "add an example" in generator.calls[1].messages[0].content
    assert [r["score"] for r in result.metadata["rounds"]] == [4, 9]


def test_reflection_stops_at_max_rounds_and_tolerates_bad_json() -> None:
    generator = FakeProvider([reply("v1"), reply("v2"), reply("v3")])
    critic = FakeProvider([reply("needs work"), reply("still needs work")])
    result = ReflectionAgent(generator, critic, max_rounds=2).run("task")
    assert result.stop_reason == "max_rounds"
    assert result.output == "v3"
    assert "still needs work" in generator.calls[2].messages[0].content


# -- router ----------------------------------------------------------------------------


def _router(classifier_output: str) -> tuple[RouterAgent, FakeProvider, FakeProvider]:
    billing = FakeProvider([reply("billing answer")])
    tech = FakeProvider([reply("tech answer")])
    router = RouterAgent(
        FakeProvider([classifier_output]),
        [
            Route("billing", "Invoices and refunds", ReActAgent(billing, name="billing")),
            Route("tech", "Bugs and outages", ReActAgent(tech, name="tech")),
        ],
        fallback="tech",
    )
    return router, billing, tech


def test_router_delegates_to_the_chosen_route() -> None:
    router, _billing, tech = _router('{"route": "billing", "reason": "refund request"}')
    result = router.run("I want a refund")
    assert result.output == "billing answer"
    assert result.metadata["route"] == "billing"
    assert result.metadata["route_fallback"] is False
    assert len(tech.calls) == 0
    assert "- billing: Invoices and refunds" in (router.classifier.calls[0].system or "")  # type: ignore[attr-defined]


def test_router_uses_fallback_for_unknown_route() -> None:
    router, _, _ = _router('{"route": "sales"}')
    result = router.run("hello")
    assert result.output == "tech answer"
    assert result.metadata["route_fallback"] is True


# -- supervisor ------------------------------------------------------------------------


def test_supervisor_delegates_in_parallel_and_nests_worker_traces() -> None:
    supervisor_llm = FakeProvider(
        [
            tool_calls(
                ("delegate_to_math", {"task": "compute 12*12"}),
                ("delegate_to_writer", {"task": "write a haiku"}),
            ),
            lambda m, t: "Combined: " + " | ".join(last_tool_results(m)),
        ]
    )
    math_worker = ReActAgent(
        FakeProvider(
            [
                tool_call("calculator", {"expression": "12*12"}),
                lambda m, t: last_tool_results(m)[0],
            ]
        ),
        [calculator],
        name="math",
    )
    writer = ReActAgent(FakeProvider([reply("five seven five")]), name="writer")
    supervisor = SupervisorAgent(
        supervisor_llm,
        [Worker("math", "Exact arithmetic", math_worker), Worker("writer", "Prose", writer)],
    )
    tracer = Tracer()
    result = supervisor.run("Square 12 and write a haiku", tracer=tracer)

    assert result.output == "Combined: 144 | five seven five"
    assert result.metadata["delegations"] == [
        {"worker": "math", "task": "compute 12*12"},
        {"worker": "writer", "task": "write a haiku"},
    ]
    specs = {s.name for s in supervisor_llm.calls[0].tools}
    assert specs == {"delegate_to_math", "delegate_to_writer"}

    spans = {s.id: s for s in tracer.trace.spans}
    worker_agents = [s for s in tracer.trace.find("agent") if s.name in ("math", "writer")]
    assert len(worker_agents) == 2
    for span in worker_agents:
        parent = spans[span.parent_id]  # type: ignore[index]
        assert parent.kind == "tool"
        assert parent.name.startswith("delegate_to_")

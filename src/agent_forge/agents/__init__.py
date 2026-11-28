"""Agent patterns, each in its own small module."""

from agent_forge.agents.base import Agent, AgentResult
from agent_forge.agents.plan_execute import PlanAndExecuteAgent
from agent_forge.agents.react import ReActAgent, stop_on_tool
from agent_forge.agents.reflection import ReflectionAgent
from agent_forge.agents.router import Route, RouterAgent
from agent_forge.agents.supervisor import SupervisorAgent, Worker

__all__ = [
    "Agent",
    "AgentResult",
    "PlanAndExecuteAgent",
    "ReActAgent",
    "ReflectionAgent",
    "Route",
    "RouterAgent",
    "SupervisorAgent",
    "Worker",
    "stop_on_tool",
]

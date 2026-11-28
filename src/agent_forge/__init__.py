"""agent-forge: LLM agents from scratch.

The most common entry points are re-exported here::

    from agent_forge import ReActAgent, tool, get_provider
"""

from agent_forge.agents import (
    Agent,
    AgentResult,
    PlanAndExecuteAgent,
    ReActAgent,
    ReflectionAgent,
    Route,
    RouterAgent,
    SupervisorAgent,
    Worker,
    stop_on_tool,
)
from agent_forge.llm import FakeProvider, LLMProvider, Message, get_provider
from agent_forge.tools import Tool, ToolExecutor, tool
from agent_forge.tracing import Trace, Tracer, render_trace

__version__ = "0.1.0"

__all__ = [
    "Agent",
    "AgentResult",
    "FakeProvider",
    "LLMProvider",
    "Message",
    "PlanAndExecuteAgent",
    "ReActAgent",
    "ReflectionAgent",
    "Route",
    "RouterAgent",
    "SupervisorAgent",
    "Tool",
    "ToolExecutor",
    "Trace",
    "Tracer",
    "Worker",
    "__version__",
    "get_provider",
    "render_trace",
    "stop_on_tool",
    "tool",
]

"""Consume MCP tools: launch the agent-forge MCP server over stdio and hand its tools
to a ReAct agent, exactly like local tools.

    uv run python examples/patterns/mcp_tools.py [anthropic|openai|ollama]

Any MCP server works the same way, e.g.
``MCPToolset.stdio("npx", ["-y", "@modelcontextprotocol/server-filesystem", "/some/dir"])``.
"""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path

from agent_forge import ReActAgent, get_provider, render_trace
from agent_forge.agents import AgentResult
from agent_forge.llm import tool_call
from agent_forge.llm.fake import last_tool_results
from agent_forge.mcp.client import MCPToolset
from agent_forge.tools import auto_approve

CORPUS = Path(__file__).resolve().parents[1] / "data" / "corpus"
TASK = "Find which document in the workspace discusses step budgets, and save a note about it."

SCRIPT = [
    tool_call("search_files", {"pattern": "*.md", "contains": "step budget"}),
    tool_call(
        "add_note",
        {
            "title": "Where step budgets are discussed",
            "body": "react.md explains why a step budget is needed to stop runaway loops.",
            "tags": ["agents"],
        },
    ),
    lambda m, t: f"Saved note {json.loads(last_tool_results(m)[0])['id']} about react.md.",
]


def main(provider_name: str = "fake") -> AgentResult:
    with tempfile.TemporaryDirectory() as tmp:
        shutil.copytree(CORPUS, Path(tmp) / "corpus")
        server = ["-m", "agent_forge.mcp.server", "--root", tmp]
        # delete_note is destructive, so route it through the approval gate.
        with MCPToolset.stdio(sys.executable, server, approval_required={"delete_note"}) as mcp:
            print("MCP tools:", ", ".join(t.name for t in mcp.tools))
            agent = ReActAgent(
                get_provider(provider_name, fake_script=SCRIPT), mcp.tools, approver=auto_approve
            )
            result = agent.run(TASK)
    assert result.trace is not None
    render_trace(result.trace)
    print("\n" + result.output)
    return result


if __name__ == "__main__":
    main(*sys.argv[1:2])

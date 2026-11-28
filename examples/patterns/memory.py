"""Memory: long-term vector memory across runs, plus episodic summaries.

Run 1: the user states a preference; the agent stores it with the ``remember`` tool.
Run 2: a fresh agent (empty conversation) recalls it with ``recall``, and also gets an
episodic summary of run 1 injected into its system prompt.

    uv run python examples/patterns/memory.py [anthropic|openai|ollama]
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

from agent_forge import ReActAgent, get_provider
from agent_forge.agents import AgentResult
from agent_forge.llm import tool_call
from agent_forge.llm.fake import last_tool_results
from agent_forge.memory import EpisodicMemory, VectorMemory

RUN_1 = "Please remember: I prefer metric units and short answers."
RUN_2 = "How far is a 10k run? Answer in the units I prefer."

SCRIPT_1 = [
    tool_call("remember", {"text": "The user prefers metric units and short answers."}),
    "Noted: metric units, short answers.",
]
SCRIPT_2 = [
    tool_call("recall", {"query": "user preferred units"}),
    lambda m, t: f"10 kilometres. (Recalled: {last_tool_results(m)[0].lstrip('- ')})",
]


def main(provider_name: str = "fake") -> AgentResult:
    with tempfile.TemporaryDirectory() as tmp:
        facts = VectorMemory(path=Path(tmp) / "facts.json")  # persisted between runs
        episodes = EpisodicMemory()  # pass summarizer=<provider> for LLM-written summaries

        first = ReActAgent(
            get_provider(provider_name, fake_script=SCRIPT_1), facts.as_tools(), memory=episodes
        )
        print("run 1:", first.run(RUN_1).output)

        reloaded = VectorMemory(path=Path(tmp) / "facts.json")
        second = ReActAgent(
            get_provider(provider_name, fake_script=SCRIPT_2), reloaded.as_tools(), memory=episodes
        )
        result = second.run(RUN_2)
        print("run 2:", result.output)
        print("episodes:", [h.record.text for h in episodes.recall(RUN_2, k=5)])
        return result


if __name__ == "__main__":
    main(*sys.argv[1:2])

"""Research assistant: a supervisor coordinating a researcher and a writer.

* The **researcher** is a ReAct agent that searches a local document corpus
  (``examples/data/corpus``) through a vector index, and keeps notes on a scratchpad.
* The **writer** is a reflection agent that drafts and self-critiques the final answer.
* The **supervisor** delegates to both (as tools) and assembles the result.

    uv run python examples/research_assistant.py                  # offline, scripted
    uv run python examples/research_assistant.py anthropic "your question"
"""

from __future__ import annotations

import sys
from pathlib import Path

from agent_forge import (
    ReActAgent,
    ReflectionAgent,
    SupervisorAgent,
    Worker,
    get_provider,
    render_trace,
    tool,
)
from agent_forge.agents import AgentResult
from agent_forge.llm import tool_call, tool_calls
from agent_forge.llm.fake import last_tool_results
from agent_forge.memory import Scratchpad, VectorMemory
from agent_forge.tools import FunctionTool

CORPUS = Path(__file__).parent / "data" / "corpus"
DEFAULT_QUESTION = "What are the trade-offs between ReAct and plan-and-execute agents?"


def build_corpus_tools(corpus_dir: Path = CORPUS) -> list[FunctionTool]:
    """Index each paragraph of each Markdown file, and expose search + read tools."""
    index = VectorMemory()
    for path in sorted(corpus_dir.glob("*.md")):
        for paragraph in path.read_text(encoding="utf-8").split("\n\n"):
            if paragraph.strip() and not paragraph.startswith("#"):
                index.add(paragraph.strip(), source=path.name)

    @tool
    def search_corpus(query: str, k: int = 3) -> str:
        """Search the research corpus and return the most relevant passages with sources.

        Args:
            query: What to look for. Use specific keywords.
            k: Number of passages to return.
        """
        hits = index.search(query, k=k)
        if not hits:
            return "No matching passages."
        return "\n\n".join(f"[{h.record.metadata['source']}] {h.record.text}" for h in hits)

    @tool
    def read_document(name: str) -> str:
        """Read a whole document from the corpus by file name (e.g. "react.md")."""
        path = (corpus_dir / name).resolve()
        if path.parent != corpus_dir.resolve() or not path.is_file():
            available = ", ".join(p.name for p in sorted(corpus_dir.glob("*.md")))
            raise FileNotFoundError(f"no document {name!r}; available: {available}")
        return path.read_text(encoding="utf-8")

    return [search_corpus, read_document]


# -- offline scripts --------------------------------------------------------------------

SUPERVISOR_SCRIPT = [
    tool_call(
        "delegate_to_researcher",
        {"task": "Collect the strengths and weaknesses of ReAct and of plan-and-execute agents."},
        thought="First gather evidence from the corpus.",
    ),
    lambda m, t: tool_call(
        "delegate_to_writer",
        {
            "task": "Using these research notes, compare the two approaches:\n"
            + last_tool_results(m)[0]
        },
    ),
    lambda m, t: last_tool_results(m)[0],
]
RESEARCHER_SCRIPT = [
    tool_calls(
        ("search_corpus", {"query": "ReAct strengths weaknesses step budget"}),
        ("search_corpus", {"query": "plan-and-execute plan steps re-planning"}),
        thought="Search for both approaches in parallel.",
    ),
    lambda m, t: "Research notes (from the corpus):\n\n" + "\n\n".join(last_tool_results(m)),
]
WRITER_SCRIPT = [
    "ReAct adapts after every tool result, which makes it robust to surprises, but it can drift "
    "on long tasks and its cost grows with each step.",
    "**ReAct** re-decides after every observation: robust to surprises and simple to build, but "
    "it can lose the thread on long tasks, and every step is another call over a growing "
    "context, so it needs a step budget.\n\n**Plan-and-execute** commits to an explicit plan: "
    "easier to track and test, steps can use a cheaper model or run in parallel, but a wrong "
    "plan is followed blindly unless you add re-planning, and planning costs an extra call.\n\n"
    "Sources: react.md, plan_and_execute.md.",
]
CRITIC_SCRIPT = [
    '{"score": 5, "approved": false, "feedback": "Only covers ReAct. Compare both approaches '
    'side by side and cite the sources."}',
    '{"score": 9, "approved": true, "feedback": "Balanced and sourced."}',
]


def build_assistant(provider_name: str) -> SupervisorAgent:
    scratchpad = Scratchpad()
    researcher = ReActAgent(
        get_provider(provider_name, fake_script=RESEARCHER_SCRIPT),
        [*build_corpus_tools(), *scratchpad.as_tools()],
        name="researcher",
        system_prompt=(
            "You research questions using only the provided corpus tools. Search with several "
            "specific queries, read documents when a passage looks relevant, and return concise "
            "notes that cite the source file for every claim."
        ),
        max_steps=8,
    )
    writer = ReflectionAgent(
        get_provider(provider_name, fake_script=WRITER_SCRIPT),
        get_provider(provider_name, fake_script=CRITIC_SCRIPT),
        name="writer",
        max_rounds=2,
    )
    return SupervisorAgent(
        get_provider(provider_name, fake_script=SUPERVISOR_SCRIPT),
        [
            Worker("researcher", "Finds and cites evidence in the document corpus.", researcher),
            Worker("writer", "Turns research notes into a clear, sourced answer.", writer),
        ],
    )


def main(provider_name: str = "fake", question: str = DEFAULT_QUESTION) -> AgentResult:
    result = build_assistant(provider_name).run(question)
    assert result.trace is not None
    render_trace(result.trace, preview_chars=90)
    print("\n" + result.output)
    return result


if __name__ == "__main__":
    main(*sys.argv[1:3])

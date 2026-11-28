# agent-forge

**LLM agents from scratch: the loops, tools, memory and orchestration patterns behind agent frameworks, written as small readable Python modules, plus an MCP server.**

[![CI](https://github.com/DevAaqui/agent-forge/actions/workflows/ci.yml/badge.svg)](https://github.com/DevAaqui/agent-forge/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/)

Agent frameworks hide the interesting parts. This repo writes them out: a provider-agnostic
LLM layer with native tool calling, a typed tool decorator, six agent patterns, three kinds
of memory, human approval for dangerous tools, a subprocess code sandbox, structured
tracing, and an MCP server and client. The only dependencies are vendor SDKs, Pydantic,
NumPy, rich and Typer.

Every pattern runs **offline**. A scripted `FakeProvider` replays tool-call sequences, so
the whole test suite and every example run without API keys.

---

## Concepts demonstrated

| Concept | Where |
|---|---|
| Provider-neutral messages, tool calls and responses | [`llm/types.py`](src/agent_forge/llm/types.py), [`llm/base.py`](src/agent_forge/llm/base.py) |
| Anthropic adapter: native tool use, thinking-block replay, refusal fallback | [`llm/anthropic_provider.py`](src/agent_forge/llm/anthropic_provider.py) |
| OpenAI adapter (Chat Completions function calling) | [`llm/openai_provider.py`](src/agent_forge/llm/openai_provider.py) |
| Ollama adapter (raw REST over `httpx`, no SDK) | [`llm/ollama_provider.py`](src/agent_forge/llm/ollama_provider.py) |
| Scripted `FakeProvider` for deterministic tests | [`llm/fake.py`](src/agent_forge/llm/fake.py) |
| `@tool` decorator: typed function to JSON schema (Pydantic), with validation | [`tools/base.py`](src/agent_forge/tools/base.py) |
| Errors returned to the model (bad args, unknown tool, exceptions) | [`tools/executor.py`](src/agent_forge/tools/executor.py) |
| **Parallel tool execution** (thread pool, ordered results, context-aware tracing) | [`tools/executor.py`](src/agent_forge/tools/executor.py) `execute_many` |
| Human-in-the-loop approval (fail-closed, policy + console approvers) | [`tools/approval.py`](src/agent_forge/tools/approval.py) |
| Sandboxed code execution (subprocess, timeout, rlimits; *not* a security boundary) | [`tools/sandbox.py`](src/agent_forge/tools/sandbox.py) |
| Safe calculator (AST walker, no `eval`) | [`tools/builtins.py`](src/agent_forge/tools/builtins.py) |
| **ReAct** loop with max steps and stop conditions | [`agents/react.py`](src/agent_forge/agents/react.py) |
| **Plan-and-Execute** | [`agents/plan_execute.py`](src/agent_forge/agents/plan_execute.py) |
| **Reflection** / self-critique loop | [`agents/reflection.py`](src/agent_forge/agents/reflection.py) |
| **Router** (classify, then delegate) | [`agents/router.py`](src/agent_forge/agents/router.py) |
| **Supervisor / worker** multi-agent orchestration | [`agents/supervisor.py`](src/agent_forge/agents/supervisor.py) |
| Robust JSON extraction from model text | [`structured.py`](src/agent_forge/structured.py) |
| Short-term memory: scratchpad tools, history trimming that keeps tool pairs intact | [`memory/scratchpad.py`](src/agent_forge/memory/scratchpad.py) |
| Long-term vector memory with a local hashing embedder | [`memory/embeddings.py`](src/agent_forge/memory/embeddings.py), [`memory/vector.py`](src/agent_forge/memory/vector.py) |
| Episodic memory (run summaries recalled into later prompts) | [`memory/episodic.py`](src/agent_forge/memory/episodic.py) |
| Tracing: spans for steps, thoughts, LLM and tool calls, tokens, latency; JSON export | [`tracing/tracer.py`](src/agent_forge/tracing/tracer.py) |
| Pretty terminal trace renderer (rich) | [`tracing/render.py`](src/agent_forge/tracing/render.py) |
| MCP server (official `mcp` SDK): notes, calculator, sandboxed file search | [`mcp/server.py`](src/agent_forge/mcp/server.py) |
| MCP client adapter: any MCP server's tools as agent tools | [`mcp/client.py`](src/agent_forge/mcp/client.py) |
| Typer CLI | [`cli.py`](src/agent_forge/cli.py), [`demo.py`](src/agent_forge/demo.py) |

---

## How it works

> For the full component breakdown, sequence diagrams for each runtime flow, core data
> types, extension points, design decisions (ADR-style) and a path to production, see
> **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)**.

### The agent loop (ReAct with native tool calling)

```mermaid
flowchart TD
    A([Task]) --> B[Append user message]
    B --> C["LLM call<br/>(messages + tool schemas)"]
    C --> D{Stop reason?}
    D -- refusal / max_tokens --> Z([Stop])
    D -- no tool calls --> F([Final answer])
    D -- tool calls --> G{Tool flagged<br/>dangerous?}
    G -- yes --> H{Approver}
    H -- denied --> I[Error result:<br/>'user denied ...']
    H -- approved --> J
    G -- no --> J["Validate args (Pydantic)<br/>and run tools in parallel"]
    J -- invalid args / exception --> K[Error result<br/>the model can read]
    J -- ok --> L[Tool results]
    I --> M[Append all results<br/>as one tool message]
    K --> M
    L --> M
    M --> N{"Stop condition fired,<br/>or step == max_steps?"}
    N -- yes --> Z
    N -- no --> C
```

Every box above emits a trace span (`agent` → `step` → `llm` / `thought` / `tool` / `decision`).

### Supervisor / workers

Workers are exposed to the supervisor **as tools** (`delegate_to_<name>`), so delegation
reuses the same loop, validation, parallelism and tracing as any other tool call.

```mermaid
sequenceDiagram
    participant U as User
    participant S as Supervisor (ReAct loop)
    participant R as Worker: researcher (ReAct + search tools)
    participant W as Worker: writer (Reflection)
    U->>S: task
    S->>S: LLM decides which workers to call
    par independent sub-tasks run in parallel threads
        S->>R: delegate_to_researcher(task)
        R->>R: own tool loop (search_corpus, ...)
        R-->>S: research notes (tool result)
    and
        S->>W: delegate_to_writer(task)
        W->>W: draft → critique → revise
        W-->>S: approved draft (tool result)
    end
    S->>S: LLM reviews results, may delegate follow-ups
    S-->>U: final answer
```

Worker spans nest under the supervisor's tool-call span in the trace, including across
threads, because the executor copies `contextvars` into each worker thread.

---

## Quickstart

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12.

```bash
git clone https://github.com/DevAaqui/agent-forge.git
cd agent-forge
uv sync                      # creates .venv with all dev extras
uv run pytest                # fully offline
```

Try every pattern offline with the scripted model:

```bash
uv run agent-forge run react      "What is 12 * (7 + 5)?" -p fake
uv run agent-forge run plan       "What is 12 * (7 + 5)?" -p fake
uv run agent-forge run reflect    "Explain recursion"     -p fake
uv run agent-forge run router     "What is 2^10?"         -p fake
uv run agent-forge run supervisor "What is 12 * (7 + 5)?" -p fake --trace-out traces/sup.json
uv run agent-forge trace show traces/sup.json
```

This is the actual terminal output of the first command. The model is scripted, and its
token counts are rough character-based estimates:

```text
trace react: What is 12 * (7 + 5)?  1 ms · 2 LLM calls · 1 tool calls · 239 in / 27 out tokens
└── agent react  1 ms
    → (scripted demo) The calculator returned 144.
    ├── step step 1  1 ms
    │   ├── llm fake:scripted-react  1 ms  112 in / 16 out tok
    │   │   → ["calculator({'expression': '12 * (7 + 5)'})"]
    │   ├── thought reasoning
    │   │   → I'll compute this exactly.
    │   └── tool calculator  0 ms
    │       args: {"expression": "12 * (7 + 5)"}
    │       → 144
    └── step step 2  0 ms
        └── llm fake:scripted-react  0 ms  127 in / 11 out tok
            → (scripted demo) The calculator returned 144.
```

With a real model:

```bash
cp .env.example .env          # add ANTHROPIC_API_KEY (or OPENAI_API_KEY)
uv run agent-forge run react "How many seconds are in 3.5 days?"            # Claude (default)
uv run agent-forge run supervisor "..." -p openai -m gpt-4.1-mini
uv run agent-forge run react "..." -p ollama -m llama3.1                     # local
uv run agent-forge providers                                                 # defaults
```

Tools flagged as dangerous (such as `run_python`) prompt for approval in the terminal.
`--approve auto` or `--approve deny` change that.

### As a library

```python
from typing import Literal

from agent_forge import ReActAgent, get_provider, render_trace, tool
from agent_forge.tools import ConsoleApprover, calculator


@tool
def convert(value: float, unit: Literal["km_to_mi", "mi_to_km"]) -> float:
    """Convert a distance between kilometres and miles.

    Args:
        value: The distance to convert.
        unit: Conversion direction.
    """
    return value * 0.621371 if unit == "km_to_mi" else value / 0.621371


@tool(requires_approval=True)
def send_email(to: str, body: str) -> str:
    """Send an email (flagged: needs human approval)."""
    ...


agent = ReActAgent(
    get_provider("anthropic"),  # or "openai", "ollama"
    [convert, calculator, send_email],
    approver=ConsoleApprover(),
    max_steps=8,
)
result = agent.run("How many miles is a marathon (42.195 km)?")
print(result.output, result.stop_reason, result.usage)
render_trace(result.trace)
result.trace.save("traces/marathon.json")
```

The `@tool` decorator produces this schema from the signature and docstring. Arguments
are validated against it, and a bad call (wrong type, missing field, unknown field) comes
back to the model as an error tool result it can correct, not as an exception:

```json
{
  "name": "convert",
  "description": "Convert a distance between kilometres and miles.",
  "input_schema": {
    "type": "object",
    "additionalProperties": false,
    "properties": {
      "value": {"type": "number", "description": "The distance to convert."},
      "unit": {"type": "string", "enum": ["km_to_mi", "mi_to_km"], "description": "Conversion direction."}
    },
    "required": ["value", "unit"]
  }
}
```

---

## Examples

All examples run offline by default (`fake`) and accept a provider name to run against a
real model.

| Example | Patterns and features | Run |
|---|---|---|
| [`research_assistant.py`](examples/research_assistant.py) | Supervisor → researcher (ReAct + vector search over a [corpus](examples/data/corpus), scratchpad, parallel searches) and writer (reflection) | `uv run python examples/research_assistant.py [anthropic]` |
| [`data_analyst.py`](examples/data_analyst.py) | ReAct with pandas tools over a [synthetic sales CSV](examples/data/sales.csv); parallel calls; recovers from a bad column name via error feedback | `uv run python examples/data_analyst.py [anthropic]` |
| [`customer_support.py`](examples/customer_support.py) | Router → billing / technical / general specialists; refunds need approval (auto under $50 by policy, otherwise a human) | `uv run python examples/customer_support.py [anthropic]` |
| [`patterns/react_loop.py`](examples/patterns/react_loop.py) | Minimal ReAct loop | `uv run python examples/patterns/react_loop.py` |
| [`patterns/plan_and_execute.py`](examples/patterns/plan_and_execute.py) | Planner + executor + synthesizer | `uv run python examples/patterns/plan_and_execute.py` |
| [`patterns/reflection.py`](examples/patterns/reflection.py) | Draft → JSON critique → revise | `uv run python examples/patterns/reflection.py` |
| [`patterns/router.py`](examples/patterns/router.py) | Classifier + specialists + fallback | `uv run python examples/patterns/router.py` |
| [`patterns/supervisor.py`](examples/patterns/supervisor.py) | Parallel delegation to two workers | `uv run python examples/patterns/supervisor.py` |
| [`patterns/parallel_tools.py`](examples/patterns/parallel_tools.py) | Same run with `parallel_tool_calls` off and on (simulated 0.5 s latency per call) | `uv run python examples/patterns/parallel_tools.py` |
| [`patterns/memory.py`](examples/patterns/memory.py) | Persisted vector memory across runs + episodic summaries | `uv run python examples/patterns/memory.py` |
| [`patterns/mcp_tools.py`](examples/patterns/mcp_tools.py) | Launch the MCP server over stdio and use its tools in an agent | `uv run python examples/patterns/mcp_tools.py` |

---

## MCP

### The server

`agent-forge mcp serve` runs an MCP server over stdio, built on the official
[`mcp` Python SDK](https://github.com/modelcontextprotocol/python-sdk) (`MCPServer`). All file
access is confined to one sandbox directory (`--root`, default `~/.agent-forge/sandbox`),
with path-traversal and symlink-escape checks.

| Tool | What it does |
|---|---|
| `add_note`, `list_notes`, `delete_note` | Persistent notes (JSON file in the sandbox), with tags |
| `search_notes` | Similarity search over notes using the local hashing embedder |
| `calculate` | Exact arithmetic via the AST-based safe evaluator |
| `search_files` | Glob + optional text search over files in the sandbox |
| `read_file` | Read a UTF-8 file from the sandbox (size-capped) |

List the tools by starting the server and connecting to it as a client:

```bash
uv run agent-forge mcp tools --root ~/agent-forge-sandbox
```

**Claude Code:**

```bash
claude mcp add agent-forge -- \
  uv --directory /absolute/path/to/agent-forge run agent-forge mcp serve --root ~/agent-forge-sandbox
```

**Claude Desktop** (`claude_desktop_config.json`; use absolute paths):

```json
{
  "mcpServers": {
    "agent-forge": {
      "command": "uv",
      "args": [
        "--directory", "/absolute/path/to/agent-forge",
        "run", "agent-forge", "mcp", "serve",
        "--root", "/absolute/path/to/agent-forge-sandbox"
      ]
    }
  }
}
```

### The client adapter

`MCPToolset` turns any MCP server's tools into ordinary agent-forge tools. The MCP SDK is
async and the agent loops are sync, so the toolset runs the client on a private event loop
in a background thread. The connection is opened and closed inside one long-lived task,
because the SDK's transports use anyio task groups.

```python
import sys

from agent_forge import ReActAgent, get_provider
from agent_forge.mcp.client import MCPToolset

server = ["-m", "agent_forge.mcp.server", "--root", "./sandbox"]
with MCPToolset.stdio(sys.executable, server, approval_required={"delete_note"}) as mcp:
    agent = ReActAgent(get_provider("anthropic"), mcp.tools)
    print(agent.run("Find the docs that mention step budgets and save a note about them").output)
```

---

## Design notes and limitations

The trade-offs behind these choices are written up as ADRs in
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md#6-design-decisions-and-trade-offs).

- **Synchronous by design.** Agent loops are plain sync code, which keeps them easy to read.
  Concurrency (parallel tool calls, parallel workers) uses threads at the orchestration layer.
  There is no token streaming.
- **Anthropic specifics.** The default model is `claude-sonnet-5-5` (override with
  `ANTHROPIC_MODEL` or `-m`). Assistant turns are replayed from the raw content blocks so
  thinking blocks are passed back unchanged across tool-use turns. On models that support it,
  the adapter enables server-side refusal fallback (`fallbacks="default"`, beta
  `server-side-fallback-2026-07-01`); pass `refusal_fallback=False` to turn it off.
- **Structured output by prompting.** Planner, critic and router ask for JSON and parse it
  tolerantly ([`structured.py`](src/agent_forge/structured.py)), with fallbacks when parsing
  fails. This works across all providers, including small local models. Provider-native
  structured outputs would be stricter.
- **The embedder is lexical, not semantic.** `HashingEmbedder` (feature-hashed unigrams and
  bigrams) needs no model download and is deterministic, which suits tests and demos. It
  will not match "car" with "automobile". Any object with `embed(texts) -> ndarray` can
  replace it.
- **The sandbox is not a security boundary.** `run_python` limits accidents: timeout,
  process-group kill, CPU/file-size/fd rlimits, a scrubbed environment and a temporary working
  directory. Memory limits (`RLIMIT_AS`) only apply on Linux. The code still runs as your user,
  with your filesystem and network access. Use containers, gVisor or Firecracker for untrusted
  code. The tool requires approval by default.
- **Plan-and-execute plans once.** It does not re-plan after a step fails. The module
  docstring shows where re-planning would go.
- **History trimming is opt-in** (`max_history_chars`). It rewrites history, which
  invalidates prompt caches and any reasoning blocks a provider expects back.
- **What CI checks.** Tests cover the orchestration code and each adapter's translation
  to and from its wire format, using recorded response shapes and mocked transports. CI makes
  no live API calls. The OpenAI default model (`gpt-4.1-mini`) is only a configurable
  default.

---

## Project layout

```text
src/agent_forge/
├── llm/          # types, provider interface, Anthropic / OpenAI / Ollama / Fake adapters
├── tools/        # @tool, executor (validation, errors, parallelism), approval, sandbox, builtins
├── agents/       # react, plan_execute, reflection, router, supervisor
├── memory/       # scratchpad + history trimming, embeddings, vector store, episodic
├── tracing/      # tracer (spans, JSON) and rich renderer
├── mcp/          # MCP server and client adapter
├── structured.py # JSON extraction from model text
├── demo.py       # pattern wiring + scripted demo models for the CLI
└── cli.py        # Typer CLI
examples/         # end-to-end examples, one per pattern, sample data
tests/            # offline test suite (FakeProvider, mocked transports, in-process MCP)
```

## Development

```bash
uv sync
uv run pytest                 # offline
uv run ruff check .
uv run ruff format --check .
```

## License

[MIT](LICENSE) © 2026 Aaquib

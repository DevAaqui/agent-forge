"""Parallel tool execution: independent calls from one model turn run concurrently.

The model asks for three slow lookups at once. Run sequentially they take ~3 x 0.5 s;
on the executor's thread pool they overlap. The latency is simulated with sleep().

    uv run python examples/patterns/parallel_tools.py
"""

from __future__ import annotations

import sys
import time

from agent_forge import ReActAgent, get_provider, tool
from agent_forge.agents import AgentResult
from agent_forge.llm import tool_calls
from agent_forge.llm.fake import Step, last_tool_results

FAKE_PRICES = {"AAPL": 231.5, "MSFT": 512.1, "NVDA": 188.4}


@tool
def get_quote(ticker: str) -> str:
    """Fetch the latest price for a stock ticker (simulated, 0.5 s latency).

    Args:
        ticker: Upper-case ticker symbol, e.g. "AAPL".
    """
    time.sleep(0.5)
    if ticker not in FAKE_PRICES:
        raise KeyError(f"unknown ticker {ticker}")
    return f"{ticker}: {FAKE_PRICES[ticker]}"


def script() -> list[Step]:
    return [
        tool_calls(*[("get_quote", {"ticker": t}) for t in FAKE_PRICES]),
        lambda m, t: "Quotes (simulated data): " + "; ".join(last_tool_results(m)),
    ]


def main(provider_name: str = "fake") -> AgentResult:
    task = "Get the latest prices for AAPL, MSFT and NVDA."
    result: AgentResult | None = None
    for parallel in (False, True):
        provider = get_provider(provider_name, fake_script=script())
        agent = ReActAgent(provider, [get_quote], parallel_tool_calls=parallel)
        start = time.perf_counter()
        result = agent.run(task)
        elapsed = time.perf_counter() - start
        print(f"parallel_tool_calls={parallel!s:5}  {elapsed:.2f}s  {result.output}")
    assert result is not None
    return result


if __name__ == "__main__":
    main(*sys.argv[1:2])

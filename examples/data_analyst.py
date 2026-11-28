"""Data analyst: a ReAct agent with pandas tools over a CSV file.

The agent never sees the raw file; it explores the data through narrow, validated tools
(schema/summary, group-by aggregation, filtering). Narrow tools are easier for a model to
use correctly than "run arbitrary pandas", and their arguments can be validated.

Requires the ``data`` extra: ``pip install 'agent-forge[data]'`` (included in the dev env).

    uv run python examples/data_analyst.py                     # offline, scripted
    uv run python examples/data_analyst.py anthropic "Which product grew fastest?"
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Literal

import pandas as pd

from agent_forge import ReActAgent, get_provider, render_trace
from agent_forge.agents import AgentResult
from agent_forge.llm import tool_call, tool_calls
from agent_forge.llm.fake import last_tool_results
from agent_forge.tools import FunctionTool, calculator, tool

DATA = Path(__file__).parent / "data" / "sales.csv"
DEFAULT_QUESTION = "Which region had the highest total revenue, and how did monthly revenue trend?"


def build_pandas_tools(df: pd.DataFrame) -> list[FunctionTool]:
    columns = list(df.columns)

    @tool
    def describe_dataset() -> str:
        """Show the dataset's columns, dtypes, row count and summary statistics."""
        dtypes = ", ".join(f"{c} ({t})" for c, t in df.dtypes.astype(str).items())
        return (
            f"{len(df)} rows. Columns: {dtypes}\n\n"
            f"{df.describe(include='all').round(2).to_string()}"
        )

    @tool
    def group_aggregate(
        by: list[str],
        column: str,
        agg: Literal["sum", "mean", "median", "min", "max", "count"] = "sum",
        sort_descending: bool = True,
    ) -> str:
        """Group rows by one or more columns and aggregate a numeric column.

        Args:
            by: Columns to group by, e.g. ["region"] or ["month", "product"].
            column: Numeric column to aggregate, e.g. "revenue".
            agg: Aggregation function.
            sort_descending: Sort by the aggregated value, largest first.
        """
        unknown = [c for c in [*by, column] if c not in columns]
        if unknown:
            raise ValueError(f"unknown column(s) {unknown}; available: {columns}")
        result = df.groupby(by)[column].agg(agg)
        result = result.sort_values(ascending=not sort_descending)
        return result.round(2).to_string()

    @tool
    def filter_rows(query: str, limit: int = 20) -> str:
        """Return rows matching a pandas query expression.

        Args:
            query: A DataFrame.query expression, e.g. "region == 'East' and units > 40".
            limit: Maximum number of rows to return.
        """
        try:
            matched = df.query(query, engine="python")
        except Exception as exc:
            raise ValueError(f"invalid query {query!r}: {exc}") from exc
        suffix = f"\n({len(matched)} rows matched; showing {limit})" if len(matched) > limit else ""
        return matched.head(limit).to_string(index=False) + suffix

    return [describe_dataset, group_aggregate, filter_rows]


SCRIPT = [
    tool_calls(
        ("describe_dataset", {}),
        ("group_aggregate", {"by": ["region"], "column": "revenue"}),
        ("group_aggregate", {"by": ["month"], "column": "revenue", "sort_descending": False}),
        thought="Look at the schema and both aggregations at once.",
    ),
    tool_call("group_aggregate", {"by": ["month"], "column": "revenu"}),  # typo on purpose
    tool_call(
        "group_aggregate",
        {"by": ["month"], "column": "revenue", "agg": "sum", "sort_descending": False},
        thought="Fixing the column name.",
    ),
    lambda m, t: (
        "(scripted summary of the tool output below)\n\nRevenue by region:\n"
        + m[2].tool_results[1].content
        + "\n\nRevenue by month:\n"
        + last_tool_results(m)[0]
    ),
]


def main(provider_name: str = "fake", question: str = DEFAULT_QUESTION) -> AgentResult:
    df = pd.read_csv(DATA)
    agent = ReActAgent(
        get_provider(provider_name, fake_script=SCRIPT),
        [*build_pandas_tools(df), calculator],
        name="data_analyst",
        system_prompt=(
            "You are a careful data analyst. Inspect the dataset before drawing conclusions, "
            "use the tools for every number you report, and state the figures you relied on."
        ),
        max_steps=8,
    )
    result = agent.run(question)
    assert result.trace is not None
    render_trace(result.trace, preview_chars=80)
    print("\n" + result.output)
    return result


if __name__ == "__main__":
    main(*sys.argv[1:3])

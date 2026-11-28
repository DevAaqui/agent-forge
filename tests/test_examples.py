"""Every example must run end-to-end offline with the scripted provider."""

from __future__ import annotations

import runpy
from pathlib import Path
from typing import Any

import pytest

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
SCRIPTS = sorted(p for p in EXAMPLES.rglob("*.py"))


def run_main(path: Path) -> Any:
    namespace = runpy.run_path(str(path), run_name="example_under_test")
    return namespace["main"]("fake")


@pytest.mark.parametrize("path", SCRIPTS, ids=lambda p: str(p.relative_to(EXAMPLES)))
def test_example_runs_offline(path: Path) -> None:
    result = run_main(path)
    assert result.output
    assert result.stop_reason in ("final_answer", "approved", "stop_condition")


def test_customer_support_refund_goes_through_policy_approval() -> None:
    result = run_main(EXAMPLES / "customer_support.py")
    assert result.metadata["route"] == "billing"
    decisions = [s.output for s in result.trace.find("decision") if s.name.startswith("approval")]
    assert decisions == [{"approved": True, "reason": "refund within the $50 auto-approval policy"}]


def test_data_analyst_recovers_from_a_bad_column_name() -> None:
    result = run_main(EXAMPLES / "data_analyst.py")
    errors = [s for s in result.trace.find("tool") if s.metadata.get("is_error")]
    assert len(errors) == 1
    assert "unknown column(s) ['revenu']" in errors[0].output
    assert "East" in result.output


def test_research_assistant_cites_the_corpus() -> None:
    result = run_main(EXAMPLES / "research_assistant.py")
    searches = [s for s in result.trace.find("tool") if s.name == "search_corpus"]
    assert len(searches) == 2
    assert all("[react.md]" in s.output or "[plan_and_execute.md]" in s.output for s in searches)
    assert [d["worker"] for d in result.metadata["delegations"]] == ["researcher", "writer"]

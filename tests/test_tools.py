from __future__ import annotations

import asyncio
from typing import Literal

import pytest
from pydantic import BaseModel

from agent_forge.llm.types import ToolCall
from agent_forge.tools import ToolExecutor, ToolInputError, calculator, safe_eval, tool
from agent_forge.tools.base import parse_docstring


@tool
def search_flights(
    origin: str,
    destination: str,
    cabin: Literal["economy", "business"] = "economy",
    max_stops: int = 1,
) -> dict[str, object]:
    """Search for flights between two airports.

    Args:
        origin: IATA code of the departure airport.
        destination: IATA code of the arrival airport.
        cabin: Cabin class.
        max_stops: Maximum number of stops,
            zero for direct flights only.
    """
    return {"route": f"{origin}-{destination}", "cabin": cabin, "max_stops": max_stops}


def call(name: str, **arguments: object) -> ToolCall:
    return ToolCall(id="call_1", name=name, arguments=arguments)


def test_schema_is_derived_from_signature_and_docstring() -> None:
    spec = search_flights.spec
    assert spec.name == "search_flights"
    assert spec.description == "Search for flights between two airports."
    schema = spec.input_schema
    assert schema["type"] == "object"
    assert schema["required"] == ["origin", "destination"]
    assert schema["additionalProperties"] is False
    assert schema["properties"]["cabin"]["enum"] == ["economy", "business"]
    assert schema["properties"]["max_stops"]["default"] == 1
    assert schema["properties"]["max_stops"]["description"] == (
        "Maximum number of stops, zero for direct flights only."
    )
    assert "title" not in schema
    assert "title" not in schema["properties"]["origin"]


def test_valid_call_returns_json_text() -> None:
    result = ToolExecutor([search_flights]).execute(
        call("search_flights", origin="LHR", destination="JFK", max_stops=0)
    )
    assert not result.is_error
    assert '"route": "LHR-JFK"' in result.content


def test_invalid_arguments_are_reported_back_to_the_model() -> None:
    result = ToolExecutor([search_flights]).execute(
        call("search_flights", origin="LHR", cabin="first", extra=True)
    )
    assert result.is_error
    assert "Invalid arguments for tool 'search_flights'" in result.content
    assert "destination: Field required" in result.content
    assert "cabin:" in result.content
    assert "extra: Extra inputs are not permitted" in result.content
    assert "Fix the arguments" in result.content


def test_unknown_tool_lists_available_tools() -> None:
    result = ToolExecutor([search_flights, calculator]).execute(call("book_hotel"))
    assert result.is_error
    assert "Available tools: calculator, search_flights" in result.content


def test_tool_exceptions_become_error_results() -> None:
    @tool
    def flaky() -> str:
        """Always fails."""
        raise ConnectionError("upstream timed out")

    result = ToolExecutor([flaky]).execute(call("flaky"))
    assert result.is_error
    assert result.content == "Tool 'flaky' failed: ConnectionError: upstream timed out"


class Weather(BaseModel):
    city: str
    celsius: float


def test_async_tools_and_pydantic_returns() -> None:
    @tool(name="weather")
    async def get_weather(city: str) -> Weather:
        """Current weather."""
        await asyncio.sleep(0)
        return Weather(city=city, celsius=21.5)

    result = ToolExecutor([get_weather]).execute(call("weather", city="Pune"))
    assert not result.is_error
    assert '"celsius": 21.5' in result.content


def test_decorated_function_is_still_callable() -> None:
    assert search_flights("A", "B")["route"] == "A-B"


def test_direct_run_raises_tool_input_error() -> None:
    with pytest.raises(ToolInputError):
        search_flights.run({"origin": 1})


def test_large_results_are_truncated() -> None:
    @tool
    def big() -> str:
        """Huge output."""
        return "x" * 50_000

    result = ToolExecutor([big]).execute(call("big"))
    assert len(result.content) < 21_000
    assert "truncated 30000 characters" in result.content


def test_duplicate_tool_names_are_rejected() -> None:
    with pytest.raises(ValueError, match="duplicate"):
        ToolExecutor([calculator, calculator])


def test_parse_docstring_handles_sections() -> None:
    summary, args = parse_docstring(
        """Do a thing.

        More detail.

        Args:
            a (int): First.
            b: Second.

        Returns:
            Something.
        """
    )
    assert summary == "Do a thing.\n\nMore detail."
    assert args == {"a": "First.", "b": "Second."}


@pytest.mark.parametrize(
    ("expression", "expected"),
    [("17 * 23", 391), ("2 ** 10 / 4", 256.0), ("sqrt(16) + abs(-2)", 6.0), ("-(3 % 2)", -1)],
)
def test_safe_eval(expression: str, expected: float) -> None:
    assert safe_eval(expression) == expected


@pytest.mark.parametrize(
    "expression", ["__import__('os').system('ls')", "open('x')", "2 ** 100000", "a + 1", "1 +"]
)
def test_safe_eval_rejects_unsafe_or_invalid_input(expression: str) -> None:
    with pytest.raises(ValueError):  # noqa: PT011 - message varies by case
        safe_eval(expression)


def test_calculator_tool_formats_integers() -> None:
    assert calculator.run({"expression": "10 / 2"}) == "5"

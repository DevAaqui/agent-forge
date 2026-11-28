"""Tools: typed Python functions exposed to a model as JSON-schema tools.

The :func:`tool` decorator inspects a function's signature and docstring, builds a
Pydantic model for its parameters, and derives the JSON schema the model sees. When the
model calls the tool, its arguments are validated against that same model, so a bad
call produces a precise, readable error that is sent back to the model (instead of an
exception that kills the run).

    @tool
    def get_weather(city: str, unit: Literal["c", "f"] = "c") -> str:
        '''Look up the current weather.

        Args:
            city: City name, e.g. "Paris".
            unit: Temperature unit.
        '''
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import inspect
import json
import re
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any, get_type_hints, overload

from pydantic import BaseModel, ConfigDict, Field, ValidationError, create_model

from agent_forge.llm.types import ToolSpec


class ToolInputError(ValueError):
    """The model supplied arguments that do not match the tool's schema."""


class Tool(ABC):
    """Anything an agent can call."""

    name: str
    description: str
    #: Dangerous tools are only executed after an approver says yes.
    requires_approval: bool = False

    @property
    @abstractmethod
    def input_schema(self) -> dict[str, Any]:
        """JSON schema for the tool's arguments."""

    @abstractmethod
    def run(self, arguments: dict[str, Any]) -> str:
        """Execute the tool. Raise :class:`ToolInputError` for invalid arguments."""

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name=self.name, description=self.description, input_schema=self.input_schema
        )

    def __repr__(self) -> str:
        return f"<{type(self).__name__} {self.name}>"


_ARGS_HEADER = re.compile(r"^\s*(Args|Arguments|Parameters):\s*$")
_SECTION_HEADER = re.compile(r"^\s*(Returns|Raises|Yields|Examples?|Notes?):\s*$")
_ARG_LINE = re.compile(r"^\s*(\*{0,2}\w+)\s*(\([^)]*\))?\s*:\s*(.*)$")


def parse_docstring(doc: str | None) -> tuple[str, dict[str, str]]:
    """Split a Google-style docstring into (summary, {arg: description})."""
    if not doc:
        return "", {}
    lines = inspect.cleandoc(doc).splitlines()
    summary: list[str] = []
    args: dict[str, str] = {}
    section = "summary"
    current: str | None = None
    for line in lines:
        if _ARGS_HEADER.match(line):
            section, current = "args", None
            continue
        if _SECTION_HEADER.match(line):
            section, current = "other", None
            continue
        if section == "summary":
            summary.append(line)
        elif section == "args":
            match = _ARG_LINE.match(line)
            if match and (not line.startswith(" " * 8) or current is None):
                current = match.group(1).lstrip("*")
                args[current] = match.group(3).strip()
            elif current and line.strip():
                args[current] = f"{args[current]} {line.strip()}".strip()
    return "\n".join(summary).strip(), args


def _clean_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Drop Pydantic's auto-generated titles; they add tokens without adding meaning."""
    schema = dict(schema)
    schema.pop("title", None)
    props = {}
    for key, prop in schema.get("properties", {}).items():
        prop = dict(prop)
        prop.pop("title", None)
        props[key] = prop
    if "properties" in schema:
        schema["properties"] = props
    return schema


def format_validation_error(tool_name: str, error: ValidationError) -> str:
    problems = []
    for err in error.errors():
        location = ".".join(str(p) for p in err["loc"]) or "(root)"
        problems.append(f"- {location}: {err['msg']}")
    return f"Invalid arguments for tool '{tool_name}':\n" + "\n".join(problems)


def _run_coroutine(coro: Any) -> Any:
    """Run a coroutine from sync code, even if an event loop is already running here."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


def stringify(value: Any) -> str:
    """Turn a tool's return value into text for the model."""
    if isinstance(value, str):
        return value
    if isinstance(value, BaseModel):
        return value.model_dump_json(indent=2)
    return json.dumps(value, indent=2, default=str)


class FunctionTool(Tool):
    """A tool backed by a plain (sync or async) Python function."""

    def __init__(
        self,
        fn: Callable[..., Any],
        *,
        name: str | None = None,
        description: str | None = None,
        requires_approval: bool = False,
    ) -> None:
        self.fn = fn
        self.name = name or fn.__name__
        summary, arg_docs = parse_docstring(fn.__doc__)
        self.description = description or summary or self.name
        self.requires_approval = requires_approval
        self.params_model = self._build_model(fn, arg_docs)

    def _build_model(self, fn: Callable[..., Any], arg_docs: dict[str, str]) -> type[BaseModel]:
        hints = get_type_hints(fn, include_extras=True)
        fields: dict[str, Any] = {}
        for param in inspect.signature(fn).parameters.values():
            if param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD):
                raise TypeError(f"tool {self.name!r}: *args/**kwargs are not supported")
            annotation = hints.get(param.name, Any)
            default = ... if param.default is inspect.Parameter.empty else param.default
            fields[param.name] = (
                annotation,
                Field(default=default, description=arg_docs.get(param.name)),
            )
        model_name = "".join(part.title() for part in self.name.split("_")) + "Args"
        return create_model(model_name, __config__=ConfigDict(extra="forbid"), **fields)

    @property
    def input_schema(self) -> dict[str, Any]:
        return _clean_schema(self.params_model.model_json_schema())

    def validate(self, arguments: dict[str, Any]) -> BaseModel:
        try:
            return self.params_model.model_validate(arguments)
        except ValidationError as exc:
            raise ToolInputError(format_validation_error(self.name, exc)) from exc

    def run(self, arguments: dict[str, Any]) -> str:
        validated = self.validate(arguments)
        kwargs = {name: getattr(validated, name) for name in type(validated).model_fields}
        result = self.fn(**kwargs)
        if inspect.isawaitable(result):
            result = _run_coroutine(result)
        return stringify(result)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """Calling the tool directly calls the underlying function."""
        return self.fn(*args, **kwargs)


@overload
def tool(fn: Callable[..., Any], /) -> FunctionTool: ...


@overload
def tool(
    *, name: str | None = None, description: str | None = None, requires_approval: bool = False
) -> Callable[[Callable[..., Any]], FunctionTool]: ...


def tool(
    fn: Callable[..., Any] | None = None,
    /,
    *,
    name: str | None = None,
    description: str | None = None,
    requires_approval: bool = False,
) -> FunctionTool | Callable[[Callable[..., Any]], FunctionTool]:
    """Turn a typed function into a :class:`FunctionTool`.

    Use bare (``@tool``) or with options (``@tool(requires_approval=True)``).
    """

    def wrap(func: Callable[..., Any]) -> FunctionTool:
        return FunctionTool(
            func, name=name, description=description, requires_approval=requires_approval
        )

    return wrap(fn) if fn is not None else wrap

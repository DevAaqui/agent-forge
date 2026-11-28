"""Small, safe, general-purpose tools."""

from __future__ import annotations

import ast
import math
import operator
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

from agent_forge.tools.base import tool

_BINARY_OPS: dict[type[ast.operator], Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS: dict[type[ast.unaryop], Callable[[Any], Any]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}
_FUNCTIONS: dict[str, Callable[..., Any]] = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sqrt": math.sqrt,
    "log": math.log,
    "log10": math.log10,
    "exp": math.exp,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "floor": math.floor,
    "ceil": math.ceil,
}
_CONSTANTS = {"pi": math.pi, "e": math.e, "tau": math.tau}
_MAX_EXPONENT = 1000


def safe_eval(expression: str) -> float | int:
    """Evaluate an arithmetic expression without ``eval``.

    Walks the AST and only allows numbers, + - * / // % **, unary +/-, a whitelist of
    math functions and the constants pi, e and tau.
    """

    def visit(node: ast.AST) -> Any:
        match node:
            case ast.Expression(body=body):
                return visit(body)
            case ast.Constant(value=value) if isinstance(value, int | float) and not isinstance(
                value, bool
            ):
                return value
            case ast.Name(id=name) if name in _CONSTANTS:
                return _CONSTANTS[name]
            case ast.BinOp(left=left, op=op, right=right) if type(op) in _BINARY_OPS:
                lhs, rhs = visit(left), visit(right)
                if isinstance(op, ast.Pow) and abs(rhs) > _MAX_EXPONENT:
                    raise ValueError(f"exponent too large (max {_MAX_EXPONENT})")
                return _BINARY_OPS[type(op)](lhs, rhs)
            case ast.UnaryOp(op=op, operand=operand) if type(op) in _UNARY_OPS:
                return _UNARY_OPS[type(op)](visit(operand))
            case ast.Call(func=ast.Name(id=name), args=args, keywords=[]) if name in _FUNCTIONS:
                return _FUNCTIONS[name](*(visit(a) for a in args))
            case _:
                raise ValueError(f"unsupported expression element: {ast.dump(node)[:60]}")

    try:
        tree = ast.parse(expression.strip(), mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"could not parse expression {expression!r}") from exc
    return visit(tree)


@tool
def calculator(expression: str) -> str:
    """Evaluate an arithmetic expression exactly, e.g. "(17 * 23) + sqrt(16)".

    Supports + - * / // % **, parentheses, pi, e, and functions abs, round, min, max,
    sqrt, log, log10, exp, sin, cos, tan, floor, ceil.

    Args:
        expression: The arithmetic expression to evaluate.
    """
    result = safe_eval(expression)
    if isinstance(result, float):
        result = float(f"{result:.12g}")  # hide binary floating-point noise
        if result.is_integer() and abs(result) < 1e15:
            result = int(result)
    return str(result)


@tool
def current_time() -> str:
    """Return the current date and time in UTC (ISO 8601)."""
    return datetime.now(UTC).isoformat(timespec="seconds")

"""Safe AST-based calculator tool (does not use eval)."""

from __future__ import annotations

import ast
import math
import operator
from collections.abc import Callable
from typing import Any

from pydantic import BaseModel, Field

from orchestrator.tools.registry import Tool

MAX_EXPONENT = 1000
MAX_EXPRESSION_LENGTH = 256

_BINARY_OPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
}

_UNARY_OPS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_SAFE_FUNCTIONS: dict[str, Callable[..., Any]] = {
    "abs": abs,
    "max": max,
    "min": min,
    "round": round,
    "sqrt": math.sqrt,
}

_SAFE_CONSTANTS: dict[str, float] = {
    "e": math.e,
    "pi": math.pi,
}


class CalculatorArgs(BaseModel):
    """Input arguments for the calculator tool."""

    expression: str = Field(
        ...,
        min_length=1,
        max_length=MAX_EXPRESSION_LENGTH,
        description="Arithmetic expression to evaluate safely (no code execution).",
    )


def _eval_node(node: ast.AST) -> int | float:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)

    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ValueError(f"Unsupported constant: {node.value!r}")
        return node.value

    if isinstance(node, ast.Name):
        if node.id in _SAFE_CONSTANTS:
            return _SAFE_CONSTANTS[node.id]
        raise ValueError(f"Unsupported identifier: '{node.id}'")

    if isinstance(node, ast.UnaryOp):
        op_fn = _UNARY_OPS.get(type(node.op))
        if op_fn is None:
            raise ValueError(f"Unsupported unary operator: {type(node.op).__name__}")
        return op_fn(_eval_node(node.operand))

    if isinstance(node, ast.BinOp):
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        if isinstance(node.op, ast.Pow):
            if abs(right) > MAX_EXPONENT:
                raise ValueError(f"Exponent {right} exceeds safe limit ({MAX_EXPONENT}).")
            return left**right
        op_fn = _BINARY_OPS.get(type(node.op))
        if op_fn is None:
            raise ValueError(f"Unsupported binary operator: {type(node.op).__name__}")
        return op_fn(left, right)

    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name):
            raise ValueError("Only simple function calls are allowed.")
        func = _SAFE_FUNCTIONS.get(node.func.id)
        if func is None:
            raise ValueError(f"Unsupported function: '{node.func.id}'")
        if node.keywords:
            raise ValueError("Keyword arguments are not supported.")
        args = [_eval_node(arg) for arg in node.args]
        result = func(*args)
        if not isinstance(result, (int, float)) or isinstance(result, bool):
            raise ValueError("Function did not return a number.")
        return result

    raise ValueError(f"Unsupported expression syntax: {type(node).__name__}")


def safe_calculate(expression: str) -> int | float:
    """Parse and safely evaluate a mathematical expression without eval()."""
    if len(expression) > MAX_EXPRESSION_LENGTH:
        raise ValueError(f"Expression exceeds maximum length ({MAX_EXPRESSION_LENGTH}).")
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Invalid math syntax: {exc.msg}") from exc
    return _eval_node(tree)


def make_calculator_tool() -> Tool:
    """Create the safe calculator Tool."""

    def _run(args: CalculatorArgs) -> str:
        result = safe_calculate(args.expression)
        if isinstance(result, float) and result.is_integer():
            return str(int(result))
        return str(result)

    return Tool(
        name="calculator",
        description=(
            "Safely evaluate arithmetic expressions (+, -, *, /, //, %, **, parentheses) "
            "and math helpers (sqrt, abs, round, min, max, pi, e)."
        ),
        args_model=CalculatorArgs,
        handler=_run,
    )

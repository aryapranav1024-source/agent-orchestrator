"""Tests for orchestrator.tools.calculator."""

from __future__ import annotations

import pytest

from orchestrator.tools.calculator import make_calculator_tool, safe_calculate
from orchestrator.tools.registry import ToolRegistry


@pytest.mark.parametrize(
    ("expr", "expected"),
    [
        ("2 + 3 * 4", 14),
        ("(2 + 3) * 4", 20),
        ("10 / 4", 2.5),
        ("10 // 4", 2),
        ("10 % 3", 1),
        ("2 ** 10", 1024),
        ("-5 + abs(-3)", -2),
        ("sqrt(16)", 4.0),
        ("round(pi, 2)", 3.14),
        ("max(1, 5, 3)", 5),
        ("min(1, 5, 3)", 1),
    ],
)
def test_safe_calculate_valid_expressions(expr: str, expected: int | float) -> None:
    assert safe_calculate(expr) == pytest.approx(expected)


@pytest.mark.parametrize(
    "bad_expr",
    [
        "__import__('os').system('echo hi')",
        "open('secret.txt').read()",
        "lambda x: x",
        "(1).__class__",
        "2 ** 5000",
        "unknown_var + 1",
        "1 +",
        "'hello'",
        "True + 1",
    ],
)
def test_safe_calculate_rejects_unsafe_or_invalid_expressions(bad_expr: str) -> None:
    with pytest.raises(ValueError):
        safe_calculate(bad_expr)


def test_calculator_tool_returns_clean_strings_and_errors() -> None:
    registry = ToolRegistry()
    registry.register(make_calculator_tool())

    ok = registry.execute("calculator", {"expression": "sqrt(81)"})
    assert ok.ok is True
    assert ok.output == "9"

    div_zero = registry.execute("calculator", {"expression": "1 / 0"})
    assert div_zero.ok is False

    unsafe = registry.execute("calculator", {"expression": "__import__('os')"})
    assert unsafe.ok is False

"""Tests for the lightweight tensor scratchpad runner (learnai.scratch)."""

from __future__ import annotations

import json
import subprocess
import sys

import pytest

from learnai.scratch import MAX_VALUE_CHARS, format_value, run_scratch


def test_plain_python_expression_and_math_preload() -> None:
    res = run_scratch("python", "x = math.sqrt(16)\nx + 2")
    assert res["error"] is None
    assert res["stdout"] == ""
    assert res["value"] == "6.0"
    assert isinstance(res["durationMs"], int) and res["durationMs"] >= 0


def test_stdout_capture_and_none_last_expression() -> None:
    res = run_scratch("python", "print('hello')\nprint('world')")
    assert res["error"] is None
    assert res["stdout"] == "hello\nworld\n"
    assert res["value"] is None


def test_statements_without_trailing_expression() -> None:
    res = run_scratch("python", "total = 0\nfor i in range(5):\n    total += i\n")
    assert res["error"] is None
    assert res["stdout"] == ""
    assert res["value"] is None


def test_empty_code_is_a_noop() -> None:
    res = run_scratch("python", "   \n# just a comment\n")
    assert res["error"] is None
    assert res["stdout"] == ""
    assert res["value"] is None


def test_loads_helpers_from_solution_code() -> None:
    solution = """
def double(x):
    return x * 2

CONSTANT = 10
print("should not leak into scratch stdout")
"""
    res = run_scratch("python", "double(CONSTANT) + 1", solution_code=solution)
    assert res["error"] is None
    assert res["stdout"] == ""
    assert res["value"] == "21"


def test_broken_solution_code_does_not_block_standalone_scratch() -> None:
    broken_syntax = "def incomplete(x):\n    return x +\n"
    res = run_scratch("python", "2 + 3", solution_code=broken_syntax)
    assert res["error"] is None
    assert res["value"] == "5"

    broken_runtime = "raise RuntimeError('unfinished module')\n"
    res2 = run_scratch("python", "math.floor(3.9)", solution_code=broken_runtime)
    assert res2["error"] is None
    assert res2["value"] == "3"


def test_syntax_and_runtime_errors_are_reported_cleanly() -> None:
    syntax = run_scratch("python", "x = (1 + 2")
    assert syntax["value"] is None
    assert syntax["error"] is not None
    assert "SyntaxError" in syntax["error"]

    runtime = run_scratch("python", "a = 1\nb = 0\na / b")
    assert runtime["value"] is None
    assert runtime["error"] is not None
    assert "ZeroDivisionError" in runtime["error"]
    assert "<scratch>" in runtime["error"]
    assert "scratch.py" not in runtime["error"]


def test_torch_tensor_formatting_and_preload() -> None:
    pytest.importorskip("torch")
    res = run_scratch("torch", "x = torch.arange(6, dtype=torch.float32).reshape(2, 3)\nx")
    assert res["error"] is None
    assert res["stdout"] == ""
    assert res["value"] is not None
    assert res["value"].startswith("shape=(2, 3), dtype=torch.float32\n")
    assert "tensor(" in res["value"]


def test_torch_solution_helper_and_stdout() -> None:
    pytest.importorskip("torch")
    solution = """
import torch

def scaled(x):
    return x * 0.5
"""
    res = run_scratch(
        "torch",
        "t = torch.ones(2, 2)\nprint('sum =', t.sum().item())\nscaled(t)",
        solution_code=solution,
    )
    assert res["error"] is None
    assert "sum = 4.0" in res["stdout"]
    assert res["value"] is not None
    assert "shape=(2, 2), dtype=torch.float32" in res["value"]


def test_large_value_is_truncated() -> None:
    big = "a" * (MAX_VALUE_CHARS + 500)
    formatted = format_value(big)
    assert len(formatted) <= MAX_VALUE_CHARS
    assert formatted.endswith("... (truncated)")


def test_cli_module_roundtrip_over_stdio() -> None:
    payload = json.dumps(
        {
            "framework": "python",
            "code": "print('ping')\n[i * i for i in range(4)]",
            "solutionCode": "",
        }
    )
    proc = subprocess.run(
        [sys.executable, "-m", "learnai.scratch"],
        input=payload,
        text=True,
        capture_output=True,
        check=True,
        timeout=10,
    )
    data = json.loads(proc.stdout)
    assert data["stdout"] == "ping\n"
    assert data["value"] == "[0, 1, 4, 9]"
    assert data["error"] is None
    assert isinstance(data["durationMs"], int)


def test_cli_module_handles_bad_json_gracefully() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "learnai.scratch"],
        input="not-json",
        text=True,
        capture_output=True,
        check=True,
        timeout=10,
    )
    data = json.loads(proc.stdout)
    assert data["error"] is not None
    assert "JSONDecodeError" in data["error"]

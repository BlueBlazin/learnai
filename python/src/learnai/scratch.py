"""Lightweight tensor scratchpad runner (``python -m learnai.scratch``).

Reads a single JSON request object from stdin::

    {"framework": "torch" | "jax" | "mlx" | "python", "code": "...", "solutionCode": "...",
     "problemDir": "/abs/path/problems/<track>/<id>"}

``solutionCode`` and ``problemDir`` are optional. With ``problemDir``, the problem's
provided libraries (``libraries`` in problem.toml) are importable under their names, as
they are while the problem is judged. For a lesson of a chain, ``solutionCode`` (the
learner's current file) is also importable under the chain's module name, so ``import
dyad as dd`` in a snippet is the learner's own library.

Writes a single JSON response object to stdout::

    {"stdout": "...", "value": "..." | null, "error": "..." | null, "durationMs": 12}
"""

from __future__ import annotations

import ast
import contextlib
import importlib
import importlib.util
import io
import json
import math
import os
import sys
import time
import tomllib
import traceback
import types
from importlib.abc import MetaPathFinder
from pathlib import Path
from typing import Any

#: Maximum formatted value length in characters.
MAX_VALUE_CHARS = 4000

#: Maximum captured stdout/stderr length in characters.
MAX_STDOUT_CHARS = 16000

_TRUNCATION_SUFFIX = "\n... (truncated)"


def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    keep = max(0, limit - len(_TRUNCATION_SUFFIX))
    return text[:keep].rstrip() + _TRUNCATION_SUFFIX


def _preload_framework(framework: str) -> dict[str, Any]:
    """Builds the default scratchpad namespace for ``framework``."""
    ns: dict[str, Any] = {"__name__": "__scratch__", "math": math}
    if framework == "torch":
        with contextlib.suppress(Exception):
            torch = importlib.import_module("torch")
            ns["torch"] = torch
            ns["nn"] = torch.nn
            ns["F"] = torch.nn.functional
    elif framework == "jax":
        with contextlib.suppress(Exception):
            jax = importlib.import_module("jax")
            jnp = importlib.import_module("jax.numpy")
            ns["jax"] = jax
            ns["jnp"] = jnp
    elif framework == "mlx":
        with contextlib.suppress(Exception):
            mx = importlib.import_module("mlx.core")
            ns["mx"] = mx
    return ns


def _is_tensor_like(obj: Any) -> bool:
    if isinstance(obj, type):
        return False
    return hasattr(obj, "shape") and hasattr(obj, "dtype")


def format_value(obj: Any) -> str:
    """Formats the result of a scratchpad expression concisely."""
    if _is_tensor_like(obj):
        try:
            shape: Any = tuple(obj.shape)
        except Exception:  # noqa: BLE001
            shape = getattr(obj, "shape", "?")
        dtype = getattr(obj, "dtype", "?")
        text = f"shape={shape}, dtype={dtype}\n{obj!r}"
    else:
        text = repr(obj)
    return _truncate(text, MAX_VALUE_CHARS)


def _format_error(exc: BaseException) -> str:
    """Formats an exception concisely, hiding internal ``scratch.py`` frames."""
    if isinstance(exc, SyntaxError):
        return _truncate("".join(traceback.format_exception_only(type(exc), exc)).strip(), MAX_VALUE_CHARS)

    tb = traceback.extract_tb(exc.__traceback__)
    this_file = os.path.abspath(__file__)
    user_frames = [
        frame
        for frame in tb
        if os.path.abspath(frame.filename) != this_file
    ]
    parts: list[str] = []
    if user_frames:
        parts.append("Traceback (most recent call last):\n")
        parts.extend(traceback.format_list(user_frames))
    parts.extend(traceback.format_exception_only(type(exc), exc))
    return _truncate("".join(parts).strip(), MAX_VALUE_CHARS)


def _combine_output(out_text: str, err_text: str) -> str:
    if out_text and err_text:
        sep = "" if out_text.endswith("\n") else "\n"
        combined = f"{out_text}{sep}{err_text}"
    else:
        combined = out_text or err_text
    return _truncate(combined, MAX_STDOUT_CHARS)


class _Unimportable(MetaPathFinder):
    """Makes ``import <name>`` say why the module could not be provided."""

    def __init__(self, name: str, reason: str) -> None:
        self.name, self.reason = name, reason

    def find_spec(self, fullname: str, path: Any = None, target: Any = None) -> None:
        if fullname == self.name:
            raise ImportError(self.reason)


def _unimportable(name: str, reason: str) -> None:
    sys.modules.pop(name, None)
    sys.meta_path.insert(0, _Unimportable(name, reason))


def _provide_libraries(problem_dir: str) -> str | None:
    """Make the problem's provided libraries importable; return the module name a
    chain lesson's own file goes by (None for every other problem)."""
    from learnai import chain as chains

    directory = Path(problem_dir).resolve()
    try:
        raw = tomllib.loads((directory / "problem.toml").read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError):
        return None
    env = os.environ.get("LEARNAI_ROOT")
    root = Path(env).resolve() if env else directory.parents[2]
    libraries = raw.get("libraries")
    for name in libraries if isinstance(libraries, list) else []:
        if not isinstance(name, str):
            continue
        module_name = name
        try:
            chain = chains.load_chain(root, name)
            module_name = chain.module
            spec = importlib.util.spec_from_file_location(module_name, chain.library_path)
            module = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
            sys.modules[module_name] = module
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                spec.loader.exec_module(module)  # type: ignore[union-attr]
        except Exception as exc:  # noqa: BLE001 - say so when the snippet imports it
            _unimportable(
                module_name,
                f"the provided library `{name}` could not be loaded: {type(exc).__name__}: {exc}",
            )
    own = raw.get("chain")
    if not isinstance(own, str) or not own:
        return None
    try:
        return chains.load_chain(root, own).module
    except chains.ChainError:
        return own


def _load_own_library(name: str, solution_code: str, ns: dict[str, Any]) -> None:
    """Run a chain lesson's file as the module ``name`` and bring its names into ``ns``."""
    module = types.ModuleType(name)
    module.__file__ = "<solution>"
    sys.modules[name] = module
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            exec(compile(solution_code, "<solution>", "exec"), module.__dict__)  # noqa: S102
    except (Exception, SystemExit) as exc:  # noqa: BLE001
        # The snippet still runs; `import <name>` in it says what is wrong with the file.
        line = "".join(traceback.format_exception_only(type(exc), exc)).strip().splitlines()[-1]
        _unimportable(name, f"your `{name}` file did not run: {line}")
        return
    ns.update((key, value) for key, value in vars(module).items() if not key.startswith("__"))


def run_scratch(
    framework: str,
    code: str,
    solution_code: str | None = None,
    problem_dir: str | None = None,
) -> dict[str, Any]:
    """Executes ``code`` in a fresh namespace for ``framework`` and returns the wire dict."""
    started = time.perf_counter()
    ns = _preload_framework(framework)
    defaults = dict(ns)
    own_module = _provide_libraries(problem_dir) if problem_dir else None

    if own_module and solution_code and solution_code.strip():
        _load_own_library(own_module, solution_code, ns)
    elif own_module:
        _unimportable(own_module, f"there is no `{own_module}` file to import yet")
    elif solution_code and solution_code.strip():
        discard_out = io.StringIO()
        discard_err = io.StringIO()
        try:
            compiled_solution = compile(solution_code, "<solution>", "exec")
            with (
                contextlib.redirect_stdout(discard_out),
                contextlib.redirect_stderr(discard_err),
            ):
                exec(compiled_solution, ns)  # noqa: S102
        except (Exception, SystemExit):  # noqa: BLE001
            # Unfinished or broken solution code must not prevent running standalone scratch code.
            for key, val in defaults.items():
                ns.setdefault(key, val)

    out_buf = io.StringIO()
    err_buf = io.StringIO()
    value: str | None = None
    error: str | None = None

    try:
        tree = ast.parse(code, filename="<scratch>", mode="exec")
        with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
            if tree.body:
                if isinstance(tree.body[-1], ast.Expr):
                    prefix = tree.body[:-1]
                    if prefix:
                        prefix_mod = ast.Module(body=prefix, type_ignores=[])
                        exec(compile(prefix_mod, "<scratch>", "exec"), ns)  # noqa: S102
                    last_expr = ast.Expression(body=tree.body[-1].value)
                    result = eval(compile(last_expr, "<scratch>", "eval"), ns)
                    if result is not None:
                        value = format_value(result)
                else:
                    exec(compile(tree, "<scratch>", "exec"), ns)  # noqa: S102
    except (Exception, SystemExit) as exc:  # noqa: BLE001
        error = _format_error(exc)

    duration_ms = max(0, round((time.perf_counter() - started) * 1000))
    return {
        "stdout": _combine_output(out_buf.getvalue(), err_buf.getvalue()),
        "value": value,
        "error": error,
        "durationMs": duration_ms,
    }


def main() -> None:
    """Entry point for ``python -m learnai.scratch``."""
    # Keep the JSON protocol on a private copy of stdout so any C-level warnings
    # emitted when importing ML libraries go to stderr instead of corrupting stdout.
    responses = os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8")
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    sys.stdout = sys.stderr

    try:
        raw = sys.stdin.read()
        request = json.loads(raw) if raw.strip() else {}
        if not isinstance(request, dict):
            raise TypeError("request must be a JSON object")
        framework = request.get("framework", "python")
        code = request.get("code", "")
        solution_code = request.get("solutionCode")
        problem_dir = request.get("problemDir")
        if not isinstance(framework, str) or not isinstance(code, str):
            raise TypeError("framework and code must be strings")
        if solution_code is not None and not isinstance(solution_code, str):
            raise TypeError("solutionCode must be a string or null")
        if problem_dir is not None and not isinstance(problem_dir, str):
            raise TypeError("problemDir must be a string or null")
        response = run_scratch(framework, code, solution_code, problem_dir)
    except Exception as exc:  # noqa: BLE001 - never exit without valid JSON
        response = {
            "stdout": "",
            "value": None,
            "error": f"{type(exc).__name__}: {exc}",
            "durationMs": 0,
        }

    responses.write(json.dumps(response) + "\n")
    responses.flush()


if __name__ == "__main__":
    main()

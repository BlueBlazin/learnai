"""``learnai new <track>/<id>``: scaffold a problem directory.

The scaffold is a complete, runnable toy problem (scale a tensor by a factor) in the
house layout. Every place the author must rewrite is marked ``TODO(author)``, and
``learnai validate`` refuses a problem that still contains the marker.
"""

from __future__ import annotations

from pathlib import Path

from learnai import chain as chains
from learnai.problem import DIFFICULTIES, FRAMEWORKS, LEVELS, TENSOR_FRAMEWORKS
from learnai.validate import ID_PATTERN, PLACEHOLDER


class ScaffoldError(Exception):
    pass


_IMPORTS = {
    "torch": ("import torch", "torch.Tensor"),
    "jax": ("import jax\nimport jax.numpy as jnp", "jax.Array"),
    "mlx": ("import mlx.core as mx", "mx.array"),
    "python": ("", "list[float]"),
}

_STARTER = '''{imports}def scale(x: {tensor}, factor: float = 2.0) -> {tensor}:
    """{todo}: one-line summary of what to compute.

    x: {todo}: shape and dtype.
    Returns {todo}: shape and dtype.
    """
    raise NotImplementedError
'''

_REFERENCE = """{imports}def scale(x: {tensor}, factor: float = 2.0) -> {tensor}:
    # {todo}: the reference solution. Comment the non-obvious steps.
    return {body}
"""

_MUTANT = """# BUG: {todo}: describe the bug in one line (this one ignores `factor`).
{imports}def scale(x: {tensor}, factor: float = 2.0) -> {tensor}:
    return {body}
"""

_TESTS_TENSOR = '''"""Tests for {id}."""

import numpy as np

from learnai.judge import case

# {todo}: replace with real cases. At least one public and one hidden case; every
# mutant must fail at least one of them.


@case("a small worked example", public=True)
def worked_example(ctx):
    ctx.check("scale", np.array([1.0, 2.0, 3.0], dtype=np.float32), factor=3.0)


@case("a random batch")
def random_batch(ctx):
    ctx.check("scale", ctx.randn(4, 8), factor=0.5)
'''

_TESTS_PYTHON = '''"""Tests for {id}."""

from learnai.judge import case, check

# {todo}: replace with real cases. At least one public and one hidden case; every
# mutant must fail at least one of them.


@case("a small worked example", public=True)
def worked_example(ctx):
    xs = [1.0, 2.0, 3.0]
    check.equal(ctx.call("scale", xs, factor=3.0), ctx.expected("scale", xs, factor=3.0))


@case("a longer list")
def longer_list(ctx):
    xs = [float(v) for v in ctx.rng.integers(-9, 9, size=20)]
    check.equal(ctx.call("scale", xs, factor=0.5), ctx.expected("scale", xs, factor=0.5))
'''

_STATEMENT = """{todo}: one or two sentences stating the task and what makes it interesting.

## Specification

```python
def scale(x, factor=2.0): ...
```

{todo}: the exact definition, with math where it helps: $y_i = c \\cdot x_i$.

- `x`: {todo}.
- Returns {todo}.

## Shapes

| name | shape | dtype |
|---|---|---|
| `x` | `(n,)` | float32 |
| result | `(n,)` | float32 |

## Example

```python
scale([1.0, 2.0, 3.0], factor=3.0)   # [3.0, 6.0, 9.0]
```

## Constraints

- {todo}: input ranges, sizes, tolerances, what is not allowed.

## Why this matters

{todo}: one short paragraph connecting the problem to real inference systems.
"""

_HINTS = """{todo}: first hint. A nudge toward the key observation, no code.

---

{todo}: second hint. The approach, stated concretely.

---

{todo}: third hint. Close to the solution: the formula or the key line.
"""

_EDITORIAL = """## The idea

{todo}: explain the approach of the reference and why it is correct.

## Reference solution (PyTorch)

```python
{todo}
```

## Common mistakes

- {todo}: each mutant should correspond to one of these.

## Complexity

{todo}
"""


_CHAIN_TESTS = '''"""Tests for {id}, a lesson of the chain `{chain}`."""

from learnai.judge import case, check

# {todo}: replace with real cases. At least one public and one hidden case; every
# mutant must fail at least one of them. `ctx.solution` is the learner's whole library
# file, so call what this lesson adds through it. A submit also runs the cases of the
# earlier lessons of the chain; these cases cover this lesson only.


@case("{todo}: a small worked example", public=True)
def worked_example(ctx):
    {module} = ctx.solution
    check.equal(callable({module}.{name}), True, label="{name}")


@case("{todo}: what the mutants get wrong")
def hidden_example(ctx):
    {module} = ctx.solution
    check.equal(callable({module}.{name}), True, label="{name}")
'''

_CHAIN_STATEMENT = """{todo}: where this lesson sits in `{module}` and what it adds.

## Specification

{todo}: the full rule for each definition of this lesson ({names}), with a worked
example in numbers.

## Constraints

- {todo}: what is not allowed.
"""

_CHAIN_EDITORIAL = """## The idea

{todo}: explain the reference's version of this lesson's definitions.

## Common mistakes

- {todo}: each mutant should correspond to one of these.

## In the wild

{todo}: the same design decision in PyTorch, with the source file and function named.
"""


def _create_chain_lesson(
    root: Path, track: str, problem_id: str, chain_id: str, title: str | None,
    difficulty: str, level: int,
) -> Path:  # fmt: skip
    """A lesson directory of a chain: metadata and prose to rewrite, files cut from the library."""
    try:
        chain = chains.load_chain(root, chain_id)
        if not chain.has(problem_id):
            raise ScaffoldError(
                f"libraries/{chain_id}/chain.toml has no lesson {problem_id!r}; add a "
                "`[[lesson]]` table with its pieces first"
            )
        lesson = chain.lesson(problem_id)
        plan = chains.Plan(chain)
        starter = chains.Outline(plan.starter_text(lesson))
    except chains.ChainError as exc:
        raise ScaffoldError(str(exc)) from exc
    stubbed = plan.stubbed(lesson)
    if not stubbed:
        raise ScaffoldError(f"lesson {problem_id!r} has no function in `pieces` or `extends`")
    # Entry names: what the lesson adds at the top level, and the classes it adds to.
    entry = list(
        dict.fromkeys(
            name.split(".")[0]
            for name in [u.name for u in plan.units_of(lesson, "pieces")] + stubbed
            if not name.split(".")[0].startswith("_")
        )
    ) or [stubbed[0].split(".")[0]]

    track_dir = root / "problems" / track
    directory = track_dir / problem_id
    siblings = list(track_dir.glob("*/problem.toml")) if track_dir.is_dir() else []
    (directory / "mutants").mkdir(parents=True, exist_ok=True)
    if not (track_dir / "track.toml").exists():
        n_tracks = len(list((root / "problems").glob("*/track.toml")))
        (track_dir / "track.toml").write_text(
            f'id = "{track}"\n'
            f'title = "{track.replace("-", " ").title()}"\n'
            f'description = "{PLACEHOLDER}: one or two sentences about this track."\n'
            f"order = {10 * (n_tracks + 1)}\n",
            encoding="utf-8",
        )

    def write(relative: str, text: str) -> None:
        (directory / relative).write_text(text, encoding="utf-8")

    listed = ", ".join(f'"{name}"' for name in entry)
    previous = f'"{chain.lessons[lesson.index - 1].id}"' if lesson.index else ""
    write(
        "problem.toml",
        f'id = "{problem_id}"\n'
        f"title = {_toml_string(title or lesson.title or problem_id.replace('-', ' ').title())}\n"
        f'track = "{track}"\n'
        f"order = {10 * (len(siblings) + 1)}\n"
        f'difficulty = "{difficulty}"\n'
        f"level = {level}\n"
        'frameworks = ["python"]\n'
        'judges = ["numeric"]\n'
        f'tags = ["{PLACEHOLDER}"]\n'
        f"prerequisites = [{previous}]\n"
        'requires = "cpu"\n'
        f"entry = [{listed}]\n"
        "time_limit_s = 10\n"
        f'chain = "{chain.id}"\n',
    )
    fields = {
        "id": problem_id,
        "chain": chain.id,
        "module": chain.module,
        "name": entry[0],
        "names": ", ".join(f"`{name}`" for name in stubbed),
        "todo": PLACEHOLDER,
    }
    write("tests.py", _CHAIN_TESTS.format(**fields))
    write("statement.md", _CHAIN_STATEMENT.format(**fields))
    write("hints.md", _HINTS.format(todo=PLACEHOLDER))
    write("editorial.md", _CHAIN_EDITORIAL.format(**fields))
    # An overlay mutant holds only what it changes: here, the stub of the first piece.
    unit = starter.units[stubbed[0]][0]
    body = starter.unit_lines(unit)
    if unit.owner_class is not None:
        header = starter.classes[unit.owner_class]
        head = starter.lines[header.node.lineno - 1 : starter.header_end(header.node)]
        body = [*head, *("    " + line if line else line for line in body)]
    write(
        "mutants/todo_bug.py",
        f"# BUG: {PLACEHOLDER}: one line on the bug. Keep only the definitions the bug "
        "changes; they are put over the reference by name.\n" + "\n".join(body) + "\n",
    )
    chains.build(root, chain, only=problem_id)
    return directory


def _toml_string(text: str) -> str:
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'


def create(
    root: Path,
    target: str,
    *,
    title: str | None = None,
    frameworks: list[str] | None = None,
    difficulty: str = "easy",
    level: int = 1,
    chain: str | None = None,
) -> Path:
    """Create ``problems/<track>/<id>/`` (and track.toml if the track is new).

    ``chain``: scaffold a lesson of that chain. Its reference and starter are cut from
    the chain's library, so ``chain.toml`` must already list the lesson.
    """
    parts = target.strip("/").split("/")
    if len(parts) != 2 or not all(ID_PATTERN.match(part) for part in parts):
        raise ScaffoldError("expected <track>/<id>, both lowercase words joined by hyphens")
    track, problem_id = parts
    if chain is not None:
        if difficulty not in DIFFICULTIES:
            raise ScaffoldError(f"difficulty must be one of {', '.join(DIFFICULTIES)}")
        if level not in LEVELS:
            raise ScaffoldError("level must be 1, 2, or 3")
        existing = [p for p in (root / "problems").glob(f"*/{problem_id}") if p.is_dir()]
        if existing:
            raise ScaffoldError(f"problem id {problem_id!r} already exists at {existing[0]}")
        return _create_chain_lesson(root, track, problem_id, chain, title, difficulty, level)
    frameworks = frameworks or list(TENSOR_FRAMEWORKS)
    for name in frameworks:
        if name not in FRAMEWORKS:
            raise ScaffoldError(f"unknown framework {name!r}")
    if "python" in frameworks and len(frameworks) > 1:
        raise ScaffoldError('"python" cannot be combined with tensor frameworks')
    if "python" not in frameworks and "torch" not in frameworks and frameworks != ["mlx"]:
        raise ScaffoldError(
            'tensor problems must include "torch" (the oracle); the one exception is an '
            "MLX-only problem, `--frameworks mlx`, whose MLX reference is the oracle"
        )
    if difficulty not in DIFFICULTIES:
        raise ScaffoldError(f"difficulty must be one of {', '.join(DIFFICULTIES)}")
    if level not in LEVELS:
        raise ScaffoldError("level must be 1, 2, or 3")
    existing = [p for p in (root / "problems").glob(f"*/{problem_id}") if p.is_dir()]
    if existing:
        raise ScaffoldError(f"problem id {problem_id!r} already exists at {existing[0]}")

    track_dir = root / "problems" / track
    directory = track_dir / problem_id
    siblings = [p for p in track_dir.glob("*/problem.toml")] if track_dir.is_dir() else []
    for folder in ("starter", "reference", "mutants"):
        (directory / folder).mkdir(parents=True, exist_ok=True)

    def write(relative: str, text: str) -> None:
        (directory / relative).write_text(text, encoding="utf-8")

    if not (track_dir / "track.toml").exists():
        n_tracks = len(list((root / "problems").glob("*/track.toml")))
        (track_dir / "track.toml").write_text(
            f'id = "{track}"\n'
            f'title = "{track.replace("-", " ").title()}"\n'
            f'description = "{PLACEHOLDER}: one or two sentences about this track."\n'
            f"order = {10 * (n_tracks + 1)}\n",
            encoding="utf-8",
        )

    title = title or problem_id.replace("-", " ").title()
    listed = ", ".join(f'"{name}"' for name in frameworks)
    requires = "mlx-gpu" if frameworks == ["mlx"] else "cpu"
    write(
        "problem.toml",
        f'id = "{problem_id}"\n'
        f'title = "{title}"\n'
        f'track = "{track}"\n'
        f"order = {10 * (len(siblings) + 1)}\n"
        f'difficulty = "{difficulty}"\n'
        f"level = {level}\n"
        f"frameworks = [{listed}]\n"
        'judges = ["numeric"]\n'
        f'tags = ["{PLACEHOLDER}"]\n'
        "prerequisites = []\n"
        f'requires = "{requires}"\n'
        'entry = ["scale"]\n'
        "time_limit_s = 10\n",
    )
    for name in frameworks:
        imports, tensor = _IMPORTS[name]
        imports = f"{imports}\n\n\n" if imports else ""
        good = "[v * factor for v in x]" if name == "python" else "x * factor"
        write(
            f"starter/{name}.py",
            _STARTER.format(imports=imports, tensor=tensor, todo=PLACEHOLDER),
        )
        write(
            f"reference/{name}.py",
            _REFERENCE.format(imports=imports, tensor=tensor, todo=PLACEHOLDER, body=good),
        )
    oracle = "torch" if "torch" in frameworks else frameworks[0]
    imports, tensor = _IMPORTS[oracle]
    write(
        "mutants/ignores_factor.py",
        _MUTANT.format(
            imports=f"{imports}\n\n\n" if imports else "\n\n",
            tensor=tensor,
            todo=PLACEHOLDER,
            body="[v * 2.0 for v in x]" if oracle == "python" else "x * 2.0",
        ),
    )
    tests = _TESTS_PYTHON if oracle == "python" else _TESTS_TENSOR
    write("tests.py", tests.format(id=problem_id, todo=PLACEHOLDER))
    write("statement.md", _STATEMENT.format(todo=PLACEHOLDER))
    write("hints.md", _HINTS.format(todo=PLACEHOLDER))
    write("editorial.md", _EDITORIAL.format(todo=PLACEHOLDER))
    return directory

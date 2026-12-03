"""Check the prefix property of the chain: every lesson's cut of forge.py imports and
passes its own test class and the classes of every earlier lesson.

    uv run --project python --extra webgpu python libraries/forge/check_prefix.py [lesson id ...]

For each lesson the reference is cut with the chain tool into a temporary directory,
beside a copy of test_forge.py, and pytest runs there on the classes up to that lesson.
Also verifies that CPU lessons (orders 10..160) never import ``wgpu``.
Exit status 1 when a lesson fails.
"""

from __future__ import annotations

import ast
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / "python" / "src"))

from learnai import chain as chains


def lesson_classes() -> dict[str, str]:
    """The test class of each lesson id, read from the `lesson = "..."` line of each class."""
    found: dict[str, str] = {}
    for node in ast.parse((HERE / "test_forge.py").read_text(encoding="utf-8")).body:
        if isinstance(node, ast.ClassDef):
            for statement in node.body:
                if (
                    isinstance(statement, ast.Assign)
                    and len(statement.targets) == 1
                    and isinstance(statement.targets[0], ast.Name)
                    and statement.targets[0].id == "lesson"
                    and isinstance(statement.value, ast.Constant)
                    and isinstance(statement.value.value, str)
                ):
                    found[statement.value.value] = node.name
    return found


def run_lesson(
    plan: chains.Plan,
    lesson: chains.Lesson,
    classes: dict[str, str],
    directory: str,
) -> tuple[int, str, str]:
    work = Path(directory) / lesson.id
    work.mkdir()
    ref_text = plan.reference_text(lesson)
    starter_text = plan.starter_text(lesson)
    if lesson.order <= 160 and ("import wgpu" in ref_text or "import wgpu" in starter_text):
        return 1, "CPU lesson unexpectedly imports wgpu", ref_text[:500]

    (work / "forge.py").write_text(ref_text, encoding="utf-8")
    (work / "forge_starter.py").write_text(starter_text, encoding="utf-8")
    starter_check = subprocess.run(
        [sys.executable, "-c", "import forge_starter"],
        cwd=work,
        capture_output=True,
        text=True,
        check=False,
    )
    if starter_check.returncode != 0:
        return 1, "starter failed to import", starter_check.stderr[-1000:]
    shutil.copy(HERE / "test_forge.py", work / "test_forge.py")
    selected = [
        f"test_forge.py::{classes[item.id]}" for item in plan.chain.lessons[: lesson.index + 1]
    ]
    env = os.environ.copy()
    command = [
        sys.executable,
        "-m",
        "pytest",
        "-q",
        "-p",
        "no:cacheprovider",
        "--rootdir",
        str(work),
    ]
    run = subprocess.run(
        [*command, *selected], cwd=work, env=env, capture_output=True, text=True, check=False
    )
    lines = run.stdout.strip().splitlines()
    summary = lines[-1] if lines else run.stderr.strip()[-300:]
    return run.returncode, summary, run.stdout + "\n" + run.stderr


def main(wanted: set[str]) -> int:
    chain = chains.load_chain(ROOT, "forge")
    plan = chains.Plan(chain)
    if plan.errors:
        print("\n".join(plan.errors))
        return 1
    classes = lesson_classes()
    missing = [lesson.id for lesson in chain.lessons if lesson.id not in classes]
    extra = [name for name in classes if not chain.has(name)]
    if missing or extra:
        print(f"lessons with no test class: {missing}; classes of no lesson: {extra}")
        return 1
    lessons = [lesson for lesson in chain.lessons if not wanted or lesson.id in wanted]
    failed = 0
    # Use max_workers=4 so Metal GPU contexts do not contend excessively.
    with tempfile.TemporaryDirectory() as directory, ThreadPoolExecutor(max_workers=4) as pool:
        jobs = [pool.submit(run_lesson, plan, lesson, classes, directory) for lesson in lessons]
        for lesson, job in zip(lessons, jobs):
            code, summary, output = job.result()
            print(f"{'ok  ' if code == 0 else 'FAIL'}  {lesson.order:>3}  {lesson.id:<28} {summary}")
            if code != 0:
                failed += 1
                print(output[-3000:])
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(set(sys.argv[1:])))

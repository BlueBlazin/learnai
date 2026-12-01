"""Check the prefix property of the chain: every lesson's cut of backends.py imports and
passes its own test class and the classes of every earlier lesson.

    python/.venv/bin/python libraries/backends/check_prefix.py [lesson id ...]

For each lesson the reference is cut with the chain tool into a temporary directory,
beside a copy of test_backends.py, and pytest runs there on the classes up to that
lesson with ``libraries/dyad`` and ``libraries/nabla`` on ``PYTHONPATH``.
Exit status 1 when a lesson fails.
"""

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


def lesson_classes():
    """The test class of each lesson id, read from the `lesson = "..."` line of each class."""
    found = {}
    for node in ast.parse((HERE / "test_backends.py").read_text(encoding="utf-8")).body:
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


def run_lesson(plan, lesson, classes, directory):
    work = Path(directory) / lesson.id
    work.mkdir()
    (work / "backends.py").write_text(plan.reference_text(lesson), encoding="utf-8")
    shutil.copy(HERE / "test_backends.py", work / "test_backends.py")
    selected = [
        f"test_backends.py::{classes[item.id]}" for item in plan.chain.lessons[: lesson.index + 1]
    ]
    env = os.environ.copy()
    # Lessons 10..50 must NOT import wgpu; lessons 10..90 must NOT import nabla.
    extra = [str(ROOT / "libraries" / "dyad")]
    if lesson.order >= 100:
        extra.append(str(ROOT / "libraries" / "nabla"))
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = os.pathsep.join([*extra, existing] if existing else extra)
    command = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--rootdir", str(work)]
    run = subprocess.run(
        [*command, *selected], cwd=work, env=env, capture_output=True, text=True, check=False
    )
    lines = run.stdout.strip().splitlines()
    return run.returncode, lines[-1] if lines else run.stderr.strip()[-300:], run.stdout + "\n" + run.stderr


def main(wanted):
    chain = chains.load_chain(ROOT, "backends")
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
    # Use max_workers=4 so Metal GPU contexts don't contend excessively.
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

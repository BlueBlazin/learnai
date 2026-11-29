"""The harness worker: loads the problem, imports the solution, runs the cases.

Run by the supervisor in ``learnai.harness``; not a public entry point. Everything
the solution prints goes to a capture file (see ``capture.py``); this process writes
protocol lines to a private duplicate of the original stdout.
"""

from __future__ import annotations

import argparse
import ctypes
import importlib.util
import os
import platform
import signal
import sys
import threading
import time
import traceback
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

from learnai import assets, hardware, protocol
from learnai import chain as chains
from learnai.capture import FdCapture
from learnai.problem import Problem, ProblemError, load_problem
from learnai.tracebacks import (
    exception_line,
    format_user_traceback,
    raise_of_non_exception,
    raised_in,
)

MIN_IMPORT_LIMIT_S = 10.0
#: How long a block that runs off the clock may take before the supervisor gives up on
#: the process. Generous: such a block is library code, never the solution's.
OFF_THE_CLOCK_ALLOWANCE_S = 120.0


class CaseTimeout(BaseException):
    """Raised on the main thread by the soft time limit.

    Derives from BaseException so that a solution's ``except Exception`` does not
    swallow it.
    """


class HarnessFailure(Exception):
    """Something outside the solution is wrong (bad problem, missing framework)."""


#: Whether the soft limit is a SIGALRM timer. Windows has no SIGALRM.
HAS_ALARM = hasattr(signal, "setitimer")


class _ThreadTimer:
    """The soft limit where there is no SIGALRM: a timer thread that asks the
    interpreter to raise CaseTimeout in the main thread.

    Like a signal handler, the exception arrives between two bytecodes of the main
    thread, so it stops a Python loop and not a long call inside a C extension. Unlike
    a signal, it does not cut a blocking call such as ``time.sleep`` short; the hard
    limit covers that.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._timer: threading.Timer | None = None
        self._deadline = 0.0
        self._fired = False
        self._main = ctypes.c_ulong(threading.main_thread().ident or 0)

    def _raise_in_main(self, exception: type[BaseException] | None) -> None:
        # None (a null pointer) withdraws an exception that was requested and has not
        # been raised yet.
        target = None if exception is None else ctypes.py_object(exception)
        ctypes.pythonapi.PyThreadState_SetAsyncExc(self._main, target)

    def start(self, seconds: float) -> None:
        with self._lock:
            timer = threading.Timer(seconds, lambda: self._fire(timer))
            timer.daemon = True
            self._timer, self._deadline = timer, time.monotonic() + seconds
            timer.start()

    def _fire(self, timer: threading.Timer) -> None:
        with self._lock:
            if self._timer is timer:  # not stopped, not replaced
                self._timer, self._fired = None, True
                self._raise_in_main(CaseTimeout)

    def stop(self) -> float:
        """Disarm; return the seconds that were left (0.0 if it was not armed)."""
        with self._lock:
            timer, self._timer = self._timer, None
            if timer is None:
                if self._fired:
                    # It fired as the block was ending. If the exception has not been
                    # raised yet, it must not surface later, outside the block.
                    self._fired = False
                    self._raise_in_main(None)
                return 0.0
            timer.cancel()
            return max(0.0, self._deadline - time.monotonic())


_thread_timer = _ThreadTimer()


def _arm(seconds: float) -> None:
    if HAS_ALARM:
        signal.setitimer(signal.ITIMER_REAL, seconds)
    else:
        _thread_timer.start(seconds)


def _disarm() -> float:
    """Stop the soft limit's timer; return the seconds that were left on it."""
    if HAS_ALARM:
        return signal.setitimer(signal.ITIMER_REAL, 0)[0]
    return _thread_timer.stop()


@contextmanager
def soft_time_limit(seconds: float):
    """Raise CaseTimeout in the main thread after ``seconds`` (see harness.py)."""

    def on_alarm(signum: int, frame: Any) -> None:
        raise CaseTimeout

    previous = signal.signal(signal.SIGALRM, on_alarm) if HAS_ALARM else None
    _arm(seconds)
    try:
        yield
    finally:
        _disarm()
        if HAS_ALARM:
            signal.signal(signal.SIGALRM, previous)


def import_file(name: str, path: Path) -> ModuleType:
    """Import the file at ``path`` as module ``name`` without touching sys.path."""
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


#: Prefix of the case id that stands for an earlier lesson of a chain.
REGRESSION_PREFIX = "regression:"


@dataclass
class EarlierLesson:
    """One regression row: an earlier lesson of the chain, judged with its own problem."""

    lesson: str
    title: str
    problem: Problem
    cases: list

    @property
    def id(self) -> str:
        return REGRESSION_PREFIX + self.lesson

    @property
    def name(self) -> str:
        return f"earlier lesson: {self.title or self.lesson}"


class Worker:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.capture = FdCapture(args.capture_file)
        self.started_at = time.perf_counter()
        self.ended = False
        self.guard: Any = None  # forbidden-call guard, when the problem has a list
        #: The (forbidden, forbidden_source) lists that ``guard`` enforces.
        self.guard_lists: tuple[tuple[str, ...], tuple[str, ...]] = ((), ())
        #: Files of the provided libraries (``libraries`` in problem.toml).
        self.library_files: list[str] = []
        #: Real case id -> (skip object, message) for cases this machine cannot run.
        self.skips: dict[str, tuple[dict[str, str], str]] = {}
        self.hardware_met = True
        #: What the supervisor was last told this process is doing (import or case).
        self.current: dict[str, Any] | None = None
        #: Seconds of the current phase spent with the clock stopped (judge/warmup.py).
        self.paused_s = 0.0
        self._pause_depth = 0

    # -- emitting --------------------------------------------------------------

    def emit(self, event: dict[str, Any]) -> None:
        self.capture.write_protocol(protocol.encode(event))

    def activity(self, **info: Any) -> None:
        self.current = info if info.get("phase") in ("import", "case") else None
        self.paused_s = 0.0
        self.capture.write_protocol(protocol.encode_internal(info))

    @contextmanager
    def off_the_clock(self):
        """Stop the clock of the running phase for the length of the block.

        Used for one-time library costs that are not the solution's doing (see
        ``learnai.judge.warmup``). The soft time limit is suspended and restored
        with what was left of it; the supervisor is told to wait (``deadline_s``: how
        long from now until the soft limit would fire), and again when the block ends;
        the time is added to ``paused_s``, which ``run_case`` subtracts.
        """
        if self._pause_depth:
            yield
            return
        self._pause_depth += 1
        remaining = _disarm()
        if self.current is not None:
            waiting = {**self.current, "deadline_s": remaining + OFF_THE_CLOCK_ALLOWANCE_S}
            self.capture.write_protocol(protocol.encode_internal(waiting))
        started = time.perf_counter()
        try:
            yield
        finally:
            self.paused_s += time.perf_counter() - started
            self._pause_depth -= 1
            if self.current is not None:
                resumed = {**self.current, "deadline_s": remaining}
                self.capture.write_protocol(protocol.encode_internal(resumed))
            if remaining > 0:
                _arm(remaining)

    def end(
        self, status: str, statuses: list[str], total: int, metrics: list, **extra: Any
    ) -> None:
        event = {
            "event": "end",
            "status": status,
            "passed": sum(1 for s in statuses if s == "pass"),
            "total": total,
            "skipped": sum(1 for s in statuses if s == "skipped"),
            "duration_ms": round((time.perf_counter() - self.started_at) * 1000, 3),
            "metrics": metrics,
        }
        event.update({k: v for k, v in extra.items() if v is not None})
        self.emit(event)
        self.ended = True

    def forward_captured_as_log(self) -> None:
        """Pass captured output through as diagnostic (non-protocol) stdout lines."""
        data, total = self.capture.take()
        text = protocol.truncate_output(data, total)
        for line in text.splitlines():
            self.capture.write_protocol(protocol.sanitize_log_line(line))

    # -- the run ---------------------------------------------------------------

    def run(self) -> int:
        # Imported here, after capture is in place, so that anything a framework
        # prints while loading cannot reach the protocol stream.
        from learnai.judge import frameworks, warmup
        from learnai.judge.context import ModuleStore
        from learnai.judge.registry import load_cases

        warmup.install(self.off_the_clock)
        warmup.watch_imports()
        args = self.args
        try:
            problem = load_problem(args.problem)
        except ProblemError as exc:
            raise HarnessFailure(str(exc)) from exc
        if problem.asset_errors:
            raise HarnessFailure("problem.toml: " + "; ".join(problem.asset_errors))
        if args.framework not in problem.frameworks:
            raise HarnessFailure(
                f"problem {problem.id!r} does not support framework {args.framework!r} "
                f"(supported: {', '.join(problem.frameworks) or 'none'})"
            )
        solution_path = Path(args.solution).resolve()
        if not solution_path.is_file():
            raise HarnessFailure(f"solution file not found: {solution_path}")

        if "jax" in (args.framework, problem.oracle_framework):
            cache = assets.cache_dir(assets.root_of(problem.path), "jax")
            frameworks.use_jax_compilation_cache(cache)
        try:
            fw = frameworks.get(args.framework)
            oracle_fw = frameworks.get(problem.oracle_framework)
        except frameworks.FrameworkUnavailable as exc:
            raise HarnessFailure(str(exc)) from exc

        root = assets.root_of(problem.path)
        lesson = self.chain_lesson(problem, root)
        self.provide_libraries(problem, root)

        all_cases = load_cases(problem.tests_path)
        cases = [
            c
            for c in all_cases
            if c.applies_to(args.framework) and (c.public or args.mode == "submit")
        ]
        if args.case is not None:
            cases = [c for c in cases if c.id == args.case]
            if not cases:
                raise HarnessFailure(
                    f"no case with id {args.case!r} in {args.mode} mode for {problem.id!r}"
                )

        models = assets.models_dir(root)
        self.plan_skips(problem, cases, models)
        runnable = [c for c in cases if c.id not in self.skips]
        # Regression: on a full submit of a chain lesson, the earlier lessons of the
        # chain are judged too, one row each, after the lesson's own cases.
        rows: list[EarlierLesson] = []
        full_submit = args.mode == "submit" and args.case is None and not args.no_regression
        if lesson is not None and full_submit and runnable:
            rows = self.earlier_lessons(lesson[0], lesson[1], root, models)

        env = {
            "python": platform.python_version(),
            "platform": f"{platform.system()} {platform.machine()}",
            "device": fw.device,
        }
        for adapter in {fw.name: fw, oracle_fw.name: oracle_fw}.values():
            if adapter.name != "python":
                env[adapter.name] = adapter.version
        self.emit(
            {
                "event": "start",
                "problem": problem.id,
                "framework": args.framework,
                "mode": args.mode,
                "cases": [self.case_info(c) for c in cases] + [self.row_info(r) for r in rows],
                "env": env,
                "requires": problem.requires,
                "requires_met": self.hardware_met,
                **({"chain": lesson[0].id} if lesson is not None else {}),
            }
        )

        if not runnable:
            # Nothing this machine can run: the solution is not even imported.
            for case in cases:
                self.emit(self.skipped(case))
            self.finish(problem, cases, ["skipped"] * len(cases), [])
            return 0

        if problem.forbidden or problem.forbidden_source:
            from learnai.judge.forbidden import Guard

            # In place before the solution is imported, so that `from torch import
            # softmax` binds the guard, not the function.
            self.guard = Guard(
                problem.forbidden,
                solution_path,
                problem.forbidden_source,
                trusted_files=self.library_files,
            )
            self.guard_lists = (problem.forbidden, problem.forbidden_source)
            self.guard.install()
            found = self.guard.scan_source()
            if found is not None:
                # Something that can only be detected in the source: nothing is run,
                # and every case this machine can run fails for that reason.
                detail = self.guard.rule_text()
                statuses = []
                for case in cases:
                    if case.id in self.skips:
                        self.emit(self.skipped(case))
                        statuses.append("skipped")
                        continue
                    self.emit({"event": "case_start", "id": case.id})
                    self.emit(self.case_end(case.id, "fail", 0.0, found.message, detail, "", []))
                    statuses.append("fail")
                for row in rows:
                    self.emit({"event": "case_start", "id": row.id})
                    self.emit(self.case_end(row.id, "fail", 0.0, found.message, detail, "", []))
                    statuses.append("fail")
                self.finish(problem, cases, statuses, [])
                return 0

        solution, failure = self.import_solution(problem, solution_path)
        if solution is None:
            message, detail = failure
            statuses = []
            for case in cases:
                statuses.append("skipped")
                if case.id in self.skips:
                    self.emit(self.skipped(case))
                    continue
                # One line only: the traceback is on the `end` event, once.
                self.emit(
                    self.case_end(
                        case.id, "skipped", 0.0, "not run: " + message, None, "", [],
                        skip={"kind": "aborted"},
                    )
                )  # fmt: skip
            for row in rows:
                statuses.append("skipped")
                self.emit(
                    self.case_end(
                        row.id, "skipped", 0.0, "not run: " + message, None, "", [],
                        skip={"kind": "aborted"},
                    )
                )  # fmt: skip
            total = len(cases) + len(rows)
            self.end("import_error", statuses, total, [], message=message, detail=detail)
            return 0
        if lesson is not None:
            # The learner's file is the library: importable under the chain's name too.
            sys.modules[lesson[0].module] = solution

        store = ModuleStore(problem, solution, fw, oracle_fw, models_dir=models)
        statuses = []
        case_metrics: list[list[dict[str, Any]]] = []
        for case in cases:
            if case.id in self.skips:
                self.emit(self.skipped(case))
                statuses.append("skipped")
                continue
            result = self.run_case(problem, case, store, solution_path)
            statuses.append(result["status"])
            case_metrics.append(result["metrics"])
            self.emit(result)
        for row in rows:
            result = self.run_earlier(row, solution, fw, oracle_fw, models, solution_path)
            statuses.append(result["status"])
            self.emit(result)
        self.finish(problem, cases, statuses, protocol.summarize_metrics(case_metrics))
        return 0

    # -- chains: provided libraries and regression -----------------------------------

    def chain_lesson(self, problem: Problem, root: Path) -> tuple[Any, Any] | None:
        """The chain and lesson of a chain lesson; None for every other problem."""
        if problem.chain is None:
            return None
        try:
            chain = chains.load_chain(root, problem.chain)
            return chain, chain.lesson(problem.id)
        except chains.ChainError as exc:
            raise HarnessFailure(f"problem.toml: chain = {problem.chain!r}: {exc}") from exc

    def provide_libraries(self, problem: Problem, root: Path) -> None:
        """Make each chain named in ``libraries`` importable under its module name.

        The complete reference library is imported now, before the tests and the
        solution are, so `import dyad` in either finds it.
        """
        for name in problem.libraries:
            if name == problem.chain:
                raise HarnessFailure(
                    f"problem.toml: `libraries` names {name!r}, the chain this lesson builds"
                )
            try:
                chain = chains.load_chain(root, name)
                path = chain.library_path.resolve()
                import_file(chain.module, path)
            except chains.ChainError as exc:
                raise HarnessFailure(f"problem.toml: libraries: {exc}") from exc
            except Exception as exc:  # a broken library is not the learner's doing
                raise HarnessFailure(
                    f"the provided library {name!r} failed to import: {exception_line(exc)}"
                ) from exc
            self.library_files.append(str(path))

    def earlier_lessons(self, chain: Any, lesson: Any, root: Path, models: Path) -> list:
        """A row for each earlier lesson of the chain that has a problem directory."""
        from learnai.judge.registry import load_cases

        directories = chains.lesson_dirs(root, chain)
        rows = []
        for earlier in chain.lessons[: lesson.index]:
            if earlier.id not in directories:
                self.capture.write_diagnostic(
                    f"learnai.harness: regression: lesson {earlier.id!r} of chain "
                    f"{chain.id!r} has no problem directory; not run\n"
                )
                continue
            try:
                problem = load_problem(directories[earlier.id])
                cases = load_cases(problem.tests_path)
            except Exception as exc:  # an earlier lesson that does not load
                raise HarnessFailure(
                    f"regression: cannot load lesson {earlier.id!r}: {exception_line(exc)}"
                ) from exc
            # A case this machine cannot run (hardware, a missing asset) is left out:
            # what the current lesson requires decides whether the run can be accepted.
            states = {spec.name: assets.state_of(spec, models) for spec in problem.assets}
            runnable = [
                c
                for c in cases
                if c.applies_to(self.args.framework)
                and hardware.available(c.requires)
                and all(
                    name in states and states[name].present
                    for name in (c.assets if c.assets is not None else tuple(states))
                )
            ]
            rows.append(EarlierLesson(earlier.id, earlier.title or problem.title, problem, runnable))
        return rows

    def row_info(self, row: EarlierLesson) -> dict[str, Any]:
        return {"id": row.id, "name": row.name, "public": False, "regression": row.lesson}

    def use_guard(self, problem: Problem, solution_path: Path) -> Any:
        """Switch the forbidden-call guard to ``problem``'s lists. Returns what the
        source scan finds when the lists are new, else None."""
        lists = (problem.forbidden, problem.forbidden_source)
        if lists == self.guard_lists:
            return None
        from learnai.judge.forbidden import Guard

        if self.guard is not None:
            self.guard.uninstall()
        self.guard, self.guard_lists = None, lists
        if not any(lists):
            return None
        self.guard = Guard(lists[0], solution_path, lists[1], trusted_files=self.library_files)
        found = self.guard.scan_source()
        if found is None:
            self.guard.install()
        return found

    def run_earlier(
        self,
        row: EarlierLesson,
        solution: ModuleType,
        fw: Any,
        oracle_fw: Any,
        models: Path,
        solution_path: Path,
    ) -> dict[str, Any]:
        """Judge one earlier lesson against the same solution; one ``case_end`` for all of it.

        The lesson is judged with its own problem: its oracle, entry names, forbidden
        lists, and time limits. It stops at its first case that does not pass.
        """
        from learnai.judge.context import ModuleStore

        self.emit({"event": "case_start", "id": row.id})
        started = time.perf_counter()
        info: dict[str, Any] = {"lesson": row.lesson, "total": len(row.cases), "passed": 0}
        status, message, detail, stdout = "pass", None, None, ""
        missing = [name for name in row.problem.entry if not hasattr(solution, name)]
        found = self.use_guard(row.problem, solution_path)
        if found is not None:
            status, message, detail = "fail", found.message, self.guard.rule_text()
            self.guard, self.guard_lists = None, ((), ())
        elif missing:
            names = ", ".join(f"`{name}`" for name in missing)
            status = "fail"
            message = f"the solution no longer defines {names}, which this lesson needs"
        else:
            store = ModuleStore(row.problem, solution, fw, oracle_fw, models_dir=models)
            for case in row.cases:
                result = self.run_case(row.problem, case, store, solution_path, report_as=row.id)
                if result["status"] == "pass":
                    info["passed"] += 1
                    continue
                status, detail, stdout = result["status"], result["detail"], result["stdout"]
                message = f"{case.name}: {result['message']}"
                info["failed_case"] = {"id": case.id, "name": case.name}
                break
        duration_ms = (time.perf_counter() - started) * 1000
        event = self.case_end(row.id, status, duration_ms, message, detail, stdout, [])
        event["regression"] = info
        return event

    # -- cases this machine cannot run ---------------------------------------------

    def plan_skips(self, problem: Problem, cases: list, models: Path) -> None:
        """Decide, before anything runs, which cases this machine cannot run and why.

        A case is skipped when the hardware it ``requires`` is absent, or when an
        asset it needs is not downloaded. Hardware is checked first: fetching weights
        would not help on a machine that cannot run the case anyway.
        """
        if problem.requires not in hardware.REQUIREMENTS:
            raise HarnessFailure(
                f"problem.toml: requires must be one of {', '.join(hardware.REQUIREMENTS)}"
            )
        self.hardware_met = hardware.available(problem.requires)
        states = {spec.name: assets.state_of(spec, models) for spec in problem.assets}
        for case in cases:
            if case.requires != "cpu":
                if case.requires != problem.requires:
                    raise HarnessFailure(
                        f"case {case.id!r} has requires={case.requires!r}, but problem.toml "
                        f"says requires = {problem.requires!r}; a case may require only "
                        '"cpu" or what the problem requires'
                    )
                if not self.hardware_met:
                    self.skips[case.id] = (
                        {"kind": "hardware", "requires": case.requires},
                        "skipped: " + hardware.missing_message(case.requires),
                    )
                    continue
            for name in case.assets if case.assets is not None else tuple(states):
                if name not in states:
                    raise HarnessFailure(
                        f"case {case.id!r} names the asset {name!r}, which problem.toml "
                        "does not declare in `[[assets]]`"
                    )
                if not states[name].present:
                    self.skips[case.id] = (
                        {"kind": "asset", "asset": name},
                        "skipped: " + assets.missing_message(states[name].spec),
                    )
                    break

    def case_info(self, case: Any) -> dict[str, Any]:
        info: dict[str, Any] = {"id": case.id, "name": case.name, "public": case.public}
        if case.requires != "cpu":
            info["requires"] = case.requires
        if case.stage is not None:
            info["stage"] = case.stage
        return info

    def skipped(self, case: Any) -> dict[str, Any]:
        skip, message = self.skips[case.id]
        return self.case_end(case.id, "skipped", 0.0, message, None, "", [], skip=skip)

    def finish(self, problem: Problem, cases: list, statuses: list[str], metrics: list) -> None:
        """Emit ``end`` with the verdict, explaining an incomplete run in words."""
        kinds = [self.skips[c.id][0]["kind"] for c in cases if c.id in self.skips]
        verdict = protocol.verdict_for(statuses, skip_kinds=kinds, hardware_met=self.hardware_met)
        extra: dict[str, Any] = {}
        passed = sum(1 for s in statuses if s == "pass")
        ran = len(statuses) - len(kinds)
        if verdict == "assets_missing":
            names = dict.fromkeys(
                self.skips[c.id][0]["asset"]
                for c in cases
                if c.id in self.skips and self.skips[c.id][0]["kind"] == "asset"
            )
            specs = [problem.asset(name) for name in names]
            commands = " and ".join(f"`{spec.fetch_command}`" for spec in specs)
            which = ", ".join(spec.describe() for spec in specs)
            ran_text = f"{passed} of {ran} cases that could run passed; " if ran else ""
            extra["message"] = (
                f"{ran_text}{len(kinds)} of {len(cases)} cases were skipped because a model "
                f"asset is not downloaded: {which}. Fetch with {commands}, then run again."
            )
            extra["missing_assets"] = [
                {
                    "name": spec.name,
                    "repo": spec.repo,
                    "size_mb": spec.size_mb,
                    "fetch_command": spec.fetch_command,
                }
                for spec in specs
            ]
        elif verdict == "hardware_missing":
            need = hardware.describe(problem.requires)
            if kinds:
                ran_text = f"{passed} of {ran} cases that could run passed; " if ran else ""
                extra["message"] = (
                    f"{ran_text}{len(kinds)} of {len(cases)} cases were skipped because they "
                    f"need {need}, which this machine does not have. The solution can only "
                    "be accepted on a machine that runs every case."
                )
            else:
                extra["message"] = (
                    f"every case passed, but this problem requires {need}, which this "
                    "machine does not have, so the run does not count as accepted"
                )
            extra["missing_hardware"] = problem.requires
        # One status per listed case: the lesson's own and the regression rows.
        self.end(verdict, statuses, len(statuses), metrics, **extra)

    def import_solution(
        self, problem: Problem, path: Path
    ) -> tuple[ModuleType | None, tuple[str, str | None]]:
        # The override exists so the judge's own tests need not wait ten seconds.
        floor = float(os.environ.get("LEARNAI_IMPORT_LIMIT_S", MIN_IMPORT_LIMIT_S))
        limit = max(problem.time_limit_s, floor)
        self.capture.begin()
        self.activity(phase="import", limit_s=limit)
        failure: tuple[str, str | None] = ("", None)
        module: ModuleType | None = None
        try:
            with soft_time_limit(limit):
                module = import_file("solution", path)
        except CaseTimeout:
            failure = (f"importing the solution did not finish within {limit:g} s", None)
        except KeyboardInterrupt:
            raise
        except BaseException as exc:  # noqa: BLE001 - a solution may raise anything
            module = None
            line = exception_line(exc)
            if type(exc).__name__ == "ForbiddenCall":
                line = str(exc)
            failure = (
                f"the solution failed to import: {line}",
                format_user_traceback(exc, str(path)),
            )
        if module is not None:
            missing = [name for name in problem.entry if not hasattr(module, name)]
            if missing:
                names = ", ".join(f"`{name}`" for name in missing)
                detail = (
                    f"{path.name} must define: {', '.join(problem.entry)}\n"
                    f"missing: {', '.join(missing)}\n"
                )
                failure = (f"the solution does not define {names}", detail)
                module = None
        self.activity(phase="idle")
        # Import-time prints belong to no case; surface them as diagnostic log lines.
        self.forward_captured_as_log()
        return module, failure

    @staticmethod
    def describe_error(
        exc: BaseException, user_file: str, also_show: tuple[str, ...]
    ) -> tuple[str, str, str | None]:
        """Status, message, and detail for an exception that escaped a case.

        The message is the exception line; the detail is a traceback of the learner's
        frames (or the test's, when the learner's file is not involved).
        """
        message = raise_of_non_exception(exc, user_file) or exception_line(exc)
        return "error", message, format_user_traceback(exc, user_file, also_show)

    def case_end(
        self,
        case_id: str,
        status: str,
        duration_ms: float,
        message: str | None,
        detail: str | None,
        stdout: str,
        metrics: list[dict[str, Any]],
        *,
        skip: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        event = {
            "event": "case_end",
            "id": case_id,
            "status": status,
            "duration_ms": round(duration_ms, 3),
            "message": message,
            "detail": detail,
            "stdout": stdout,
            "metrics": metrics,
        }
        if skip is not None:
            event["skip"] = skip  # why a skipped case did not run (protocol.SKIP_KINDS)
        return event

    def run_case(
        self,
        problem: Problem,
        case: Any,
        store: Any,
        solution_path: Path,
        report_as: str | None = None,
    ) -> dict:
        """Run one case. ``report_as``: the id of the regression row the case is part
        of; the supervisor is told that id, and no ``case_start`` is written."""
        from learnai.judge.context import Context
        from learnai.judge.errors import CheckFailure

        limit = case.time_limit_s if case.time_limit_s is not None else problem.time_limit_s
        ctx = Context(store, case)
        status, message, detail = "pass", None, None
        user_file = str(solution_path)
        if self.guard is not None:
            self.guard.install()  # picks up frameworks the solution imported since
            self.guard.take()

        if report_as is None:
            self.emit({"event": "case_start", "id": case.id})
        self.capture.begin()
        self.activity(phase="case", id=report_as or case.id, limit_s=limit)
        started = time.perf_counter()
        try:
            try:
                with soft_time_limit(limit), ctx.active():
                    case.fn(ctx)
            finally:
                ctx.close()
        except CaseTimeout:
            status, message = "timeout", f"time limit exceeded ({limit:g} s)"
        except KeyboardInterrupt:
            raise
        except CheckFailure as failure:
            status, message, detail = "fail", failure.message, failure.detail
        except AssertionError as exc:
            if raised_in(exc, user_file):
                # The learner's own assert fired: that is a crash, not a wrong answer.
                status, message, detail = self.describe_error(exc, user_file, ())
            else:
                status = "fail"
                text = str(exc).strip()
                message = text.splitlines()[0] if text else "an assertion in the test failed"
                rest = "\n".join(text.splitlines()[1:]).strip()
                detail = rest or None
        except BaseException as exc:  # noqa: BLE001 - includes SystemExit from the solution
            also_show = (str(problem.tests_path),)
            status, message, detail = self.describe_error(exc, user_file, also_show)
        duration_ms = max(0.0, time.perf_counter() - started - self.paused_s) * 1000
        self.activity(phase="idle")
        data, total = self.capture.take()
        violations = self.guard.take() if self.guard is not None else []
        if violations and status != "timeout":
            # Also when the solution caught the exception and carried on: the rule of
            # the exercise was broken either way.
            status, message, detail = "fail", violations[0].message, self.guard.rule_text()
        if message is not None:
            message = " ".join(message.split())  # one line
        return self.case_end(
            case.id,
            status,
            duration_ms,
            message,
            detail,
            protocol.truncate_output(data, total),
            ctx.metrics,
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="learnai._worker")
    parser.add_argument("--problem", required=True)
    parser.add_argument("--solution", required=True)
    parser.add_argument("--framework", required=True)
    parser.add_argument("--mode", required=True, choices=["run", "submit"])
    parser.add_argument("--case", default=None)
    parser.add_argument("--no-regression", action="store_true")
    parser.add_argument("--capture-file", required=True)
    args = parser.parse_args(argv)

    worker = Worker(args)
    try:
        return worker.run()
    except KeyboardInterrupt:
        return 130
    except BaseException as exc:  # noqa: BLE001 - never die without an `end` event
        if isinstance(exc, HarnessFailure):
            message, detail = str(exc), None
        else:
            message = f"harness failure: {exception_line(exc)}"
            detail = "".join(traceback.format_exception(exc))
        worker.forward_captured_as_log()
        if not worker.ended:
            worker.end("harness_error", [], 0, [], message=message, detail=detail)
        worker.capture.write_diagnostic(f"learnai.harness: {message}\n")
        return 1


if __name__ == "__main__":
    # os._exit skips interpreter teardown: framework atexit hooks and stray solution
    # threads must not be able to delay or break the exit after `end` is out.
    code = main()
    sys.stdout.flush()
    os._exit(code)

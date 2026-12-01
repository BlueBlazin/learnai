"""Chains: lessons cut from one library file (learnai.chain), their judging, and the CLI.

The fixture chain `tally` (fixtures/chains) has three lessons over a dozen lines of
library. Its lesson directories hold the files `learnai chain build` generates.
"""

from __future__ import annotations

import ast
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from conftest import FIXTURES, REPO_ROOT, run_harness

from learnai import chain as chains
from learnai import cli, scaffold
from learnai import validate as gate
from learnai.scratch import run_scratch

CHAINS = FIXTURES / "chains"
LESSONS = CHAINS / "problems" / "counting"


@pytest.fixture
def plan() -> chains.Plan:
    return chains.Plan(chains.load_chain(CHAINS, "tally"))


@pytest.fixture
def root(tmp_path, monkeypatch) -> Path:
    """A copy of the fixture root that a test may change."""
    copy = tmp_path / "root"
    shutil.copytree(CHAINS, copy)
    (copy / "python").mkdir()
    monkeypatch.setenv("LEARNAI_ROOT", str(copy))
    return copy


@pytest.fixture
def fixture_root(monkeypatch) -> Path:
    monkeypatch.setenv("LEARNAI_ROOT", str(CHAINS))
    return CHAINS


def learnai(capsys, *argv: str) -> tuple[int, str, str]:
    code = cli.main(list(argv))
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def lesson(plan: chains.Plan, name: str) -> chains.Lesson:
    return plan.chain.lesson(name)


def run_module(text: str) -> dict:
    namespace: dict = {"__name__": "tally_under_test"}
    exec(compile(text, "<tally>", "exec"), namespace)  # noqa: S102
    return namespace


def stubs(text: str) -> set[str]:
    outline = chains.Outline(text)
    return {u.name for u in outline.order if u.kind == "function" and chains.is_stub(u.node)}


# -- the manifest ----------------------------------------------------------------------


def test_load_chain_reads_the_manifest(plan):
    chain = plan.chain
    assert (chain.id, chain.module) == ("tally", "tally")
    assert [x.id for x in chain.lessons] == ["tally-count", "tally-total", "tally-mean"]
    assert chain.lessons[1].extends == ("tally",)
    assert plan.errors == []
    assert chains.find_lesson(CHAINS, "counting/tally-mean")[1].index == 2
    assert chains.lesson_dirs(CHAINS, chain)["tally-total"] == LESSONS / "tally-total"


def test_a_bare_class_owns_its_unnamed_members(plan):
    first = lesson(plan, "tally-count")
    assert [u.name for u in plan.units_of(first, "pieces")] == [
        "Tally", "Tally.__init__", "Tally.count", "Tally.summary", "tally",
    ]  # fmt: skip
    assert [u.name for u in plan.units_of(first, "given")] == ["LIMIT"]


def manifest_errors(root: Path, old: str, new: str) -> list[str]:
    path = root / "libraries" / "tally" / "chain.toml"
    path.write_text(path.read_text().replace(old, new))
    return chains.Plan(chains.load_chain(root, "tally")).errors


def test_every_definition_needs_exactly_one_owner(root):
    errors = manifest_errors(root, 'pieces = ["Tally.mean", "mean"]', 'pieces = ["Tally.mean"]')
    assert any("no lesson's `pieces` or `given` names: mean" in e for e in errors)


def test_a_name_owned_twice_or_unknown_is_an_error(root):
    errors = manifest_errors(
        root, 'given = ["EMPTY_MEAN"]', 'given = ["EMPTY_MEAN", "LIMIT", "nope"]'
    )
    assert any("`LIMIT` is owned twice" in e for e in errors)
    assert any("`nope` is not a definition of tally.py" in e for e in errors)


def test_extends_must_name_a_function_of_an_earlier_lesson(root):
    errors = manifest_errors(root, 'extends = ["tally"]', 'extends = ["Tally.total", "LIMIT"]')
    assert any("extends `Tally.total`, which no earlier lesson owns" in e for e in errors)
    assert any("extends `LIMIT`, which is not a function" in e for e in errors)


def test_cutting_refuses_a_broken_manifest(root):
    manifest_errors(root, 'given = ["LIMIT"]', "given = []")
    chain = chains.load_chain(root, "tally")
    with pytest.raises(chains.ChainError, match="LIMIT"):
        chains.Plan(chain).reference_text(chain.lessons[0])


# -- reference and starter --------------------------------------------------------------


def test_reference_drops_later_lessons_their_banners_and_unused_imports(plan):
    text = plan.reference_text(lesson(plan, "tally-count"))
    module = run_module(text)
    assert module["tally"](1, 2).count() == 2
    assert not hasattr(module["Tally"], "total") and "mean" not in module
    assert "import math" not in text  # nothing of lesson 1 uses it
    assert "# ---- tally-total ----" not in text and "# ---- tally-mean ----" not in text
    assert "# ---- tally-count (given) ----" in text
    assert "values = values[0]" in text  # what a later lesson extends is the final version
    assert text.endswith("return Tally(values)\n")


def test_the_last_reference_is_the_library(plan):
    assert plan.reference_text(plan.chain.lessons[-1]) == plan.chain.source()


def test_starter_stubs_the_pieces_and_what_the_lesson_extends(plan):
    text = plan.starter_text(lesson(plan, "tally-total"))
    assert stubs(text) == {"Tally.total", "tally"}
    assert '"""The sum of the values, exactly rounded."""' in text  # docstrings stay
    assert "fsum" not in text and "import math" not in text
    module = run_module(text)
    assert module["Tally"]([1, 2]).count() == 2  # the earlier lesson is complete
    with pytest.raises(NotImplementedError):
        module["tally"](1)
    assert chains.starter_leaks(plan, lesson(plan, "tally-total"), text) == []


def test_starter_keeps_given_definitions_and_attached_comments(plan):
    text = plan.starter_text(lesson(plan, "tally-mean"))
    assert "EMPTY_MEAN = 0.0" in text
    assert "# The one place that divides.\ndef mean(values):" in text
    assert stubs(text) == {"Tally.mean", "mean"}
    first = plan.starter_text(lesson(plan, "tally-count"))
    assert "LIMIT = 1000" in first
    assert stubs(first) == {"Tally.__init__", "Tally.count", "Tally.summary", "tally"}


def test_starter_leaks_reports_a_body_that_is_not_a_stub(plan):
    second = lesson(plan, "tally-total")
    assert chains.starter_leaks(plan, second, plan.reference_text(second)) == [
        "Tally.total",
        "tally",
    ]


# -- hand-off lines ----------------------------------------------------------------------


def test_a_hand_off_line_is_a_stub_line_before_its_lesson(plan):
    first, second, third = plan.chain.lessons
    line = 'return f"{text} (mean {self.mean()})"  # tally-mean'
    stub = "            raise NotImplementedError  # tally-mean\n"
    for item in (first, second):
        text = plan.reference_text(item)
        assert stub in text and line not in text
        module = run_module(text)
        assert module["tally"](1, 2).summary() == "1 2"  # the path of the earlier lessons
        with pytest.raises(NotImplementedError):
            module["tally"](1, 2).summary(mean=True)
    assert stub in plan.starter_text(second)
    assert line in plan.reference_text(third) and stub not in plan.reference_text(third)


def test_a_lesson_id_on_a_compound_header_is_left_alone(plan):
    header = "    if len(values) == 1 and isinstance(values[0], (list, tuple)):  # tally-total\n"
    for item in plan.chain.lessons:
        assert header in plan.reference_text(item)
    marks = {(m.function, m.lesson, m.simple) for m in plan.hand_offs}
    assert marks == {("Tally.summary", "tally-mean", True), ("tally", "tally-total", False)}


def test_starter_keeps_a_function_extended_only_in_hand_off_lines(plan):
    second, third = plan.chain.lessons[1:]
    assert plan.handed(third) == ["Tally.summary"] and plan.handed(second) == []
    assert plan.stubbed(third) == ["Tally.mean", "mean"]  # `Tally.summary` is not stubbed
    assert plan.stubbed(second) == ["Tally.total", "tally"]  # no hand-off line: stubbed whole
    starter = plan.starter_text(third)
    before = chains.Outline(plan.reference_text(second)).name_lines("Tally.summary")
    assert chains.Outline(starter).name_lines("Tally.summary") == before
    assert '        text = " ".join(map(str, self.values))\n' in starter
    assert "            raise NotImplementedError  # tally-mean\n" in starter
    assert stubs(starter) == {"Tally.mean", "mean"}
    assert chains.starter_leaks(plan, third, starter) == []
    # The reference gives the hand-off line away; so does a starter that stubs nothing.
    assert chains.starter_leaks(plan, third, plan.reference_text(third)) == [
        "Tally.mean", "mean", "Tally.summary",
    ]  # fmt: skip


def test_hand_offs_cover_multi_line_and_one_line_statements():
    text = (
        "def f(x):\n"
        "    if x: return g(x)  # two\n"
        "    if x < 0:\n"
        "        raise ValueError(\n"
        "            'bad'\n"
        "        )  # two\n"
        "    value = h(\n        x,\n    )  # two\n"
        "    note = '# two'\n"
        "    # two\n"
        "    return value  # one\n"
    )
    out = chains.stub_hand_offs(text, {"two"})
    assert out == (
        "def f(x):\n"
        "    if x: raise NotImplementedError  # two\n"
        "    if x < 0:\n"
        "        raise NotImplementedError  # two\n"
        "    raise NotImplementedError  # two\n"
        "    note = '# two'\n"
        "    # two\n"
        "    return value  # one\n"
    )
    assert chains.stub_hand_offs(text, {"two"}, within={"g"}) == text
    assert chains.stub_hand_offs("x = 1  # two\n", {"two"}) == "x = 1  # two\n"  # not in a function


def test_a_hand_off_needs_the_function_under_extends(root):
    errors = manifest_errors(root, 'extends = ["Tally.summary"]', "extends = []")
    (error,) = errors
    assert error == (
        "`Tally.summary` hands off to tally-mean (line 27), so lesson tally-mean must list it "
        "under `extends`"
    )


def test_adopt_replaces_a_handed_function_and_seed_leaves_the_learners(plan):
    second, third = plan.chain.lessons[1:]
    mine = plan.reference_text(second).replace(
        "raise NotImplementedError  # tally-mean", 'raise NotImplementedError("later")'
    )
    seeded = chains.seed(plan, third, mine).text
    assert 'raise NotImplementedError("later")' in seeded  # the learner changes their own
    adopted = chains.adopt(plan, third, seeded)
    assert "Tally.summary" in adopted.extra["replaced"]
    assert run_module(adopted.text)["tally"](1.0, 3.0).summary(mean=True) == "1.0 3.0 (mean 2.0)"


def test_a_piece_that_is_an_assignment_is_left_out_of_the_starter(root):
    manifest_errors(
        root, 'pieces = ["Tally.mean", "mean"]', 'pieces = ["Tally.mean", "mean", "EMPTY_MEAN"]'
    )
    errors = manifest_errors(root, 'given = ["EMPTY_MEAN"]', "given = []")
    assert errors == []
    plan = chains.Plan(chains.load_chain(root, "tally"))
    last = plan.chain.lessons[-1]
    assert plan.left_out(last) == ["EMPTY_MEAN"]
    assert "EMPTY_MEAN =" not in plan.starter_text(last)
    assert "EMPTY_MEAN = 0.0" in plan.reference_text(last)


def test_generated_files_pass_ruff(plan, tmp_path):
    for item in plan.chain.lessons:
        for kind, text in (
            ("reference", plan.reference_text(item)),
            ("starter", plan.starter_text(item)),
        ):
            path = tmp_path / item.id / kind / "python.py"
            path.parent.mkdir(parents=True)
            path.write_text(text)
    shutil.copy(REPO_ROOT / "problems" / "ruff.toml", tmp_path / "ruff.toml")
    run = subprocess.run(
        [sys.executable, "-m", "ruff", "check", "--no-cache", str(tmp_path)],
        capture_output=True, text=True, check=False,
    )  # fmt: skip
    assert run.returncode == 0, run.stdout


# -- build -----------------------------------------------------------------------------


def test_the_committed_fixture_files_are_in_sync():
    files, absent = chains.build(CHAINS, chains.load_chain(CHAINS, "tally"), check=True)
    assert len(files) == 6 and absent == []
    assert {f.status for f in files} == {"unchanged"}


def test_build_writes_and_check_reports_stale_and_missing(root):
    chain = chains.load_chain(root, "tally")
    stale = root / "problems" / "counting" / "tally-total" / "starter" / "python.py"
    stale.write_text(stale.read_text() + "# edited by hand\n")
    missing = root / "problems" / "counting" / "tally-mean" / "reference" / "python.py"
    missing.unlink()
    files, _ = chains.build(root, chain, check=True)
    assert {f.path: f.status for f in files if f.status != "unchanged"} == {
        stale: "stale", missing: "missing",
    }  # fmt: skip
    assert "edited by hand" in stale.read_text() and not missing.exists()  # check writes nothing
    files, _ = chains.build(root, chain)
    assert sorted(f.status for f in files if f.status != "unchanged") == ["written", "written"]
    assert {f.status for f in chains.build(root, chain, check=True)[0]} == {"unchanged"}


def test_build_out_writes_every_lesson_and_names_lessons_without_a_directory(root, tmp_path):
    shutil.rmtree(root / "problems" / "counting" / "tally-mean")
    chain = chains.load_chain(root, "tally")
    assert chains.build(root, chain, check=True)[1] == ["tally-mean"]
    files, absent = chains.build(root, chain, out=tmp_path / "out")
    assert absent == [] and len(files) == 6
    assert (tmp_path / "out" / "tally-mean" / "starter" / "python.py").is_file()


def test_cli_build_check_json_and_exit_codes(capsys, root):
    code, out, _ = learnai(capsys, "chain", "build", "--check", "--json")
    document = json.loads(out)
    assert code == 0 and document["ok"] and document["check"] is True
    (entry,) = document["chains"]
    assert entry["chain"] == "tally" and len(entry["files"]) == 6
    assert entry["files"][0].keys() == {"lesson", "kind", "path", "status"}
    path = root / "problems" / "counting" / "tally-count" / "starter" / "python.py"
    path.write_text("x = 1\n")
    code, out, _ = learnai(capsys, "chain", "build", "tally", "--check", "--json")
    document = json.loads(out)
    assert code == 1 and not document["ok"]
    assert [f["status"] for f in document["chains"][0]["files"]].count("stale") == 1
    code, out, _ = learnai(capsys, "chain", "build", "tally")
    assert code == 0 and f"written   {path}" in out
    code, out, err = learnai(capsys, "chain", "build", "nope", "--json")
    assert code == 2 and json.loads(out)["ok"] is False and "no chain 'nope'" in err


def test_cli_show_json(capsys, fixture_root):
    code, out, _ = learnai(capsys, "chain", "show", "tally", "--json")
    document = json.loads(out)
    assert code == 0 and document["ok"] and document["module"] == "tally"
    assert document["library"] == str(CHAINS / "libraries" / "tally" / "tally.py")
    second = document["lessons"][1]
    assert second["id"] == "tally-total" and second["previous"] == "tally-count"
    assert second["problem_dir"] == str(LESSONS / "tally-total")
    assert second["pieces"] == ["Tally.total"] and second["extends"] == ["tally"]


# -- seed ------------------------------------------------------------------------------

LEARNER_COUNT = '''"""My tally."""

LIMIT = 10  # mine


class Tally:
    def __init__(self, values=()):
        self.values = [*values]

    def count(self):
        n = 0
        for _ in self.values:
            n += 1
        return n  # my own loop


def tally(*values):
    return Tally(values)


def helper():
    return "mine"
'''


def test_seed_without_a_base_is_the_starter(plan):
    result = chains.seed(plan, lesson(plan, "tally-total"), None)
    assert result.text == plan.starter_text(lesson(plan, "tally-total"))
    assert result.extra == {"base": False, "parsed": True, "added": []}


def test_seed_puts_method_stubs_at_the_end_of_an_existing_class(plan):
    result = chains.seed(plan, lesson(plan, "tally-total"), LEARNER_COUNT)
    assert result.extra["added"] == ["Tally.total"] and result.extra["parsed"]
    text = result.text
    assert "return n  # my own loop\n\n    # ---- tally-total ----\n\n    def total(self):" in text
    assert text.count("# ---- tally-total ----") == 1
    assert text.index("def total(self)") < text.index("def tally(")
    assert stubs(text) == {"Tally.total"}
    # A name the base defines is left alone, also one this lesson extends.
    assert "def tally(*values):\n    return Tally(values)\n" in text
    assert "LIMIT = 10  # mine" in text and 'return "mine"' in text
    assert run_module(text)["tally"](1, 2).count() == 2


def test_seed_puts_functions_and_given_names_where_the_starter_has_them(plan):
    base = chains.adopt(plan, lesson(plan, "tally-total"), LEARNER_COUNT).text
    result = chains.seed(plan, lesson(plan, "tally-mean"), base)
    assert result.extra["added"] == ["Tally.summary", "Tally.mean", "EMPTY_MEAN", "mean"]
    text = result.text
    # `summary` goes after `count`, as in the starter, which has no comment line for
    # this lesson there: one is written. `mean` and the module-level names come with
    # the starter's own comment lines, blank lines included.
    assert text.count("# ---- tally-mean ----") == 3
    assert "my own loop\n\n    # ---- tally-mean ----\n\n    def summary(self, mean=False):" in text
    assert text.index("def summary(") < text.index("def total(") < text.index("def mean(self)")
    assert "\n\n    # ---- tally-mean ----\n\n    def mean(self):" in text
    assert "\n\n\n# ---- tally-mean ----\n\nEMPTY_MEAN = 0.0\n\n\n# The one place" in text
    assert text.rstrip().endswith("def mean(values):\n"
                                  '    """The mean of a list; ``EMPTY_MEAN`` for an empty one."""\n'
                                  "    raise NotImplementedError")  # fmt: skip
    assert text.index('return "mine"') < text.index("EMPTY_MEAN = 0.0") < text.index("\ndef mean(")
    assert stubs(text) == {"Tally.mean", "mean"}
    again = chains.seed(plan, lesson(plan, "tally-mean"), text)
    assert again.text == text and again.extra["added"] == []


def without_imports(text: str) -> list[str]:
    return [line for line in text.splitlines() if not line.startswith(("import ", "from "))]


def seeded_from_reference(plan: chains.Plan, item: chains.Lesson) -> str:
    """The seed of a lesson from the previous lesson's reference, with the functions
    that the starter holds as stubs reduced to stubs (a seed leaves what a lesson
    extends as the base has it)."""
    previous = plan.chain.lessons[item.index - 1]
    seeded = chains.seed(plan, item, plan.reference_text(previous)).text
    return chains.stub_units(seeded, plan.stubbed(item))[0]


def test_a_seed_from_the_previous_reference_is_laid_out_as_the_starter(plan):
    for item in plan.chain.lessons[1:]:
        seeded = seeded_from_reference(plan, item)
        assert without_imports(seeded) == without_imports(plan.starter_text(item)), item.id


def test_seed_goes_after_the_learners_helpers_and_before_a_section_that_follows(root):
    """A new definition goes after the nearest earlier one that the base has and after
    the learner's own code behind that one, never past a definition the starter puts
    after it or under a comment block at the end of the file."""
    path = root / "libraries" / "tally" / "tally.py"
    path.write_text(path.read_text() + "\n\n# ---- the end ----\n")
    plan = chains.Plan(chains.load_chain(root, "tally"))
    first, last = plan.chain.lessons[0], plan.chain.lessons[-1]
    base = plan.reference_text(first)
    assert base.rstrip().endswith("# ---- the end ----")
    base = base.replace("\n\nclass Tally:", "\n\ndef mine():\n    return LIMIT\n\n\nclass Tally:")
    base = base.replace("\n# ---- tally-count ----\n\n\ndef tally", "\ndef tally")
    base += "\n\ndef also_mine():\n    return 2\n"
    text = chains.seed(plan, last, base).text
    order = ["def mine()", "class Tally:", "def count(", "def mean(self)", "def tally(", "the end"]
    order += ["def also_mine()", "# ---- tally-mean ----\n\nEMPTY_MEAN", "\ndef mean(values)"]
    places = [text.index(part) for part in order]
    assert places == sorted(places), text
    assert text.count("# ---- the end ----") == 1
    ast.parse(text)
    # With a comment block at the end and nothing of the learner's after the last
    # definition, the new ones go above the block, where the starter has them.
    base = plan.reference_text(plan.chain.lessons[1])
    text = chains.seed(plan, last, base).text
    assert text.index("EMPTY_MEAN = 0.0") < text.index("def mean(values)") < text.index("the end")
    assert without_imports(chains.stub_units(text, plan.stubbed(last))[0]) == without_imports(
        plan.starter_text(last)
    )


def test_seed_marks_given_code_where_the_starter_has_no_comment_line(root):
    path = root / "libraries" / "tally" / "tally.py"
    library = path.read_text()
    assert library.count("# ---- tally-mean ----\n\nEMPTY_MEAN") == 1
    path.write_text(library.replace("# ---- tally-mean ----\n\nEMPTY_MEAN", "EMPTY_MEAN"))
    plan = chains.Plan(chains.load_chain(root, "tally"))
    last = plan.chain.lessons[-1]
    text = chains.seed(plan, last, plan.reference_text(plan.chain.lessons[1])).text
    assert "\n\n\n# ---- tally-mean (given) ----\n\n\nEMPTY_MEAN = 0.0\n" in text
    assert "EMPTY_MEAN = 0.0\n\n\n# ---- tally-mean ----\n\n\n# The one place that" in text
    assert text.count("(given) ----") == 2  # that one, and the library's own for LIMIT
    # The stub in the class is under the starter's own comment line, written once.
    assert text.count("    # ---- tally-mean ----\n\n    def mean(self):") == 1
    assert chains.seed(plan, last, text).text == text


def test_seed_adds_the_whole_class_when_the_base_has_none(plan):
    base = '"""No class here."""\n\n\ndef tally(*values):\n    return list(values)\n'
    result = chains.seed(plan, lesson(plan, "tally-total"), base)
    assert result.extra["added"] == ["Tally"]
    assert any("no class `Tally`" in note for note in result.notes)
    text = result.text
    assert text.index("def tally(") < text.index("class Tally:")
    # The class comes from the lesson's starter: earlier lessons complete, this one a stub.
    assert stubs(text) == {"Tally.total"}
    assert run_module(text)["Tally"]([1]).count() == 1


def test_seed_adds_a_missing_import_that_a_given_definition_needs(root):
    path = root / "libraries" / "tally" / "tally.py"
    path.write_text(
        path.read_text().replace("EMPTY_MEAN = 0.0", "EMPTY_MEAN = math.floor(0.5) * 1.0")
    )
    plan = chains.Plan(chains.load_chain(root, "tally"))
    base = '"""Mine."""\n\nimport sys\n\n\nclass Tally:\n    def total(self):\n        return sum(self.values)\n'
    text = chains.seed(plan, plan.chain.lessons[-1], base).text
    assert '"""Mine."""\n\nimport sys\nimport math\n' in text
    ast.parse(text)


def test_seed_adds_no_import_that_only_the_starters_own_version_of_a_function_needs(plan):
    """The starter imports `math` for `Tally.total`. A learner who wrote `total` without
    it gets no unused import; adopting a piece that needs it adds it."""
    base = '"""Mine."""\n\nimport sys\n\n\nclass Tally:\n    def total(self):\n        return sum(self.values)\n'
    last = plan.chain.lessons[-1]
    assert "import math" in plan.starter_text(last)
    text = chains.seed(plan, last, base).text
    assert "import math" not in text and "def mean(" in text
    ast.parse(text)
    adopted = chains.adopt(plan, last, text).text
    assert '"""Mine."""\n\nimport sys\nimport math\n' in adopted and "math.fsum(values)" in adopted


def test_seed_appends_the_stubs_as_text_when_the_base_does_not_parse(plan):
    base = "class Tally:\n    def count(self):\n        return len(self.values\n"
    result = chains.seed(plan, lesson(plan, "tally-total"), base)
    assert result.extra["parsed"] is False
    assert any("does not parse" in note and "not merged" in note for note in result.notes)
    assert result.text.startswith(base)
    tail = result.text[len(base) :]
    assert "# tally-total: the stubs below were not merged into this file, because it does" in tail
    assert "class Tally:\n\n    def total(self):" in tail and "def tally(*values):" in tail
    assert stubs(tail) == {"Tally.total", "tally"}  # the appended part is valid on its own


def test_cli_seed_json_and_text(capsys, fixture_root, tmp_path):
    base = tmp_path / "base.py"
    base.write_text(LEARNER_COUNT)
    code, out, _ = learnai(capsys, "chain", "seed", "tally-total", "--base", str(base), "--json")
    document = json.loads(out)
    assert code == 0
    assert document.keys() == {
        "ok", "command", "chain", "lesson", "text", "base", "parsed", "added", "notes",
    }  # fmt: skip
    assert (document["command"], document["chain"], document["lesson"]) == (
        "seed",
        "tally",
        "tally-total",
    )
    assert document["added"] == ["Tally.total"] and document["notes"] == []
    code, out, _ = learnai(capsys, "chain", "seed", "tally-total")
    assert code == 0 and out == (LESSONS / "tally-total" / "starter" / "python.py").read_text()
    code, out, err = learnai(capsys, "chain", "seed", "no-such-lesson", "--json")
    assert code == 2 and json.loads(out) == {
        "ok": False, "command": "seed", "error": json.loads(out)["error"],
    }  # fmt: skip
    assert "no-such-lesson" in err
    code, out, _ = learnai(
        capsys, "chain", "seed", "tally-total", "--base", str(tmp_path / "x"), "--json"
    )
    assert code == 2 and "cannot read the file" in json.loads(out)["error"]


# -- adopt and blank -------------------------------------------------------------------


def test_adopt_replaces_the_pieces_and_inserts_what_is_missing(plan):
    result = chains.adopt(plan, lesson(plan, "tally-total"), LEARNER_COUNT)
    assert result.extra == {"replaced": ["tally"], "inserted": ["Tally.total"]}
    text = result.text
    assert "return math.fsum(self.values)" in text and "values = values[0]" in text
    assert '"""My tally."""\n\nimport math\n' in text  # the import the reference needs
    # Everything else is the learner's.
    assert "return n  # my own loop" in text and "LIMIT = 10  # mine" in text
    assert 'def helper():\n    return "mine"\n' in text
    module = run_module(text)
    assert module["tally"]([1.5, 2.5]).total() == 4.0
    assert chains.adopt(plan, lesson(plan, "tally-total"), text).text == text


def test_adopt_of_a_class_piece_replaces_its_members_in_place(plan):
    result = chains.adopt(plan, lesson(plan, "tally-count"), LEARNER_COUNT)
    assert result.extra["replaced"] == ["Tally.__init__", "Tally.count", "tally"]
    # LIMIT is given: there already, so left alone.
    assert result.extra["inserted"] == ["Tally.summary"]
    assert "LIMIT = 10  # mine" in result.text and "my own loop" not in result.text
    assert '"""Keep a copy of ``values``."""' in result.text


def test_adopt_keeps_the_learners_indentation(plan):
    base = "class Tally:\n  def count(self):\n    return 0\n\n  def total(self):\n    return 0\n"
    text = chains.adopt(plan, lesson(plan, "tally-total"), base).text
    assert '  def total(self):\n      """The sum' in text
    assert run_module(text + "\n\nt = Tally(); t.values = [1.0]; x = t.total()\n")["x"] == 1.0


def test_merging_follows_tab_indentation(plan):
    base = "class Tally:\n\tdef count(self):\n\t\treturn 0\n\n\ndef tally(*values):\n\treturn Tally()\n"
    seeded = chains.seed(plan, lesson(plan, "tally-total"), base)
    assert seeded.extra["parsed"] and "\tdef total(self):\n" in seeded.text
    adopted = chains.adopt(plan, lesson(plan, "tally-total"), seeded.text).text
    assert '\tdef total(self):\n\t    """The sum' in adopted
    blanked = chains.blank(plan, lesson(plan, "tally-count"), base).text
    assert "\tdef count(self):\n\t\traise NotImplementedError\n" in blanked
    for text in (seeded.text, adopted, blanked):
        ast.parse(text)


def test_adopt_refuses_a_file_that_does_not_parse(plan):
    with pytest.raises(chains.ChainError, match="does not parse"):
        chains.adopt(plan, lesson(plan, "tally-total"), "def f(:\n")


def test_blank_stubs_the_pieces_and_keeps_the_learners_signatures(plan):
    learner = LEARNER_COUNT.replace("def count(self):", 'def count(self):\n        """Mine."""')
    result = chains.blank(plan, lesson(plan, "tally-count"), learner)
    assert result.extra == {
        "blanked": ["Tally.__init__", "Tally.count", "tally"],
        "inserted": ["Tally.summary"],
        "skipped": [],
    }
    text = result.text
    assert stubs(text) == {"Tally.__init__", "Tally.count", "Tally.summary", "tally"}
    assert 'def count(self):\n        """Mine."""\n        raise NotImplementedError' in text
    assert "my own loop" not in text and 'return "mine"' in text and "LIMIT = 10  # mine" in text


def test_blank_leaves_what_a_lesson_extends_and_inserts_a_missing_piece(plan):
    result = chains.blank(plan, lesson(plan, "tally-total"), LEARNER_COUNT)
    assert result.extra == {"blanked": [], "inserted": ["Tally.total"], "skipped": []}
    assert stubs(result.text) == {"Tally.total"}
    assert "def tally(*values):\n    return Tally(values)\n" in result.text


def test_blank_then_adopt_gives_the_reference_back(plan):
    for item in plan.chain.lessons:
        reference = plan.reference_text(item)
        blanked = chains.blank(plan, item, reference).text
        assert blanked != reference
        assert chains.adopt(plan, item, blanked).text == reference


def test_seed_then_adopt_behaves_as_the_reference(plan):
    first, second, third = plan.chain.lessons
    text = plan.reference_text(first)
    for item in (second, third):
        text = chains.adopt(plan, item, chains.seed(plan, item, text).text).text
    module = run_module(text)
    assert module["tally"]([1.0, 2.0, 6.0]).mean() == 3.0 and module["mean"]([]) == 0.0


def test_cli_adopt_and_blank(capsys, fixture_root, tmp_path, monkeypatch):
    path = tmp_path / "mine.py"
    path.write_text(LEARNER_COUNT)
    code, out, _ = learnai(capsys, "chain", "adopt", "tally-total", str(path), "--json")
    document = json.loads(out)
    assert code == 0 and document["command"] == "adopt"
    assert document["replaced"] == ["tally"] and document["inserted"] == ["Tally.total"]
    code, out, _ = learnai(capsys, "chain", "blank", "tally-count", str(path), "--json")
    document = json.loads(out)
    assert code == 0 and document["blanked"] == ["Tally.__init__", "Tally.count", "tally"]
    assert document.keys() == {
        "ok", "command", "chain", "lesson", "text", "blanked", "inserted", "skipped", "notes",
    }  # fmt: skip
    code, out, _ = learnai(capsys, "chain", "blank", "tally-count", str(path))
    assert code == 0 and out == document["text"]
    path.write_text("def f(:\n")
    code, out, err = learnai(capsys, "chain", "adopt", "tally-total", str(path), "--json")
    assert code == 1 and "does not parse" in json.loads(out)["error"] and "does not parse" in err


def test_cli_reads_the_file_from_stdin(fixture_root):
    run = subprocess.run(
        [sys.executable, "-m", "learnai.cli", "chain", "blank", "tally-count", "-", "--json"],
        input=LEARNER_COUNT, capture_output=True, text=True, check=False,
    )  # fmt: skip
    assert run.returncode == 0 and json.loads(run.stdout)["blanked"][0] == "Tally.__init__"


# -- overlay mutants -------------------------------------------------------------------


def test_overlay_replaces_methods_and_functions_by_name(plan):
    reference = plan.reference_text(lesson(plan, "tally-total"))
    mutant = (LESSONS / "tally-total" / "mutants" / "total_skips_first.py").read_text()
    text = chains.overlay(reference, mutant)
    assert text.startswith("# BUG: total leaves out the first value.\n")
    module = run_module(text)
    assert module["tally"](1.0, 2.0).total() == 2.0 and module["tally"](1.0, 2.0).count() == 2
    assert text.count("def total(") == 1 and '"""The sum of the values' not in text


def test_overlay_inserts_new_names_and_adds_imports(plan):
    reference = plan.reference_text(lesson(plan, "tally-count"))
    mutant = (
        "# BUG: counts with a helper that is off by one.\n# PLATFORM: none\nimport os\n\n\n"
        "def _n(values):\n    return len(values) + bool(os.sep)\n\n\n"
        "class Tally:\n    def count(self):\n        return _n(self.values)\n\n"
        "    def extra(self):\n        return 1\n\n\nclass Other:\n    pass\n"
    )
    text = chains.overlay(reference, mutant)
    assert text.splitlines()[:2] == [
        "# BUG: counts with a helper that is off by one.",
        "# PLATFORM: none",
    ]
    module = run_module(text)
    assert (
        module["tally"](1, 2).count() == 3 and module["Tally"]().extra() == 1 and "Other" in module
    )


def test_overlay_refuses_statements_that_define_nothing(plan):
    reference = plan.reference_text(lesson(plan, "tally-count"))
    with pytest.raises(chains.ChainError, match="line 2 is not a definition"):
        chains.overlay(reference, "# BUG: prints.\nprint('hello')\n", "mutants/prints.py")
    with pytest.raises(chains.ChainError, match="does not parse"):
        chains.overlay(reference, "# BUG: broken.\ndef f(:\n")


def test_cli_submit_mutant_applies_the_overlay(capsys, fixture_root):
    code, out, _ = learnai(
        capsys, "submit", "tally-total", "--mutant", "ignores_list_form", "--events"
    )
    assert code == 1
    events = [e for e in map(cli.protocol.decode, out.splitlines()) if e]
    statuses = {e["id"]: e["status"] for e in events if e["event"] == "case_end"}
    assert statuses == {"three": "pass", "one_list": "fail", "regression:tally-count": "pass"}
    code, out, _ = learnai(
        capsys, "submit", "tally-total", "--mutant", "ignores_list_form", "--no-regression"
    )
    assert code == 1 and "regression" not in out and "Wrong answer  1/2 passed" in out


# -- regression ------------------------------------------------------------------------


def reference(name: str) -> Path:
    return LESSONS / name / "reference" / "python.py"


def test_submit_lists_and_runs_a_row_per_earlier_lesson():
    run = run_harness(LESSONS / "tally-mean", reference("tally-mean"))
    assert run.start["chain"] == "tally"
    assert run.start["cases"][2:] == [
        {"id": "regression:tally-count", "name": "earlier lesson: Count", "public": False,
         "regression": "tally-count"},
        {"id": "regression:tally-total", "name": "earlier lesson: Total", "public": False,
         "regression": "tally-total"},
    ]  # fmt: skip
    assert [e["id"] for e in run.of("case_start")] == [e["id"] for e in run.of("case_end")] == [
        "three", "nothing", "regression:tally-count", "regression:tally-total",
    ]  # fmt: skip
    row = run.case("regression:tally-total")
    assert row["status"] == "pass" and row["message"] is None
    assert row["regression"] == {"lesson": "tally-total", "total": 2, "passed": 2}
    assert (run.end["status"], run.end["passed"], run.end["total"]) == ("accepted", 4, 4)


def test_the_first_lesson_has_no_rows():
    run = run_harness(LESSONS / "tally-count", reference("tally-count"))
    assert [c["id"] for c in run.start["cases"]] == ["three", "none"]
    assert run.end["status"] == "accepted"


def test_no_rows_in_run_mode_with_a_case_or_with_the_flag():
    lesson_dir = LESSONS / "tally-mean"
    for kwargs in ({"mode": "run"}, {"case": "three"}, {"extra": ["--no-regression"]}):
        run = run_harness(lesson_dir, reference("tally-mean"), **kwargs)
        assert not [c for c in run.start["cases"] if "regression" in c], kwargs
        assert run.end["status"] == "accepted" and run.returncode == 0


def test_a_broken_earlier_lesson_fails_its_row_and_the_verdict(tmp_path):
    solution = tmp_path / "python.py"
    text = reference("tally-mean").read_text()
    solution.write_text(text.replace("return len(self.values)", "return len(self.values) + 1"))
    run = run_harness(LESSONS / "tally-mean", solution)
    assert run.statuses == {
        "three": "pass", "nothing": "pass",
        "regression:tally-count": "fail", "regression:tally-total": "fail",
    }  # fmt: skip
    row = run.case("regression:tally-count")
    assert row["message"] == "counts three values: count: got 4, expected 3"
    assert "expected" in row["detail"] and "got" in row["detail"]
    assert row["regression"] == {
        "lesson": "tally-count", "total": 2, "passed": 0,
        "failed_case": {"id": "three", "name": "counts three values"},
    }  # fmt: skip
    # tally-total passes its first case and fails the second: it stops there.
    assert run.case("regression:tally-total")["regression"]["passed"] == 1
    assert (run.end["status"], run.end["passed"], run.end["total"]) == ("wrong_answer", 2, 4)


def test_a_crash_in_an_earlier_lesson_is_a_runtime_error_with_the_traceback(tmp_path):
    solution = tmp_path / "python.py"
    text = reference("tally-total").read_text()
    solution.write_text(text.replace("return len(self.values)", "return len(self.valeus)"))
    run = run_harness(LESSONS / "tally-total", solution)
    row = run.case("regression:tally-count")
    assert row["status"] == "error" and row["message"].startswith(
        "counts three values: AttributeError"
    )
    assert 'File "python.py"' in row["detail"]
    assert run.end["status"] == "runtime_error"


def test_a_missing_entry_name_of_an_earlier_lesson_fails_its_row(root):
    toml = root / "problems" / "counting" / "tally-count" / "problem.toml"
    toml.write_text(
        toml.read_text().replace('entry = ["Tally", "tally"]', 'entry = ["Tally", "legacy"]')
    )
    lessons = root / "problems" / "counting"
    run = run_harness(lessons / "tally-total", lessons / "tally-total" / "reference" / "python.py")
    row = run.case("regression:tally-count")
    assert row["status"] == "fail" and "no longer defines `legacy`" in row["message"]
    assert run.end["status"] == "wrong_answer"


def test_an_earlier_lesson_is_judged_with_its_own_time_limit(tmp_path):
    solution = tmp_path / "python.py"
    text = reference("tally-total").read_text()
    solution.write_text(
        text.replace("        return len(self.values)", "        while True:\n            pass")
    )
    run = run_harness(LESSONS / "tally-total", solution)
    row = run.case("regression:tally-count")
    assert row["status"] == "timeout" and "time limit exceeded (2 s)" in row["message"]
    assert run.end["status"] == "time_limit"


def test_an_import_error_skips_the_rows():
    run = run_harness(LESSONS / "tally-mean", FIXTURES / "solutions" / "syntax_error.py")
    assert run.end["status"] == "import_error" and run.end["total"] == 4
    row = run.case("regression:tally-count")
    assert row["status"] == "skipped" and row["skip"] == {"kind": "aborted"}


def test_an_earlier_lesson_without_a_directory_is_left_out_with_a_log_line(root):
    shutil.rmtree(root / "problems" / "counting" / "tally-count")
    lessons = root / "problems" / "counting"
    run = run_harness(lessons / "tally-mean", lessons / "tally-mean" / "reference" / "python.py")
    assert [c["id"] for c in run.start["cases"]][2:] == ["regression:tally-total"]
    assert "lesson 'tally-count' of chain 'tally' has no problem directory" in run.stderr
    assert run.end["status"] == "accepted"


def test_forbidden_source_of_a_chain_lesson_fails_every_case_and_row(tmp_path):
    solution = tmp_path / "python.py"
    solution.write_text("import statistics\n" + reference("tally-mean").read_text())
    run = run_harness(LESSONS / "tally-mean", solution)
    assert set(run.statuses.values()) == {"fail"} and len(run.statuses) == 4
    assert (
        "`statistics` is not allowed in this problem"
        in run.case("regression:tally-count")["message"]
    )


def test_an_earlier_lessons_own_forbidden_list_applies_to_its_row(root):
    toml = root / "problems" / "counting" / "tally-count" / "problem.toml"
    toml.write_text(toml.read_text() + 'forbidden = ["builtins.len"]\n')
    lessons = root / "problems" / "counting"
    run = run_harness(lessons / "tally-total", lessons / "tally-total" / "reference" / "python.py")
    assert run.statuses["three"] == "pass" and run.statuses["one_list"] == "pass"
    row = run.case("regression:tally-count")
    assert row["status"] == "fail" and "`builtins.len` is not allowed" in row["message"]


def test_the_solution_is_importable_under_the_chains_name(root):
    tests = root / "problems" / "counting" / "tally-count" / "tests.py"
    tests.write_text(
        tests.read_text()
        + '\n\n@case("importable as tally")\ndef by_name(ctx):\n    import tally\n\n'
        "    assert tally is ctx.solution\n"
    )
    lesson_dir = root / "problems" / "counting" / "tally-count"
    run = run_harness(lesson_dir, lesson_dir / "reference" / "python.py")
    assert run.statuses["by_name"] == "pass"


def test_the_terminal_output_groups_the_rows(capsys, fixture_root):
    code, out, _ = learnai(capsys, "submit", "tally-mean", "--reference")
    assert code == 0
    lines = out.splitlines()
    heading = lines.index("  Earlier lessons of the chain")
    assert (
        "regression:tally-count" in lines[heading + 1]
        and "earlier lesson: Count" in lines[heading + 1]
    )
    assert lines[-1].startswith("Accepted  4/4 passed")


# -- provided libraries ----------------------------------------------------------------


def test_a_provided_library_is_importable_by_the_solution_and_the_tests():
    lesson_dir = LESSONS / "uses-tally"
    run = run_harness(lesson_dir, lesson_dir / "reference" / "python.py")
    assert run.end["status"] == "accepted" and "chain" not in run.start


def test_a_forbidden_call_inside_a_provided_library_is_not_the_solutions():
    lesson_dir = LESSONS / "uses-tally"
    # The reference calls tally's total, which calls math.fsum: allowed.
    assert run_harness(lesson_dir, lesson_dir / "reference" / "python.py").statuses == {
        "three": "pass", "one": "pass",
    }  # fmt: skip
    run = run_harness(lesson_dir, lesson_dir / "mutants" / "calls_fsum.py")
    assert set(run.statuses.values()) == {"fail"}
    assert "`math.fsum` is not allowed in this problem" in run.case("three")["message"]


def test_an_unknown_or_own_library_is_a_harness_error(root):
    toml = root / "problems" / "counting" / "uses-tally" / "problem.toml"
    toml.write_text(toml.read_text().replace('libraries = ["tally"]', 'libraries = ["nope"]'))
    lesson_dir = root / "problems" / "counting" / "uses-tally"
    run = run_harness(lesson_dir, lesson_dir / "reference" / "python.py")
    assert run.end["status"] == "harness_error" and "no chain 'nope'" in run.end["message"]
    toml = root / "problems" / "counting" / "tally-mean" / "problem.toml"
    toml.write_text(toml.read_text() + 'libraries = ["tally"]\n')
    lesson_dir = root / "problems" / "counting" / "tally-mean"
    run = run_harness(lesson_dir, lesson_dir / "reference" / "python.py")
    assert (
        run.end["status"] == "harness_error"
        and "the chain this lesson builds" in run.end["message"]
    )


# -- the scratchpad --------------------------------------------------------------------


@pytest.fixture
def clean_imports():
    """The scratchpad runs in a process of its own; in-process tests undo what it sets."""
    before, finders = sys.modules.get("tally"), list(sys.meta_path)
    yield
    sys.meta_path[:] = finders
    sys.modules.pop("tally", None)
    if before is not None:
        sys.modules["tally"] = before


def test_scratch_imports_the_learners_file_as_the_chain_module(clean_imports):
    mine = reference("tally-count").read_text().replace("return len(self.values)", "return 99")
    res = run_scratch(
        "python", "import tally as t\nt.tally(1, 2).count(), tally(3).count()",
        solution_code=mine, problem_dir=str(LESSONS / "tally-count"),
    )  # fmt: skip
    assert res["error"] is None and res["value"] == "(99, 99)"


def test_scratch_says_why_the_learners_file_cannot_be_imported(clean_imports):
    res = run_scratch(
        "python", "1 + 1", solution_code="def f(:\n", problem_dir=str(LESSONS / "tally-count")
    )
    assert res["error"] is None and res["value"] == "2"  # the snippet still runs
    res = run_scratch(
        "python",
        "import tally",
        solution_code="def f(:\n",
        problem_dir=str(LESSONS / "tally-count"),
    )
    assert "ImportError: your `tally` file did not run: SyntaxError" in res["error"]
    res = run_scratch("python", "import tally", problem_dir=str(LESSONS / "tally-count"))
    assert "there is no `tally` file to import yet" in res["error"]


def test_scratch_provides_the_libraries_of_a_problem(clean_imports):
    solution = (LESSONS / "uses-tally" / "reference" / "python.py").read_text()
    res = run_scratch(
        "python", "import tally\ntally.mean([1.0, 2.0]), spread([1.0, 3.0])",
        solution_code=solution, problem_dir=str(LESSONS / "uses-tally"),
    )  # fmt: skip
    assert res["error"] is None and res["value"] == "(1.5, 1.0)"


def test_scratch_requests_without_a_problem_directory_work_as_before():
    res = run_scratch("python", "double(4)", solution_code="def double(x):\n    return 2 * x\n")
    assert res["error"] is None and res["value"] == "8"
    request = {"framework": "python", "code": "import tally\ntally.LIMIT",
               "solutionCode": reference("tally-count").read_text(),
               "problemDir": str(LESSONS / "tally-count")}  # fmt: skip
    run = subprocess.run(
        [sys.executable, "-m", "learnai.scratch"], input=json.dumps(request),
        capture_output=True, text=True, check=False,
    )  # fmt: skip
    assert json.loads(run.stdout)["value"] == "1000"


# -- validate ----------------------------------------------------------------------------


def validate(root: Path, name: str) -> gate.Report:
    (report,) = gate.validate(root, [root / "problems" / "counting" / name], jobs=2)
    return report


def test_validate_accepts_the_fixture_lessons():
    reports = gate.validate(CHAINS, sorted(p for p in LESSONS.iterdir() if p.is_dir()), jobs=4)
    assert [(r.problem_id, r.errors) for r in reports] == [
        ("tally-count", []), ("tally-mean", []), ("tally-total", []), ("uses-tally", []),
    ]  # fmt: skip
    checks = "\n".join(reports[1].checks)
    assert "chain tally: reference and starter match the library; 2 stubs" in checks
    assert "reference (python) accepted, 2 cases and 2 earlier lessons" in checks
    assert "mutant divides_by_one_more rejected (wrong_answer)" in checks
    (chain_report,) = gate.validate_chains(CHAINS)
    assert chain_report.ok and chain_report.checks == ["3 lessons cut from tally.py"]


def test_validate_fails_files_that_differ_from_the_library(root):
    path = root / "problems" / "counting" / "tally-total" / "reference" / "python.py"
    path.write_text(path.read_text() + "\nEXTRA = 1\n")
    errors = validate(root, "tally-total").errors
    assert errors == [
        (
            "reference/python.py differs from what the library gives; run "
            "`learnai chain build tally` and commit the result"
        )
    ]


def test_validate_fails_a_lesson_the_chain_does_not_list_and_a_wrong_title(root):
    toml = root / "problems" / "counting" / "tally-total" / "problem.toml"
    toml.write_text(toml.read_text().replace('title = "Total"', 'title = "Sum"'))
    assert validate(root, "tally-total").errors == [
        "problem.toml: title 'Sum' differs from 'Total' in libraries/tally/chain.toml"
    ]
    toml.write_text(toml.read_text().replace('chain = "tally"', 'chain = "nope"'))
    (error,) = validate(root, "tally-total").errors
    assert error.startswith("problem.toml: chain = 'nope': no chain 'nope'")


def test_validate_reports_manifest_errors_and_a_mutant_that_cannot_be_applied(root):
    mutant = root / "problems" / "counting" / "tally-count" / "mutants" / "prints.py"
    mutant.write_text("# BUG: prints.\nprint('x')\n")
    (error,) = validate(root, "tally-count").errors
    assert "mutants/prints.py: line 2 is not a definition" in error
    manifest_errors(root, 'given = ["LIMIT"]', "given = []")
    errors = validate(root, "tally-mean").errors
    assert any(
        e.startswith("libraries/tally/chain.toml: definitions of tally.py that no") for e in errors
    )
    (chain_report,) = gate.validate_chains(root)
    assert not chain_report.ok


def test_validate_rejects_a_mutant_that_only_an_earlier_lesson_would_catch(root):
    # The mutant breaks `count`, which the cases of tally-mean never look at.
    mutant = root / "problems" / "counting" / "tally-mean" / "mutants" / "breaks_count.py"
    mutant.write_text("# BUG: count is one too many.\nclass Tally:\n    def count(self):\n"
                      "        return len(self.values) + 1\n")  # fmt: skip
    errors = validate(root, "tally-mean").errors
    assert errors == [
        "mutant breaks_count: was accepted; no test catches this bug. Add a case that does."
    ]


def test_validate_fails_a_reference_that_breaks_an_earlier_lesson(root):
    # Both committed files follow the library, so the sync check passes; lesson 1's cases fail.
    library = root / "libraries" / "tally" / "tally.py"
    library.write_text(
        library.read_text().replace("return len(self.values)", "return 1 + len(self.values)")
    )
    chains.build(root, chains.load_chain(root, "tally"))
    (error,) = validate(root, "tally-mean").errors
    assert error.startswith("reference (python): must be accepted, got wrong_answer")
    assert "regression:tally-count" in error


def test_validate_fails_a_reference_that_uses_a_forbidden_identifier(root):
    library = root / "libraries" / "tally" / "tally.py"
    library.write_text(library.read_text().replace(
        "import math\n", "import math\nimport statistics  # noqa: F401\n"
    ).replace("EMPTY_MEAN = 0.0", "EMPTY_MEAN = 0.0 * len(statistics.__name__)"))  # fmt: skip
    chains.build(root, chains.load_chain(root, "tally"))
    (error,) = validate(root, "tally-mean").errors
    assert "must be accepted, got wrong_answer" in error and "`statistics` is not allowed" in error


def test_validate_warns_when_an_earlier_lesson_has_no_directory(root):
    shutil.rmtree(root / "problems" / "counting" / "tally-count")
    report = validate(root, "tally-total")
    assert report.ok
    assert report.warnings == [
        (
            "regression does NOT cover the earlier lessons that have no problem directory "
            "yet: tally-count"
        )
    ]


def test_cli_validate_all_lists_chains_first(capsys, fixture_root):
    code, out, _ = learnai(capsys, "validate", "--all")
    lines = out.splitlines()
    assert code == 0 and lines[0].endswith("libraries/tally")
    assert lines[-1] == "4 of 4 problems passed validation"


# -- scaffold --------------------------------------------------------------------------


def test_new_chain_scaffolds_a_lesson_and_builds_it(capsys, root):
    shutil.rmtree(root / "problems" / "counting" / "tally-mean")
    code, out, _ = learnai(capsys, "new", "counting/tally-mean", "--chain", "tally")
    assert code == 0
    directory = root / "problems" / "counting" / "tally-mean"
    toml = (directory / "problem.toml").read_text()
    assert 'chain = "tally"' in toml and 'frameworks = ["python"]' in toml
    assert 'title = "Mean"' in toml and 'entry = ["Tally", "mean"]' in toml
    assert 'prerequisites = ["tally-total"]' in toml
    plan = chains.Plan(chains.load_chain(root, "tally"))
    last = plan.chain.lessons[-1]
    assert (directory / "starter" / "python.py").read_text() == plan.starter_text(last)
    assert (directory / "reference" / "python.py").read_text() == plan.reference_text(last)
    mutant = (directory / "mutants" / "todo_bug.py").read_text()
    assert (
        mutant.startswith("# BUG: TODO(author)") and "class Tally:\n    def mean(self):" in mutant
    )
    for name in ("statement.md", "hints.md", "editorial.md", "tests.py"):
        assert "TODO(author)" in (directory / name).read_text()
    # It runs as it is; validation refuses it until the markers are gone.
    code, out, _ = learnai(capsys, "submit", "tally-mean", "--reference")
    assert code == 0 and "Accepted  4/4 passed" in out
    assert any("TODO(author)" in e for e in validate(root, "tally-mean").errors)


def test_new_chain_needs_the_lesson_in_the_manifest(root):
    with pytest.raises(scaffold.ScaffoldError, match="has no lesson 'tally-median'"):
        scaffold.create(root, "counting/tally-median", chain="tally")
    with pytest.raises(scaffold.ScaffoldError, match="no chain 'nope'"):
        scaffold.create(root, "counting/tally-median", chain="nope")


# -- the real library ------------------------------------------------------------------


def test_the_dyad_chain_cuts_cleanly():
    """Cheap checks of libraries/dyad. Its own tests are run by test_dyad_library_tests."""
    chain = chains.load_chain(REPO_ROOT, "dyad")
    plan = chains.Plan(chain)
    assert plan.errors == [] and len(chain.lessons) == 30
    # Lesson 45 was cut out of lesson 50 after the first review of the re-cut chain, and
    # lessons 225 and 245 out of 220 and 240 after the review of lessons 200 to 250.
    assert [item.order for item in chain.lessons] == sorted([*range(10, 280, 10), 45, 225, 245])
    assert plan.reference_text(chain.lessons[-1]) == chain.source()
    for item in chain.lessons:
        reference, starter = plan.reference_text(item), plan.starter_text(item)
        ast.parse(starter)
        assert chains.starter_leaks(plan, item, starter) == []
        assert plan.stubbed(item) or plan.handed(item), f"{item.id} has nothing to write"
        assert starter != reference
        blanked = chains.blank(plan, item, reference).text
        assert chains.adopt(plan, item, blanked).text == reference
        # The size budget of docs/CURRICULUM.md 11.2: about 10 functions to write.
        assert len(plan.stubbed(item)) <= 11, (item.id, plan.stubbed(item))
    # The functions that hand off: a stub line before the marked lesson, the library's
    # line from it on, and a complete function in that lesson's starter.
    by_id = {item.id: item for item in chain.lessons}
    assert {(m.function, m.lesson) for m in plan.hand_offs if m.simple} == {
        ("Tensor.__getitem__", "dyad-index-newaxis"),
        ("Tensor.__getitem__", "dyad-index-tensors"),
        ("Tensor.__setitem__", "dyad-inplace"),
        ("Tensor.__setitem__", "dyad-index-put"),
        ("_binary_op", "dyad-comparisons"),
        ("_split_index", "dyad-index-masks"),
        ("Tensor.to", "dyad-devices"),
    }
    views = plan.reference_text(by_id["dyad-index-views"])
    assert views.count("raise NotImplementedError  # dyad-index-newaxis") == 1
    assert views.count("raise NotImplementedError  # dyad-index-tensors") == 1
    assert "_getitem_tensors" not in views.replace("``_getitem_tensors``", "")
    assert "def __setitem__" not in views and "def _getitem_new_axes" not in views
    assert "_normalize_dim" not in views and "def _version" not in views
    write = plan.reference_text(by_id["dyad-write-element"])
    assert write.count("raise NotImplementedError  # dyad-inplace") == 2
    assert write.count("raise NotImplementedError  # dyad-index-put") == 1
    assert write.count("raise NotImplementedError  # dyad-index-newaxis") == 1
    assert plan.stubbed(by_id["dyad-write-element"]) == ["Tensor._version", "Tensor.__setitem__"]
    newaxis = plan.reference_text(by_id["dyad-index-newaxis"])
    assert newaxis.count("raise NotImplementedError  # dyad-inplace") == 2
    assert "self._getitem_new_axes(index)  # dyad-index-newaxis" in newaxis
    assert "def _normalize_dim" in plan.starter_text(by_id["dyad-permute-squeeze"])
    assert plan.handed(by_id["dyad-index-newaxis"]) == ["Tensor.__getitem__"]
    assert "for d, item in enumerate(index):" in plan.starter_text(by_id["dyad-index-newaxis"])
    elementwise = plan.reference_text(by_id["dyad-elementwise"])
    assert elementwise.count("raise NotImplementedError  # dyad-comparisons") == 2
    assert plan.handed(by_id["dyad-comparisons"]) == ["_binary_op"]
    assert "out_dtype = bool  # dyad-comparisons" in plan.reference_text(by_id["dyad-comparisons"])
    inplace = plan.starter_text(by_id["dyad-inplace"])
    assert plan.handed(by_id["dyad-inplace"]) == ["Tensor.__setitem__"]
    assert inplace.count("raise NotImplementedError  # dyad-inplace") == 2
    assert "storage.device.write(storage.buffer, target._offset, value)" in inplace
    assert "_copy_to(target, value)  # dyad-inplace" in plan.reference_text(by_id["dyad-inplace"])
    # A mask or a list as an index is one line of `_split_index` until dyad-index-masks,
    # whose starter keeps the function complete, and nothing of that lesson is in the
    # file before it.
    tensors = plan.reference_text(by_id["dyad-index-tensors"])
    assert tensors.count("raise NotImplementedError  # dyad-index-masks") == 1
    assert "_expand_masks" not in tensors and "_list_index" not in tensors
    assert "nonzero()" not in tensors[tensors.index("def _split_index") :]
    assert plan.handed(by_id["dyad-index-masks"]) == ["_split_index"]
    assert plan.stubbed(by_id["dyad-index-masks"]) == ["_list_index", "_expand_masks"]
    masks = plan.starter_text(by_id["dyad-index-masks"])
    assert masks.count("raise NotImplementedError  # dyad-index-masks") == 1
    assert "source = t[tuple(basic)]" in masks
    assert "t, index = _expand_masks(t, index)  # dyad-index-masks" in plan.reference_text(
        by_id["dyad-index-masks"]
    )
    # The writes along one axis are a lesson of their own, after the writes through
    # index tensors, which keep the two kernels.
    put = plan.reference_text(by_id["dyad-index-put"])
    assert "def index_put_" in put and "def put_add" in put and "def _scatter" not in put
    assert "def scatter_" not in put and "def index_add_" not in put
    assert plan.stubbed(by_id["dyad-scatter"]) == [
        "Tensor.scatter_", "Tensor.scatter_add_", "Tensor.index_add_", "_scatter",
    ]  # fmt: skip
    assert "noqa" not in chain.source()
    assert "Storage.__init__" in plan.stubbed(by_id["dyad-devices"])
    assert plan.handed(by_id["dyad-devices"]) == ["Tensor.to"]
    # A given wrapper is complete in the starter of its lesson, beside the stub it calls.
    starter = plan.starter_text(by_id["dyad-elementwise"])
    assert 'def __radd__(self, other):\n        return _binary_op("add", other, self)' in starter
    assert "Tensor.__radd__" not in plan.stubbed(by_id["dyad-elementwise"])
    # The first lesson is the smallest: its starter is the shortest file of the chain.
    sizes = [len(plan.starter_text(item).splitlines()) for item in chain.lessons]
    assert sizes[0] == min(sizes) and len(plan.stubbed(chain.lessons[0])) == 7


def test_a_dyad_seed_from_the_previous_reference_is_laid_out_as_the_starter():
    """Each new definition lands in its section, under the comment line the starter has
    for it (`(given)` included), and never under the banner at the end of the file."""
    plan = chains.Plan(chains.load_chain(REPO_ROOT, "dyad"))
    for item in plan.chain.lessons[1:]:
        seeded = seeded_from_reference(plan, item)
        assert without_imports(seeded) == without_imports(plan.starter_text(item)), item.id
    second = plan.chain.lessons[1]
    text = chains.seed(plan, second, plan.reference_text(plan.chain.lessons[0])).text
    assert (
        text.index("class Storage:")
        < text.index("class Tensor:")
        < text.index("# Module functions, in lesson order.")
    )
    assert "# ---- dyad-storage-and-strides (given) ----\n\n\ndef _format_tensor(t):" in text


def test_dyad_library_tests():
    """libraries/dyad/test_dyad.py is outside python/tests; run it here (about 8 s)."""
    run = subprocess.run(
        [sys.executable, "-m", "pytest", str(REPO_ROOT / "libraries" / "dyad"), "-q",
         "-p", "no:cacheprovider"],
        capture_output=True, text=True, check=False, cwd=REPO_ROOT,
    )  # fmt: skip
    assert run.returncode == 0, run.stdout[-3000:]

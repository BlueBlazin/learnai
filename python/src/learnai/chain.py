"""Chains: lessons whose solution is one library file that grows lesson by lesson.

A chain lives in ``<root>/libraries/<chain>/``: ``<module>.py`` is the complete
reference library and ``chain.toml`` says which lesson owns each of its definitions
(docs/PROBLEM_AUTHORING.md, "Chain lessons"). This module cuts each lesson's
``reference/python.py`` and ``starter/python.py`` from the library, and merges
definitions into a learner's file by name:

    reference_text   the library without the definitions of later lessons, and with
                     each line that hands off to a later lesson replaced by a stub line
    starter_text     that, with this lesson's pieces reduced to stubs
    seed             a learner's file of the previous lesson plus this lesson's stubs
    adopt            a learner's file with this lesson's pieces replaced by the reference's
    blank            a learner's file with this lesson's pieces reduced to stubs again
    overlay          a reference with the definitions of a mutant file put over it

Everything works on line ranges found with ``ast``, so the text of whatever is not
touched (comments, formatting, the learner's own helpers) comes through unchanged.
Only the standard library is imported: the CLI, ``learnai validate``, the harness
worker, and the scratchpad all use this module.
"""

from __future__ import annotations

import ast
import io
import textwrap
import tokenize
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

#: The body of a stub.
STUB = "raise NotImplementedError"
#: Chain lessons are framework-free: their files are ``starter/python.py`` and
#: ``reference/python.py``.
FRAMEWORK = "python"
ROLES = ("pieces", "given")


class ChainError(Exception):
    """A chain is missing or malformed, or a file cannot be merged."""


# -- the manifest ------------------------------------------------------------------------


@dataclass(frozen=True)
class Lesson:
    id: str
    index: int  # position in the chain, from 0
    order: int
    title: str
    pieces: tuple[str, ...]
    extends: tuple[str, ...]
    given: tuple[str, ...]


@dataclass(frozen=True)
class Chain:
    id: str
    #: The name the library is imported under; the library file is ``<module>.py``.
    module: str
    directory: Path
    lessons: tuple[Lesson, ...]

    @property
    def library_path(self) -> Path:
        return self.directory / f"{self.module}.py"

    @property
    def manifest_path(self) -> Path:
        return self.directory / "chain.toml"

    def lesson(self, lesson_id: str) -> Lesson:
        for lesson in self.lessons:
            if lesson.id == lesson_id:
                return lesson
        raise ChainError(f"chain {self.id!r} has no lesson {lesson_id!r}")

    def has(self, lesson_id: str) -> bool:
        return any(lesson.id == lesson_id for lesson in self.lessons)

    def source(self) -> str:
        try:
            return self.library_path.read_text(encoding="utf-8")
        except OSError as exc:
            raise ChainError(f"cannot read {self.library_path}: {exc}") from exc


def libraries_dir(root: Path) -> Path:
    return root / "libraries"


def chain_ids(root: Path) -> list[str]:
    return sorted(p.parent.name for p in libraries_dir(root).glob("*/chain.toml"))


def _names(table: dict[str, Any], key: str, where: str) -> tuple[str, ...]:
    value = table.get(key, [])
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ChainError(f"{where}: `{key}` must be a list of names")
    return tuple(value)


def load_chain(root: Path, chain_id: str) -> Chain:
    """Read ``libraries/<chain_id>/chain.toml``. Names are checked by ``Plan``."""
    directory = libraries_dir(root) / chain_id
    path = directory / "chain.toml"
    if not path.is_file():
        known = ", ".join(chain_ids(root)) or "none"
        raise ChainError(f"no chain {chain_id!r} under {libraries_dir(root)} (known: {known})")
    try:
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise ChainError(f"cannot read {path}: {exc}") from exc
    where = f"libraries/{chain_id}/chain.toml"
    if raw.get("id", chain_id) != chain_id:
        raise ChainError(f"{where}: id must equal the directory name {chain_id!r}")
    module = raw.get("module", chain_id)
    if not isinstance(module, str) or not module.isidentifier():
        raise ChainError(f"{where}: `module` must be a Python name")
    tables = raw.get("lesson")
    if not isinstance(tables, list) or not tables:
        raise ChainError(f"{where}: no `[[lesson]]` tables")
    lessons: list[Lesson] = []
    for index, table in enumerate(tables):
        lesson_id = table.get("id") if isinstance(table, dict) else None
        if not isinstance(lesson_id, str) or not lesson_id:
            raise ChainError(f"{where}: lesson {index + 1} has no `id`")
        if any(lesson.id == lesson_id for lesson in lessons):
            raise ChainError(f"{where}: lesson {lesson_id!r} is listed twice")
        order = table.get("order", 10 * (index + 1))
        if not isinstance(order, int) or isinstance(order, bool):
            raise ChainError(f"{where}: lesson {lesson_id!r}: `order` must be an integer")
        if lessons and order <= lessons[-1].order:
            raise ChainError(
                f"{where}: lesson {lesson_id!r}: `order` must grow from lesson to lesson"
            )
        at = f"{where}: lesson {lesson_id!r}"
        lessons.append(
            Lesson(
                id=lesson_id,
                index=index,
                order=order,
                title=str(table.get("title", "")),
                pieces=_names(table, "pieces", at),
                extends=_names(table, "extends", at),
                given=_names(table, "given", at),
            )
        )
    return Chain(chain_id, module, directory, tuple(lessons))


def find_lesson(root: Path, lesson_id: str) -> tuple[Chain, Lesson]:
    """The chain and lesson of a lesson id (a problem id), wherever the chain is."""
    lesson_id = lesson_id.rstrip("/").split("/")[-1]
    problems: list[str] = []
    for chain_id in chain_ids(root):
        try:
            chain = load_chain(root, chain_id)
        except ChainError as exc:
            problems.append(str(exc))
            continue
        if chain.has(lesson_id):
            return chain, chain.lesson(lesson_id)
    extra = f" ({'; '.join(problems)})" if problems else ""
    raise ChainError(f"no chain under {libraries_dir(root)} has a lesson {lesson_id!r}{extra}")


def lesson_dirs(root: Path, chain: Chain) -> dict[str, Path]:
    """The problem directory of each lesson that has one: ``problems/<track>/<id>``."""
    found: dict[str, Path] = {}
    for path in sorted((root / "problems").glob("*/*/problem.toml")):
        if chain.has(path.parent.name) and path.parent.name not in found:
            found[path.parent.name] = path.parent
    return found


# -- reading a source file -------------------------------------------------------------


def _is_comment(line: str) -> bool:
    return line.lstrip().startswith("#")


def _start(node: ast.stmt) -> int:
    """The first line of a statement, decorators included."""
    return min([node.lineno, *(d.lineno for d in getattr(node, "decorator_list", []))])


def _assigned(node: ast.stmt) -> tuple[str, ...]:
    """The names a plain assignment binds, or () when it is something else."""
    if isinstance(node, ast.Assign):
        targets = node.targets
    elif isinstance(node, ast.AnnAssign):
        targets = [node.target]
    else:
        return ()
    names: list[str] = []
    for target in targets:
        items = target.elts if isinstance(target, ast.Tuple) else [target]
        if not all(isinstance(item, ast.Name) for item in items):
            return ()
        names.extend(item.id for item in items)  # type: ignore[union-attr]
    return tuple(names)


def _docstring(node: ast.AST) -> ast.Expr | None:
    body = getattr(node, "body", [])
    if (
        body
        and isinstance(body[0], ast.Expr)
        and isinstance(body[0].value, ast.Constant)
        and isinstance(body[0].value.value, str)
    ):
        return body[0]
    return None


def is_stub(node: ast.AST) -> bool:
    """Whether a function's body is only a docstring (if any) and ``raise NotImplementedError``."""
    if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return False
    body = node.body[1:] if _docstring(node) is not None else node.body
    if len(body) != 1 or not isinstance(body[0], ast.Raise):
        return False
    raised = body[0].exc
    if isinstance(raised, ast.Call):
        raised = raised.func
    return isinstance(raised, ast.Name) and raised.id == "NotImplementedError"


@dataclass(eq=False)
class Unit:
    """One definition of a file: a function, a class, or an assignment to plain names."""

    names: tuple[str, ...]  # qualified: "zeros", "Tensor.permute"
    kind: str  # function | class | value
    node: ast.stmt
    first: int  # first line, with decorators and the comment lines directly above
    last: int
    indent: int
    owner_class: str | None = None

    @property
    def name(self) -> str:
        return self.names[0]


@dataclass(eq=False)
class _Banner:
    """A comment block that stands alone above a group of statements."""

    first: int
    last: int
    members: list[Any] = field(default_factory=list)  # Units and other statements


class Outline:
    """The definitions of a source text, with the line range of each."""

    def __init__(self, text: str) -> None:
        self.text = text
        self.lines = text.splitlines()
        self.tree = ast.parse(text)
        self.units: dict[str, list[Unit]] = {}
        self.order: list[Unit] = []
        self.classes: dict[str, Unit] = {}
        self.members: dict[str, list[Unit]] = {}
        self.banners: list[_Banner] = []
        self._scan(self.tree.body, 1, None, 0)

    def _scan(self, body: list[ast.stmt], gap_start: int, owner: str | None, depth: int) -> None:
        banner: _Banner | None = None
        for node in body:
            start = _start(node)
            first = start
            while first - 1 >= gap_start and _is_comment(self.lines[first - 2]):
                first -= 1
            # Comment blocks higher up in the gap stand alone: each heads a section.
            line = gap_start
            while line < first:
                if _is_comment(self.lines[line - 1]):
                    end = line
                    while end + 1 < first and _is_comment(self.lines[end]):
                        end += 1
                    banner = _Banner(line, end)
                    self.banners.append(banner)
                    line = end + 1
                else:
                    line += 1
            gap_start = (node.end_lineno or start) + 1
            unit = self._unit(node, first, owner, depth)
            if banner is not None:
                banner.members.append(unit if unit is not None else node)

    def _unit(self, node: ast.stmt, first: int, owner: str | None, depth: int) -> Unit | None:
        prefix = f"{owner}." if owner else ""
        last = node.end_lineno or node.lineno
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            names, kind = (prefix + node.name,), "function"
        elif isinstance(node, ast.ClassDef):
            names, kind = (prefix + node.name,), "class" if depth == 0 else "value"
        else:
            names = tuple(prefix + name for name in _assigned(node))
            kind = "value"
        if not names:
            return None
        unit = Unit(names, kind, node, first, last, node.col_offset, owner)
        self.order.append(unit)
        for name in names:
            self.units.setdefault(name, []).append(unit)
        if owner is not None:
            self.members[owner].append(unit)
        if kind == "class":
            self.classes[node.name] = unit
            self.members[node.name] = []
            self._scan(node.body, self.header_end(node) + 1, node.name, depth + 1)  # type: ignore[attr-defined]
        return unit

    def scope(self, owner: str | None) -> list[tuple[str | None, int, int]]:
        """``(key, first line, last line)`` of each statement of the module body, or of
        the body of the class ``owner``, in order.

        The key of a definition is its name. Any other statement of the module body has
        the dump of its syntax tree as its key, so that the same statement can be found
        in another file. Imports, docstrings, and the other statements of a class body
        have no key.
        """
        body = self.tree.body if owner is None else self.classes[owner].node.body  # type: ignore[attr-defined]
        units = {id(unit.node): unit for unit in self.order}
        skip = (ast.Import, ast.ImportFrom)
        doc = _docstring(self.tree)
        found: list[tuple[str | None, int, int]] = []
        for node in body:
            unit = units.get(id(node))
            last = node.end_lineno or node.lineno
            if unit is not None:
                found.append((unit.name, unit.first, unit.last))
            elif owner is None and not isinstance(node, skip) and node is not doc:
                found.append((ast.dump(node), _start(node), last))
            else:
                found.append((None, _start(node), last))
        return found

    def header_end(self, node: ast.AST) -> int:
        """The last line of a ``def`` or ``class`` header (where the colon is)."""
        body_start = _start(node.body[0])  # type: ignore[attr-defined]
        if body_start == node.lineno:  # type: ignore[attr-defined]
            return body_start  # a one-line definition: `def f(): return 1`
        line = body_start - 1
        while line > node.lineno and (  # type: ignore[attr-defined]
            not self.lines[line - 1].strip() or _is_comment(self.lines[line - 1])
        ):
            line -= 1
        return line

    def indent_of(self, node: ast.AST) -> str:
        """The whitespace a statement's line starts with (spaces or tabs, as written)."""
        line = self.lines[node.lineno - 1]  # type: ignore[attr-defined]
        return line[: len(line) - len(line.lstrip())]

    def body_indent(self, node: ast.AST) -> str:
        """The indentation of the body of a ``def`` or ``class``."""
        first = node.body[0]  # type: ignore[attr-defined]
        if first.lineno == node.lineno:  # type: ignore[attr-defined]
            return self.indent_of(node) + "    "
        return self.indent_of(first)

    def unit_lines(self, unit: Unit) -> list[str]:
        """The text of a definition, moved to column 0."""
        return _dedent(self.lines[unit.first - 1 : unit.last], unit.indent)

    def name_lines(self, name: str) -> list[str]:
        """Every definition of ``name`` (a property and its setter are two), one blank apart."""
        out: list[str] = []
        for unit in self.units[name]:
            if out:
                out.append("")
            out.extend(self.unit_lines(unit))
        return out

    def stub_lines(self, unit: Unit) -> list[str]:
        """A function with its header and docstring kept and its body replaced by the stub."""
        node = unit.node
        header_end = self.header_end(node)
        indent = self.body_indent(node)
        head = self.lines[unit.first - 1 : header_end]
        if node.body[0].lineno == node.lineno:  # type: ignore[attr-defined]
            cut = node.body[0].col_offset  # type: ignore[attr-defined]
            head[-1] = head[-1].encode()[:cut].decode().rstrip()
            return [*head, indent + STUB]
        doc = _docstring(node)
        if doc is not None:
            head.extend(self.lines[header_end : doc.end_lineno])
        return [*head, indent + STUB]


def _dedent(lines: list[str], indent: int) -> list[str]:
    return [line[indent:] if line[:indent].isspace() else line for line in lines]


def _indent(lines: list[str], pad: str) -> list[str]:
    return [pad + line if line.strip() else line for line in lines]


def _tidy(lines: list[str]) -> str:
    """Join lines: no blank line at either end of the file, one final newline."""
    out = list(lines)
    while out and not out[-1].strip():
        out.pop()
    while out and not out[0].strip():
        out.pop(0)
    return "\n".join(out) + "\n" if out else ""


def _apply(lines: list[str], edits: list[tuple[int, int, list[str]]]) -> list[str]:
    """Apply ``(first, last, new lines)`` edits (1-based, inclusive; ``last = first - 1``
    inserts before ``first``). Inserts at one place keep the order they were added in."""
    out = list(lines)
    numbered = sorted(enumerate(edits), key=lambda item: (item[1][0], item[0]), reverse=True)
    for _, (first, last, new) in numbered:
        out[first - 1 : last] = new
    return out


def remove_units(outline: Outline, units: list[Unit]) -> str:
    """The text without ``units``. A section banner goes when its whole section does."""
    gone = {id(unit) for unit in units}
    for unit in list(units):
        if unit.kind == "class":
            gone.update(id(member) for member in outline.members.get(unit.name, []))
    drop: set[int] = set()

    def remove(first: int, last: int) -> None:
        drop.update(range(first, last + 1))
        line = first - 1
        while line >= 1 and not outline.lines[line - 1].strip():
            drop.add(line)
            line -= 1

    for unit in outline.order:
        if id(unit) in gone:
            remove(unit.first, unit.last)
    for banner in outline.banners:
        if banner.members and all(id(member) in gone for member in banner.members):
            remove(banner.first, banner.last)
    # A class left with no statement at all needs a body.
    fill: dict[int, str] = {}
    for unit in outline.classes.values():
        if id(unit) in gone:
            continue
        body = unit.node.body  # type: ignore[attr-defined]
        if all(statement.lineno in drop for statement in body):
            fill[outline.header_end(unit.node)] = outline.body_indent(unit.node) + "pass"
    kept: list[str] = []
    for number, line in enumerate(outline.lines, start=1):
        if number not in drop:
            kept.append(line)
        if number in fill:
            kept.append(fill[number])
    return _tidy(kept)


def stub_units(text: str, names: list[str]) -> tuple[str, list[str]]:
    """``text`` with the functions ``names`` reduced to stubs. Returns the names done."""
    outline = Outline(text)
    edits: list[tuple[int, int, list[str]]] = []
    done: list[str] = []
    for name in names:
        for unit in outline.units.get(name, []):
            if unit.kind != "function":
                continue
            edits.append((unit.first, unit.last, outline.stub_lines(unit)))
            if name not in done:
                done.append(name)
    return _tidy(_apply(outline.lines, edits)), done


# -- hand-off lines ----------------------------------------------------------------------


@dataclass(frozen=True)
class HandOff:
    """A trailing comment that names a lesson, on a line inside a function.

    ``simple`` is whether the comment ends a simple statement (an expression statement,
    a ``return``, a ``raise``, an assignment): that statement is a hand-off line. A
    comment on the header of a compound statement (an ``if`` line) only marks the lines
    of a lesson.
    """

    lesson: str
    function: str  # the qualified name of the function the line is in
    first: int
    last: int
    column: int  # where the statement starts in its first line, in bytes of UTF-8
    simple: bool


_SIMPLE = (ast.Expr, ast.Return, ast.Assign, ast.AugAssign, ast.AnnAssign, ast.Raise)


def hand_offs(outline: Outline, lesson_ids: set[str]) -> list[HandOff]:
    """Every trailing comment of ``outline`` that is exactly a lesson id, in file order."""
    marked: dict[int, str] = {}
    try:
        for token in tokenize.generate_tokens(io.StringIO(outline.text).readline):
            name = token.string[1:].strip()
            trailing = token.line[: token.start[1]].strip()  # code before it on the line
            if token.type == tokenize.COMMENT and name in lesson_ids and trailing:
                marked[token.start[0]] = name
    except tokenize.TokenError, IndentationError:  # pragma: no cover - the text parsed
        return []
    if not marked:
        return []
    functions = [unit for unit in outline.order if unit.kind == "function"]
    ending: dict[int, ast.stmt] = {}
    for node in ast.walk(outline.tree):
        line = getattr(node, "end_lineno", None)
        if not isinstance(node, _SIMPLE) or line not in marked:
            continue
        if line not in ending or node.col_offset > ending[line].col_offset:
            ending[line] = node
    found: list[HandOff] = []
    for line, lesson_id in sorted(marked.items()):
        inside = [unit for unit in functions if unit.node.lineno <= line <= unit.last]
        if not inside:
            continue
        name = max(inside, key=lambda unit: unit.node.lineno).name
        node = ending.get(line)
        if node is None:
            found.append(HandOff(lesson_id, name, line, line, 0, False))
        else:
            found.append(HandOff(lesson_id, name, node.lineno, line, node.col_offset, True))
    return found


def stub_hand_offs(text: str, lesson_ids: set[str], within: set[str] | None = None) -> str:
    """``text`` with each hand-off line to one of ``lesson_ids`` replaced by
    ``raise NotImplementedError  # <lesson id>``; with ``within``, only in those functions."""
    if not lesson_ids:
        return text
    outline = Outline(text)
    edits: list[tuple[int, int, list[str]]] = []
    for mark in hand_offs(outline, lesson_ids):
        if not mark.simple or (within is not None and mark.function not in within):
            continue
        head = outline.lines[mark.first - 1].encode()[: mark.column].decode()
        edits.append((mark.first, mark.last, [f"{head}{STUB}  # {mark.lesson}"]))
    return _tidy(_apply(outline.lines, edits)) if edits else text


# -- imports -----------------------------------------------------------------------------


def _import_nodes(tree: ast.Module) -> list[ast.Import | ast.ImportFrom]:
    return [
        node
        for node in tree.body
        if isinstance(node, ast.Import)
        or (isinstance(node, ast.ImportFrom) and node.module != "__future__")
    ]


def _bound(alias: ast.alias) -> str:
    return alias.asname or alias.name.split(".")[0]


def prune_imports(text: str) -> str:
    """Drop the top-level imports that nothing in ``text`` uses."""
    tree = ast.parse(text)
    used = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    lines = text.splitlines()
    edits: list[tuple[int, int, list[str]]] = []
    for node in _import_nodes(tree):
        if any(alias.name == "*" for alias in node.names):
            continue
        keep = [alias for alias in node.names if _bound(alias) in used]
        if len(keep) == len(node.names):
            continue
        first, last = node.lineno, node.end_lineno or node.lineno
        new: list[str] = []
        if keep:
            node.names = keep
            new = ast.unparse(node).splitlines()
        elif (first == 1 or not lines[first - 2].strip()) and (
            last == len(lines) or not lines[last].strip()
        ):
            # The last import of its block: the blank lines above it go too.
            while first > 1 and not lines[first - 2].strip():
                first -= 1
        edits.append((first, last, new))
    return _tidy(_apply(lines, edits)) if edits else text


def _import_keys(tree: ast.Module) -> dict[tuple[str, int, str, str | None], str]:
    """Each imported name of a module as a key, with the statement that imports it alone."""
    keys: dict[tuple[str, int, str, str | None], str] = {}
    for node in _import_nodes(tree):
        for alias in node.names:
            rename = f" as {alias.asname}" if alias.asname else ""
            if isinstance(node, ast.Import):
                keys[("", 0, alias.name, alias.asname)] = f"import {alias.name}{rename}"
            else:
                module = "." * node.level + (node.module or "")
                key = (node.module or "", node.level, alias.name, alias.asname)
                keys[key] = f"from {module} import {alias.name}{rename}"
    return keys


def _names_used(lines: list[str]) -> set[str] | None:
    """The names that a block of definitions uses, or ``None`` when it does not parse."""
    try:
        tree = ast.parse(textwrap.dedent("\n".join(lines)))
    except SyntaxError:
        return None
    return {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}


def _missing_imports(
    target: Outline, source: Outline, used: set[str] | None = None
) -> tuple[int, list[str]]:
    """The import lines of ``source`` that ``target`` lacks (with the blank line that
    sets them off), and the line to put them after. With ``used``, only the imports
    that bind one of those names."""
    have = _import_keys(target.tree)
    new = [
        line
        for key, line in _import_keys(source.tree).items()
        if key not in have
        and (used is None or key[2] == "*" or (key[3] or key[2].split(".")[0]) in used)
    ]
    imports = [node for node in target.tree.body if isinstance(node, (ast.Import, ast.ImportFrom))]
    if not new:
        return 0, []
    if imports:
        return max(node.end_lineno or node.lineno for node in imports), new
    doc = _docstring(target.tree)
    if doc is not None:
        return doc.end_lineno or 0, ["", *new]
    return 0, [*new, ""]


# -- which lesson owns what ----------------------------------------------------------


class Plan:
    """A chain's library with the owner of every definition worked out.

    ``errors`` lists what is wrong with ``chain.toml`` against the library; the cutting
    functions refuse to work while there are any.
    """

    def __init__(self, chain: Chain, source: str | None = None) -> None:
        self.chain = chain
        self.errors: list[str] = []
        #: id(unit) -> (lesson index, role, whether the manifest names it).
        self.owner: dict[int, tuple[int, str, bool]] = {}
        try:
            self.outline = Outline(chain.source() if source is None else source)
        except SyntaxError as exc:
            raise ChainError(f"{chain.library_path} does not parse: {exc}") from exc
        self._resolve()

    def _resolve(self) -> None:
        err = self.errors.append
        outline, module = self.outline, f"{self.chain.module}.py"
        explicit: dict[str, tuple[int, str]] = {}
        for lesson in self.chain.lessons:
            for role in ROLES:
                for name in getattr(lesson, role):
                    if name in explicit:
                        first = self.chain.lessons[explicit[name][0]].id
                        err(f"`{name}` is owned twice: by {first} and by {lesson.id}")
                    elif name not in outline.units:
                        err(f"lesson {lesson.id}: `{name}` is not a definition of {module}")
                    else:
                        explicit[name] = (lesson.index, role)
        orphans: list[str] = []
        for unit in outline.order:
            owners = {explicit[name] for name in unit.names if name in explicit}
            if len(owners) > 1:
                err(f"`{' = '.join(unit.names)}` is one statement owned by two entries")
            if owners:
                self.owner[id(unit)] = (*min(owners), True)
            elif unit.owner_class is not None:
                parent = outline.classes[unit.owner_class]
                if id(parent) in self.owner:
                    self.owner[id(unit)] = (*self.owner[id(parent)][:2], False)
            else:
                orphans.append(unit.name)
        if orphans:
            err(
                f"definitions of {module} that no lesson's `pieces` or `given` names: "
                + ", ".join(orphans)
            )
        for unit in outline.order:
            if unit.owner_class is None or id(unit) not in self.owner:
                continue
            parent = self.owner.get(id(outline.classes[unit.owner_class]))
            if parent is not None and self.owner[id(unit)][0] < parent[0]:
                err(f"`{unit.name}` belongs to a lesson before the one that owns its class")
        for lesson in self.chain.lessons:
            for name in lesson.extends:
                units = outline.units.get(name, [])
                if not units:
                    err(f"lesson {lesson.id}: extends `{name}`, which {module} does not define")
                elif any(unit.kind != "function" for unit in units):
                    err(f"lesson {lesson.id}: extends `{name}`, which is not a function")
                elif any(self.owner.get(id(u), (lesson.index,))[0] >= lesson.index for u in units):
                    err(
                        f"lesson {lesson.id}: extends `{name}`, which no earlier lesson owns "
                        "(a lesson's own definitions go in `pieces`)"
                    )
        index = {lesson.id: lesson for lesson in self.chain.lessons}
        self.hand_offs = hand_offs(outline, set(index))
        for mark in self.hand_offs:
            target = index[mark.lesson]
            owners = [self.owner.get(id(u), (None,))[0] for u in outline.units[mark.function]]
            earlier = any(owner is not None and owner < target.index for owner in owners)
            if mark.simple and earlier and mark.function not in target.extends:
                err(
                    f"`{mark.function}` hands off to {target.id} (line {mark.first}), so "
                    f"lesson {target.id} must list it under `extends`"
                )

    def _require(self) -> None:
        if self.errors:
            raise ChainError(f"libraries/{self.chain.id}/chain.toml: " + "; ".join(self.errors[:8]))

    # -- names of a lesson ---------------------------------------------------------

    def units_of(self, lesson: Lesson, role: str) -> list[Unit]:
        """The definitions a lesson owns in ``role``, in library order."""
        return [
            unit
            for unit in self.outline.order
            if self.owner.get(id(unit), (None, None))[:2] == (lesson.index, role)
        ]

    def extended(self, lesson: Lesson) -> list[Unit]:
        return [unit for name in lesson.extends for unit in self.outline.units.get(name, [])]

    def handed(self, lesson: Lesson) -> list[str]:
        """The functions a lesson extends only in hand-off lines marked with its id.

        The starter keeps such a function complete, with those lines as stub lines. A
        function that also carries the lesson's id on the header of a compound
        statement is changed in more than hand-off lines, so it is not one of these.
        """
        mine = [mark for mark in self.hand_offs if mark.lesson == lesson.id]
        simple = {mark.function for mark in mine if mark.simple}
        other = {mark.function for mark in mine if not mark.simple}
        return [name for name in dict.fromkeys(lesson.extends) if name in simple - other]

    def stubbed(self, lesson: Lesson) -> list[str]:
        """The functions a lesson's starter holds as stubs: its pieces, and what it
        extends in more than hand-off lines."""
        units = [u for u in self.units_of(lesson, "pieces") if u.kind == "function"]
        handed = set(self.handed(lesson))
        names = dict.fromkeys(u.name for u in [*units, *self.extended(lesson)])
        return [name for name in names if name not in handed]

    def left_out(self, lesson: Lesson) -> list[str]:
        """Pieces that are assignments: a starter cannot hold a stub of one, so it has none."""
        return [
            unit.name
            for unit in self.units_of(lesson, "pieces")
            if unit.kind == "value" and self.owner[id(unit)][2]
        ]

    # -- cutting --------------------------------------------------------------------

    def _cut(self, lesson: Lesson, also: tuple[str, ...] = ()) -> str:
        self._require()
        later = [
            unit
            for unit in self.outline.order
            if self.owner[id(unit)][0] > lesson.index or unit.name in also
        ]
        after = {item.id for item in self.chain.lessons[lesson.index + 1 :]}
        return stub_hand_offs(remove_units(self.outline, later), after)

    def reference_text(self, lesson: Lesson) -> str:
        """The library with the pieces and given names of every later lesson removed,
        and each line that hands off to a later lesson replaced by a stub line."""
        return prune_imports(self._cut(lesson))

    def starter_text(self, lesson: Lesson) -> str:
        """The lesson's reference with its pieces, and what it extends, as stubs.

        A function the lesson extends only in hand-off lines stays complete, as the
        previous lesson's reference has it: those lines are stub lines.
        """
        text = self._cut(lesson, tuple(self.left_out(lesson)))
        text = stub_hand_offs(text, {lesson.id}, set(self.handed(lesson)))
        text, _ = stub_units(text, self.stubbed(lesson))
        return prune_imports(text)


# -- merging into a learner's file ------------------------------------------------------


class _Merge:
    """Puts definitions into a target text by name: replace, or insert where they belong.

    A method goes at the end of its class, anything else at the end of the file. With a
    ``layout`` (the outline of the file the definitions come from, as ``seed`` sets
    it), a definition goes where the layout has it: after the nearest definition
    before it that the target also has, with the comment blocks that head it there.
    """

    def __init__(self, text: str) -> None:
        self.outline = Outline(text)
        self.edits: list[tuple[int, int, list[str]]] = []
        #: What goes after the last line of the file.
        self.tail: list[str] = []
        self.replaced: list[str] = []
        self.inserted: list[str] = []
        #: The lines of every definition put into the target, one block per definition.
        self._put_in: list[str] = []
        self._appended: set[str] = set()
        #: A comment line to put above the first definition inserted in each place
        #: (each class, and the end of the file).
        self.banner: str | None = None
        self._bannered: set[tuple[str, str]] = set()
        #: The outline whose order and comment blocks ``insert`` follows, if any.
        self.layout: Outline | None = None
        #: With a layout: the comment line for each name (a different one for given
        #: code), and a word that a comment block holds when it already names the lesson.
        self.labels: dict[str, str] = {}
        self.marker: str | None = None
        #: The last insert made by the layout: (class, index in its scope, the label
        #: written above it or above the run it is in; None under the layout's own).
        self._previous: tuple[str, int, str | None] | None = None
        #: The line of the last insert after each anchor: a later one never goes above it.
        self._floor: dict[tuple[str, str], int] = {}

    def has(self, name: str) -> bool:
        return name in self.outline.units

    def has_class(self, name: str) -> bool:
        return name in self.outline.classes or name in self._appended

    def replace(self, name: str, new: list[str]) -> None:
        first, *rest = self.outline.units[name]
        self._put_in += textwrap.dedent("\n".join(new)).splitlines()
        pad = self.outline.indent_of(first.node)
        self.edits.append((first.first, first.last, _indent(new, pad)))
        for unit in rest:
            start = unit.first
            while start > 1 and not self.outline.lines[start - 2].strip():
                start -= 1
            self.edits.append((start, unit.last, []))
        self.replaced.append(name)

    def insert(self, name: str, new: list[str]) -> None:
        owner = name.rpartition(".")[0]
        self._put_in += textwrap.dedent("\n".join(new)).splitlines()
        if self.layout is not None and self._insert_like(name, new):
            pass
        elif owner and owner in self.outline.classes:
            node = self.outline.classes[owner].node
            at = (node.end_lineno or node.lineno) + 1
            new = [*self._banner_lines(owner, 1, name), *new]
            self.edits.append((at, at - 1, ["", *_indent(new, self.outline.body_indent(node))]))
        else:
            self.tail += ["", "", *self._banner_lines("", 2, name), *new]
        if "." not in name:
            self._appended.add(name)
        self.inserted.append(name)

    def _banner_lines(self, place: str, blanks: int, name: str) -> list[str]:
        banner = self.labels.get(name, self.banner)
        if banner is None or (place, banner) in self._bannered:
            return []
        self._bannered.add((place, banner))
        return [banner, *[""] * blanks]

    def _insert_like(self, name: str, new: list[str]) -> bool:
        """Insert ``name`` where the layout has it. False when the target has no
        definition that the layout puts before it: the caller then appends it."""
        layout, target = self.layout, self.outline
        assert layout is not None
        owner = name.rpartition(".")[0] or None
        if name not in layout.units or (owner is not None and owner not in target.classes):
            return False
        theirs, mine = layout.scope(owner), target.scope(owner)
        index = next(i for i, entry in enumerate(theirs) if entry[0] == name)
        known = {key for key, _, _ in theirs if key is not None}
        ends: dict[str, int] = {}
        for key, _, last in mine:
            if key is not None:
                ends[key] = max(last, ends.get(key, 0))
        anchor = next(
            (theirs[j][0] for j in range(index - 1, -1, -1) if theirs[j][0] in ends), None
        )
        if anchor is None:
            return False
        # The place: after the anchor and after what follows it that the layout does
        # not know (the learner's own helpers).
        at = ends[anchor]
        floor = self._floor.get((owner or "", anchor), 0)
        rest = [entry for entry in mine if entry[1] > at]
        while rest and rest[0][0] not in known:
            at = rest.pop(0)[2]
        if owner is None:
            limit = rest[0][1] - 1 if rest else len(target.lines)
        else:
            node = target.classes[owner].node
            limit = rest[0][1] - 1 if rest else (node.end_lineno or node.lineno)
        # The comment blocks that stand alone above the definition in the layout. One
        # that the target has at this place is not written twice.
        first = theirs[index][1]
        above = theirs[index - 1][2] if index else first - 1
        if index == 0 and owner is not None:
            above = layout.header_end(layout.classes[owner].node)
        elif index == 0:
            above = 0
        blocks = _comment_blocks(layout.lines, above + 1, first - 1)
        here = _comment_blocks(target.lines, at + 1, limit)
        out: list[str] = []
        at = max(at, floor)
        marker = self.marker
        named = False
        for line in new:  # the comment lines that belong to the definition itself
            if not _is_comment(line):
                break
            named = named or (marker is not None and marker in line)
        for start, end in blocks:
            block = [line.strip() for line in layout.lines[start - 1 : end]]
            named = named or (marker is not None and any(marker in line for line in block))
            match = next(
                (
                    (a, b)
                    for a, b in here
                    if a > at and [line.strip() for line in target.lines[a - 1 : b]] == block
                ),
                None,
            )
            if match is not None and not out:
                at = match[1]
                continue
            out += [*[""] * _blank_above(layout.lines, start), *block]
        # A run of definitions that the layout has one after the other needs one
        # heading. Without a comment block of the layout that names the lesson, the
        # label is written, and again where given code and stubs alternate.
        label = self.labels.get(name, self.banner)
        above_it = self._previous
        if above_it is not None and (above_it[:2] != (owner or "", index - 1) or out):
            above_it = None  # the definition above in the layout was not inserted just now
        heading: str | None = label
        if named:
            heading = None  # a comment block of the layout names the lesson
        elif above_it is not None and above_it[2] in (None, label):
            heading = above_it[2]  # still under the heading of the definition above
        blanks = _blank_above(layout.lines, first)
        if not blanks and above_it is None:
            blanks = 2 if owner is None else 1
        if heading is not None and not (above_it is not None and above_it[2] == heading):
            out += [*[""] * blanks, heading]
        out += [*[""] * blanks, *new]
        self._previous = (owner or "", index, heading)
        self._floor[(owner or "", anchor)] = at
        if at < len(target.lines) and target.lines[at].strip():
            out += [""] * (2 if owner is None else 1)
        pad = "" if owner is None else target.body_indent(target.classes[owner].node)
        self.edits.append((at + 1, at, _indent(out, pad)))
        return True

    def add_imports(self, source: Outline, *, used_only: bool = False) -> list[str]:
        """Add the imports of ``source`` that the target lacks. With ``used_only``, only
        those that the definitions put into the target use: the source may import for
        a function that the target has its own version of."""
        used = _names_used(self._put_in) if used_only else None
        after, new = _missing_imports(self.outline, source, used)
        if new:
            self.edits.append((after + 1, after, new))
        return new

    def stub(self, name: str) -> bool:
        """Reduce the target's own functions ``name`` to stubs, keeping their headers."""
        units = [unit for unit in self.outline.units.get(name, []) if unit.kind == "function"]
        for unit in units:
            self.edits.append((unit.first, unit.last, self.outline.stub_lines(unit)))
        return bool(units)

    def text(self) -> str:
        lines = _apply(self.outline.lines, self.edits)
        while lines and not lines[-1].strip():
            lines.pop()
        out = _tidy([*lines, *self.tail])
        try:
            ast.parse(out)
        except SyntaxError as exc:  # pragma: no cover - a bug in this module
            raise ChainError(f"the merged file does not parse: {exc}") from exc
        return out


def _comment_blocks(lines: list[str], first: int, last: int) -> list[tuple[int, int]]:
    """The runs of comment lines among lines ``first`` to ``last`` (1-based, inclusive)."""
    blocks: list[tuple[int, int]] = []
    line = first
    while line <= last:
        if _is_comment(lines[line - 1]):
            end = line
            while end + 1 <= last and _is_comment(lines[end]):
                end += 1
            blocks.append((line, end))
            line = end + 1
        else:
            line += 1
    return blocks


def _blank_above(lines: list[str], line: int) -> int:
    """How many blank lines stand directly above ``line`` (1-based)."""
    count = 0
    while line - 1 - count >= 1 and not lines[line - 2 - count].strip():
        count += 1
    return count


def _lesson_names(plan: Plan, lesson: Lesson, roles: tuple[str, ...]) -> list[Unit]:
    """The library's definitions for the given roles of a lesson, in library order."""
    wanted: set[int] = set()
    for role in roles:
        units = plan.extended(lesson) if role == "extends" else plan.units_of(lesson, role)
        wanted.update(id(unit) for unit in units)
    return [unit for unit in plan.outline.order if id(unit) in wanted]


def _put(
    merge: _Merge,
    source: Outline,
    units: list[Unit],
    *,
    replace: bool,
    notes: list[str],
) -> None:
    """Put the ``source`` versions of ``units`` (definitions of the library) into ``merge``."""
    done: set[str] = set()
    for unit in units:
        name = unit.name
        if name in done or name not in source.units:
            continue
        done.add(name)
        owner = unit.owner_class
        if unit.kind == "class":
            if not merge.has_class(name):
                merge.insert(name, source.name_lines(name))
            continue  # an existing class keeps its statement; its members are merged
        if owner is not None and not merge.has_class(owner):
            if owner in source.classes:
                merge.insert(owner, source.name_lines(owner))
                notes.append(f"the file has no class `{owner}`; the whole class was added")
            continue
        if owner is not None and owner not in merge.outline.classes:
            continue  # the class was added whole a moment ago, with this member in it
        if merge.has(name):
            if replace:
                merge.replace(name, source.name_lines(name))
        else:
            merge.insert(name, source.name_lines(name))


@dataclass
class Result:
    """What a merge command gives back; ``as_json`` is the ``--json`` document."""

    command: str
    chain: str
    lesson: str
    text: str
    notes: list[str] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)

    def as_json(self) -> dict[str, Any]:
        return {
            "ok": True,
            "command": self.command,
            "chain": self.chain,
            "lesson": self.lesson,
            "text": self.text,
            **self.extra,
            "notes": self.notes,
        }


def seed(plan: Plan, lesson: Lesson, base: str | None) -> Result:
    """The file a learner starts ``lesson`` from.

    ``base`` is their accepted file of the previous lesson. This lesson's stubs and
    given definitions are merged into it by name; a name the base already defines is
    left alone. A definition goes where the starter has it: after the nearest
    definition before it that the base also has (and after the learner's own helpers
    that follow that one), under the comment blocks that head it in the starter. So a
    file seeded from the previous lesson's reference is laid out as the starter is.
    Where the starter has no comment line that names the lesson above a new definition,
    one is written: ``# ---- <lesson id> ----`` for a stub, ``# ---- <lesson id>
    (given) ----`` for given code. A definition with nothing before it that the base
    has goes at the end of its class or of the file. With no base, the result is the
    lesson's starter.
    """
    starter = plan.starter_text(lesson)
    result = Result("seed", plan.chain.id, lesson.id, starter)
    result.extra = {"base": base is not None, "parsed": True, "added": []}
    for name in plan.left_out(lesson):
        result.notes.append(
            f"`{name}` is an assignment, so it has no stub: the learner writes it whole"
        )
    if base is None:
        return result
    source = Outline(starter)
    units = _lesson_names(plan, lesson, ("pieces", "extends", "given"))
    try:
        merge = _Merge(base)
        merge.banner = f"# ---- {lesson.id} ----"
        merge.layout, merge.marker = source, lesson.id
        for unit in plan.units_of(lesson, "given"):
            merge.labels.update(dict.fromkeys(unit.names, f"# ---- {lesson.id} (given) ----"))
        _put(merge, source, units, replace=False, notes=result.notes)
        merge.add_imports(source, used_only=True)
        result.text = merge.text()
        result.extra["added"] = merge.inserted
    except (SyntaxError, ChainError) as exc:
        if isinstance(exc, SyntaxError):
            why = f"the base file does not parse (line {exc.lineno}: {exc.msg})"
        else:
            why = "the stubs could not be merged into the base file"
        wanted = {name for unit in units for name in unit.names if name in source.units}
        block: list[str] = []
        for cls in dict.fromkeys(u.owner_class for u in units if u.owner_class):
            if cls not in source.classes or cls in wanted:
                continue
            header = source.classes[cls]
            block += ["", "", *source.lines[header.first - 1 : source.header_end(header.node)]]
            for member in source.members[cls]:
                if member.name in wanted:
                    block += ["", *_indent(source.unit_lines(member), "    ")]
        for unit in source.order:
            if unit.owner_class is None and unit.name in wanted:
                block += ["", "", *source.unit_lines(unit)]
        marker = f"# {lesson.id}: the stubs below were not merged into this file, because "
        marker += "it does not parse. " if isinstance(exc, SyntaxError) else "merging failed. "
        marker += "Move each one into place."
        result.text = "\n".join([base.rstrip("\n"), "", "", marker, *block]) + "\n"
        result.extra.update(parsed=False, added=[n for n in source.units if n in wanted])
        result.notes = [note for note in result.notes if "whole class was added" not in note] + [
            f"{why}; the stubs were appended as text at the end, not merged"
        ]
    return result


def adopt(plan: Plan, lesson: Lesson, text: str) -> Result:
    """``text`` with the lesson's pieces, and what it extends, replaced by the reference's.

    A definition the file lacks is inserted. The lesson's given names are inserted when
    missing and never replaced. Everything else stays as it is.
    """
    source = Outline(plan.reference_text(lesson))
    try:
        merge = _Merge(text)
    except SyntaxError as exc:
        raise ChainError(f"the file does not parse (line {exc.lineno}: {exc.msg})") from exc
    result = Result("adopt", plan.chain.id, lesson.id, text)
    _put(
        merge,
        source,
        _lesson_names(plan, lesson, ("pieces", "extends")),
        replace=True,
        notes=result.notes,
    )
    _put(merge, source, plan.units_of(lesson, "given"), replace=False, notes=result.notes)
    merge.add_imports(source, used_only=True)
    result.text = merge.text()
    result.extra = {"replaced": merge.replaced, "inserted": merge.inserted}
    return result


def blank(plan: Plan, lesson: Lesson, text: str) -> Result:
    """``text`` with the bodies of the lesson's pieces replaced by the stub.

    The learner's own signatures and docstrings stay. A piece the file lacks is
    inserted as the starter's stub.
    """
    try:
        merge = _Merge(text)
    except SyntaxError as exc:
        raise ChainError(f"the file does not parse (line {exc.lineno}: {exc.msg})") from exc
    result = Result("blank", plan.chain.id, lesson.id, text)
    source = Outline(plan.starter_text(lesson))
    blanked: list[str] = []
    skipped: list[str] = []
    missing: list[Unit] = []
    for unit in plan.units_of(lesson, "pieces"):
        if unit.kind == "class":
            if not merge.has(unit.name):
                missing.append(unit)
        elif unit.kind == "value":
            if plan.owner[id(unit)][2]:
                skipped.append(unit.name)
        elif merge.stub(unit.name):
            blanked.append(unit.name)
        elif merge.has(unit.name):
            skipped.append(unit.name)
        else:
            missing.append(unit)
    _put(merge, source, missing, replace=False, notes=result.notes)
    for name in skipped:
        result.notes.append(f"`{name}` is not a function, so it was left as it is")
    result.text = merge.text()
    result.extra = {
        "blanked": list(dict.fromkeys(blanked)),
        "inserted": merge.inserted,
        "skipped": skipped,
    }
    return result


def overlay(reference: str, mutant: str, label: str = "the mutant") -> str:
    """A reference with the definitions of an overlay mutant put over it by name.

    The mutant holds top-level functions and assignments, and classes that hold only
    the members they change. A name the reference lacks is inserted.
    """
    try:
        patch = Outline(mutant)
    except SyntaxError as exc:
        raise ChainError(f"{label} does not parse (line {exc.lineno}: {exc.msg})") from exc
    merge = _Merge(reference)
    known = {id(unit.node) for unit in patch.order}
    for node in patch.tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)) or node is _docstring(patch.tree):
            continue
        if id(node) not in known:
            raise ChainError(
                f"{label}: line {node.lineno} is not a definition; an overlay mutant holds "
                "only functions, assignments, and classes with the members it changes"
            )
    for unit in patch.order:
        if unit.kind == "class":
            if not merge.has(unit.name):
                merge.insert(unit.name, patch.unit_lines(unit))
            continue
        if unit.owner_class is not None and unit.owner_class not in merge.outline.classes:
            continue  # its class is new and was inserted whole
        if unit is not patch.units[unit.name][0]:
            continue  # a second definition of one name went in with the first
        if merge.has(unit.name):
            merge.replace(unit.name, patch.name_lines(unit.name))
        else:
            merge.insert(unit.name, patch.name_lines(unit.name))
    merge.add_imports(patch)
    # The comment lines the mutant opens with (`# BUG: ...`) stay on top.
    head: list[str] = []
    for line in mutant.splitlines():
        if not line.startswith("#"):
            break
        head.append(line)
    return "".join(line + "\n" for line in head) + merge.text()


def starter_leaks(plan: Plan, lesson: Lesson, starter: str) -> list[str]:
    """The names of this lesson that ``starter`` gives away: a piece, or a function the
    lesson extends, whose body is more than the stub; a function the lesson extends in
    hand-off lines that differs from the previous lesson's reference (where those lines
    are stub lines); a piece that is an assignment."""
    try:
        outline = Outline(starter)
    except SyntaxError:
        return []
    leaks = [
        name
        for name in plan.stubbed(lesson)
        if any(not is_stub(unit.node) for unit in outline.units.get(name, []))
    ]
    handed = plan.handed(lesson)
    if handed:
        before = Outline(plan.reference_text(plan.chain.lessons[lesson.index - 1]))
        leaks += [
            name
            for name in handed
            if name in outline.units and outline.name_lines(name) != before.name_lines(name)
        ]
    return leaks + [name for name in plan.left_out(lesson) if name in outline.units]


def mutant_solution(problem: Any, mutant: Path, directory: Path) -> Path:
    """Write the lesson's reference with an overlay mutant applied; return the file.

    ``problem`` is the chain lesson's ``Problem``. The file is named after the mutant,
    so a traceback names it.
    """
    try:
        reference = problem.reference_path(FRAMEWORK).read_text(encoding="utf-8")
        text = overlay(reference, mutant.read_text(encoding="utf-8"), f"mutants/{mutant.name}")
    except OSError as exc:
        raise ChainError(f"cannot apply mutants/{mutant.name}: {exc}") from exc
    except SyntaxError as exc:
        raise ChainError(f"reference/{FRAMEWORK}.py does not parse: {exc}") from exc
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / mutant.name
    path.write_text(text, encoding="utf-8")
    return path


# -- building the committed files --------------------------------------------------------


@dataclass
class BuiltFile:
    path: Path
    text: str
    #: written | unchanged | stale (differs, check mode) | missing (absent, check mode)
    status: str = "unchanged"


def build(
    root: Path,
    chain: Chain,
    *,
    check: bool = False,
    out: Path | None = None,
    only: str | None = None,
) -> tuple[list[BuiltFile], list[str]]:
    """Write (or with ``check`` compare) the reference and starter of every lesson.

    Files go to each lesson's problem directory, or to ``<out>/<lesson id>/`` for every
    lesson of the chain when ``out`` is given. Returns the files and the lessons that
    have no problem directory yet.
    """
    plan = Plan(chain)
    plan._require()
    directories = lesson_dirs(root, chain)
    files: list[BuiltFile] = []
    absent: list[str] = []
    for lesson in chain.lessons:
        if only is not None and lesson.id != only:
            continue
        if out is not None:
            directory = out / lesson.id
        elif lesson.id in directories:
            directory = directories[lesson.id]
        else:
            absent.append(lesson.id)
            continue
        for kind, text in (
            ("reference", plan.reference_text(lesson)),
            ("starter", plan.starter_text(lesson)),
        ):
            built = BuiltFile(directory / kind / f"{FRAMEWORK}.py", text)
            try:
                current: str | None = built.path.read_text(encoding="utf-8")
            except OSError:
                current = None
            if current == text:
                built.status = "unchanged"
            elif check:
                built.status = "missing" if current is None else "stale"
            else:
                built.path.parent.mkdir(parents=True, exist_ok=True)
                built.path.write_text(text, encoding="utf-8")
                built.status = "written"
            files.append(built)
    return files, absent


def describe(root: Path, chain: Chain) -> dict[str, Any]:
    """The ``learnai chain show --json`` document."""
    directories = lesson_dirs(root, chain)
    try:
        errors = Plan(chain).errors
    except ChainError as exc:
        errors = [str(exc)]
    return {
        "ok": not errors,
        "chain": chain.id,
        "module": chain.module,
        "library": str(chain.library_path),
        "manifest": str(chain.manifest_path),
        "lessons": [
            {
                "id": lesson.id,
                "order": lesson.order,
                "title": lesson.title,
                "problem_dir": str(directories[lesson.id]) if lesson.id in directories else None,
                "previous": chain.lessons[lesson.index - 1].id if lesson.index else None,
                "pieces": list(lesson.pieces),
                "extends": list(lesson.extends),
                "given": list(lesson.given),
            }
            for lesson in chain.lessons
        ],
        "errors": errors,
    }

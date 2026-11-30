"""Tests for dyad-overlap, a lesson of the chain `dyad` (the computing group).

The three checks are compared with what PyTorch decides for a tensor with the same
shape, strides, and offset over a storage of the same size:

    _is_non_overlapping_and_dense(t)    torch._debug_has_internal_overlap(t) == 0 ("no")
    _check_no_internal_overlap(t)       raises exactly when that answer is 1 ("yes"), which
                                        is also when PyTorch refuses t.add_(0)
    _check_no_partial_overlap(dst, src) raises exactly when PyTorch refuses dst.copy_(src)

PyTorch can only be asked about a pair of one shape, and it cannot hold a record of
10**12 elements. For those the expected answer comes from `partial` below, the rule of
the statement, which every case also checks against PyTorch wherever PyTorch can answer.
For two tensors of different shapes over one block with equal strides (`v.view(6, 1)`
and its `.mT`, both with strides (1, 1) in PyTorch 2.15) the rule is PyTorch's source:
`get_overlap_status` compares the strides and nothing else.

Only the exception type is compared. A stub's NotImplementedError is never an answer.
Tensors with no elements are passed to all three functions: PyTorch calls each of them
dense, whatever its strides are.

The case `records_only` runs each check under a budget of executed Python lines
(`sys.settrace`), so that a check that walks 10**12 cells fails at once with the rule
and not after the time limit.

Which case is written for which mutant:
    dense_is_contiguous, dense_allows_gaps          worked_example, dense_layouts
    dense_counts_size_one_axes                      dense_layouts
    internal_refuses_size_one_axis                  internal_layouts
    internal_refuses_everything_not_dense           worked_example, internal_layouts
    internal_by_storage_size                        worked_example, internal_layouts
    partial_equal_blocks_pass                       worked_example, partial_pairs
    partial_equal_blocks_by_shape                   partial_pairs (a square tensor and its transpose)
    partial_only_input_behind                       partial_pairs
    partial_touching_blocks                         worked_example, partial_pairs
    partial_without_dense_test                      worked_example, partial_pairs
    partial_ignores_storage, partial_empty_counts   partial_pairs
    partial_equal_blocks_need_equal_shapes          partial_pairs
    empty_tested_by_strides                         empty_tensors
    dense_by_walking_cells                          records_only
"""

import itertools
import math
import random
import sys

import torch

from learnai.judge import case, check
from learnai.kit import dyadcheck as dc

DENSE = (
    "a tensor is non-overlapping and dense when its axes of size 2 or more, taken in "
    "order of their strides, have the strides 1, then the previous stride times the "
    "previous size; axes of size 1 are left out"
)
INTERNAL = (
    "_check_no_internal_overlap raises RuntimeError when the tensor has elements and an "
    "axis of size 2 or more has stride 0, and returns None for every other tensor, also "
    "for one whose elements share cells in a way the record does not show (too hard)"
)
PARTIAL = (
    "_check_no_partial_overlap(dst, src) passes when the storages differ, when either "
    "tensor has no elements, and when either is not dense; two dense tensors are the "
    "blocks [offset, offset + numel): equal blocks pass exactly when the strides tuples "
    "are equal, whatever the shapes, and different blocks pass only when they share no cell"
)
EMPTY = (
    "a tensor with no elements is non-overlapping and dense whatever its strides are, and "
    "has no internal overlap, as in PyTorch"
)
RECORDS = "the checks read the shape, the strides, the offset, and the storage, and visit no cell"
BUDGET = 20_000  # executed Python lines allowed to one check in `records_only`


class Walked(BaseException):
    """A check used up its budget of executed lines. Not an Exception, so that an
    `except Exception` in the library does not swallow it."""


def budgeted(call, what):
    """`call()` under a budget of executed Python lines: a check that walks cells is
    stopped and fails with the rule, where it would otherwise run into the time limit."""
    left = BUDGET

    def tracer(frame, event, arg):
        nonlocal left
        if event == "line":
            left -= 1
            if left < 0:
                raise Walked
        return tracer

    previous = sys.gettrace()
    sys.settrace(tracer)
    try:
        return call()
    except Walked:
        failed = True
    finally:
        sys.settrace(previous)
    check.that(
        not failed,
        f"{what}: stopped after {BUDGET:,} executed lines with no answer, for a record of 10**12 "
        f"elements; {RECORDS}",
    )
    return None


def record(t):
    """Shape, strides, and offset of a dyad or torch tensor, as a message shows them."""
    return f"shape {tuple(t.shape)}, strides {tuple(t.stride())}, offset {t.storage_offset()}"


def cells(t):
    """The storage position of every element in row-major order (small tensors only)."""
    shape, strides, offset = tuple(t.shape), tuple(t.stride()), t.storage_offset()
    if math.prod(shape) > 40:
        return "(more than 40 elements)"
    return [
        offset + sum(i * s for i, s in zip(index, strides, strict=True))
        for index in itertools.product(*map(range, shape))
    ]


def dense(shape, strides):
    """The statement's test."""
    if 0 in shape:
        return True
    expected = 1
    for stride, size in sorted((s, n) for n, s in zip(shape, strides, strict=True) if n >= 2):
        if stride != expected:
            return False
        expected *= size
    return True


def partial(a, b, same_storage):
    """The statement's three steps. `a` and `b` are (shape, strides, offset)."""
    (sa, ka, oa), (sb, kb, ob) = a, b
    na, nb = math.prod(sa), math.prod(sb)
    if not same_storage or na == 0 or nb == 0:
        return False
    if not (dense(sa, ka) and dense(sb, kb)):
        return False
    if (oa, oa + na) == (ob, ob + nb):
        return tuple(ka) != tuple(kb)
    return oa < ob + nb and ob < oa + na


def triple(t):
    return tuple(t.shape), tuple(t.stride()), t.storage_offset()


def outcome(call):
    """What a check did: ("returns", value) or ("raises", the error)."""
    try:
        return "returns", call()
    except NotImplementedError:
        raise
    except Exception as error:  # noqa: BLE001
        return "raises", error


def shown(result):
    kind, value = result
    if kind == "raises":
        return f"{type(value).__name__}: {' '.join(str(value).split())[:90]}"
    return f"the return value {value!r}"


def check_refusal(result, refused, what, rule, detail):
    """A check raised RuntimeError exactly when `refused`, and returned None otherwise."""
    kind, value = result
    if refused:
        check.that(
            kind == "raises" and isinstance(value, RuntimeError),
            f"{what}: expected RuntimeError, got {shown(result)}; {rule}",
            detail,
        )
    else:
        check.that(
            kind == "returns" and value is None,
            f"{what}: expected no error and the return value None, got {shown(result)}; {rule}",
            detail,
        )


def check_dense(dd, d, t, what, rule=DENSE):
    want = torch._debug_has_internal_overlap(t) == 0
    check.that(want is dense(*triple(t)[:2]), f"the test is wrong about {what}")
    got = dd._is_non_overlapping_and_dense(d)
    check.that(
        got is want,
        f"_is_non_overlapping_and_dense({what}): expected {want}, got {got!r}; {rule}",
        f"{what}\n  {record(d)}\n  cells of its elements in row-major order: {cells(d)}\n",
    )


def check_internal(dd, d, t, what, rule=INTERNAL):
    refused = torch._debug_has_internal_overlap(t) == 1
    pytorch = outcome(lambda: t.add_(0))
    check.that((pytorch[0] == "raises") is refused, f"the test is wrong about {what}")
    detail = (
        f"{what}\n  {record(d)}\n  cells of its elements in row-major order: {cells(d)}\n"
        f"  PyTorch {'refuses' if refused else 'allows'} an in-place add to this tensor\n"
    )
    result = outcome(lambda: dd._check_no_internal_overlap(d))
    check_refusal(result, refused, f"_check_no_internal_overlap({what})", rule, detail)


def check_partial(dd, dst, src, what):
    """`dst` and `src` are (dyad, torch) pairs. PyTorch decides when the shapes agree."""
    (da, ta), (db, tb) = dst, src
    refused = partial(triple(ta), triple(tb), dc.same_storage(ta, tb))
    asked = ta.shape == tb.shape and torch._debug_has_internal_overlap(ta) != 1
    if asked:
        pytorch = outcome(lambda: ta.copy_(tb))
        check.that((pytorch[0] == "raises") is refused, f"the test is wrong about {what}")
    detail = (
        f"{what}\n  dst  {record(da)}, {da.numel()} elements, cells {cells(da)}\n"
        f"  src  {record(db)}, {db.numel()} elements, cells {cells(db)}\n"
        f"  one storage: {da._storage is db._storage}\n"
    )
    if asked:
        detail += f"  PyTorch {'refuses' if refused else 'allows'} dst.copy_(src)\n"
    result = outcome(lambda: dd._check_no_partial_overlap(da, db))
    check_refusal(result, refused, f"_check_no_partial_overlap({what})", PARTIAL, detail)


def named(dd, names, **roots):
    """Evaluate each expression on the dyad roots and on the torch roots."""
    left = {name: pair[0] for name, pair in roots.items()}
    right = {name: pair[1] for name, pair in roots.items()}
    return [(name, eval(name, {"dd": dd}, left), eval(name, {"dd": torch}, right)) for name in names]


def named_pairs(dd, pairs, **roots):
    """[(text, (dyad dst, torch dst), (dyad src, torch src))] for pairs of expressions."""
    out = []
    for first, second in pairs:
        (_, da, ta), (_, db, tb) = named(dd, [first, second], **roots)
        out.append((f"{first}, {second}", (da, ta), (db, tb)))
    return out


def roots(dd, device=None):
    x = (dd.arange(12, device=device).view(3, 4), torch.arange(12).view(3, 4))
    v = (dd.arange(6.0, device=device), torch.arange(6.0))
    row = (dd.arange(3.0, device=device).view(1, 3), torch.arange(3.0).view(1, 3))
    return {"x": x, "v": v, "row": row}


WITH = "with x = dd.arange(12).view(3, 4), v = dd.arange(6.0), row = dd.arange(3.0).view(1, 3)"

LAYOUTS = [
    "x", "x.mT", "x[1]", "x[:1]", "x[:, 1:3]", "x[:, 0]", "x[::2]", "x[0].expand(2, 4)",
    "x[0].unfold(0, 2, 1)", "x[1, 2]", "x[1:]", "x[:, :1]", "x[:1, ::2]", "x.mT[1:]",
    "x.mT[:, 1:]", "x[:, 1:2].expand(3, 4)", "x[1:2].expand(2, 4)", "x[2].unfold(0, 2, 2)",
    "v.unfold(0, 3, 1)", "v.unfold(0, 2, 3)", "v[::2]", "v[2:3]", "v[2:3].expand(4)",
    "row", "row[0]", "row.mT", "x.view(2, 3, 2).permute(2, 0, 1)", "x.view(2, 3, 2).permute(1, 2, 0)",
    "x.view(2, 3, 2)[:, :, 0]", "x.view(1, 12)[:, 3:7]", "x.view(12, 1)[3:7]", "x.diagonal()",
]  # fmt: skip

PAIRS = [
    ("v[1:]", "v[:-1]"),
    ("v[:-1]", "v[1:]"),
    ("v[:3]", "v[3:]"),
    ("v[3:]", "v[:3]"),
    ("x", "x.mT"),
    ("x.mT", "x"),
    ("x", "x[:]"),
    ("x.mT", "x.mT[:]"),
    ("v", "v[2]"),
    ("v[2]", "v"),
    ("v[2]", "v[3]"),
    ("v[::2]", "v[1::2]"),
    ("v[2::2]", "v[:-2:2]"),
    ("v[::2]", "v[:3]"),
    ("v[:3]", "v[::2]"),
    ("row", "row[0]"),
    ("row[0]", "row"),
    ("row", "row.mT"),
    ("x[1]", "x[:, 1]"),
    ("x[:1]", "x[0]"),
    ("x[1:]", "x[:2]"),
    ("x[:2]", "x[2]"),
    ("x[:2]", "x[1:]"),
    ("x[0]", "x[1]"),
    ("x.mT[1:]", "x[1:]"),
    ("x[:, 1:3]", "x[:, 2:]"),
    ("x[0].expand(2, 4)", "x[:2]"),
    ("x[:2]", "x[0].expand(2, 4)"),
    ("v[:0]", "v"),
    ("v", "v[:0]"),
    ("v[2:2]", "v"),
    ("v", "v[2:2]"),
    ("v[1:4]", "v[4:4]"),
    ("x.view(12)[2:8].view(2, 3)", "x.view(12)[2:8].view(3, 2)"),
    ("x.view(12)[2:8].view(2, 3)", "x.view(12)[2:8].view(3, 2).mT"),
    ("x.view(12)[:6]", "x[:, :2]"),
    # One block, two shapes, and the same strides (1, 1): the strides decide, and the pair passes.
    ("v.view(6, 1)", "v.view(6, 1).mT"),
    ("v.view(6, 1).mT", "v.view(6, 1)"),
    ("x.view(12, 1)", "x.view(12, 1).mT"),
    ("x.view(12)[2:8].view(6, 1).mT", "x.view(12)[2:8].view(6, 1)"),
]


@case("the statement's example: the two tables of tensors and of pairs", public=True)
def worked_example(ctx):
    dd = ctx.solution
    r = roots(dd)
    names = ["x.mT", "x[::2]", "x[0].expand(2, 4)", "x[0].unfold(0, 2, 1)", "x[:, 1:3]",
             "x[1]", "x[:, 0]", "x[:1]", "x[:1].expand(0, 4)"]  # fmt: skip
    for name, d, t in named(dd, names, **r):
        check_dense(dd, d, t, f"{name}) ({WITH}")
        check_internal(dd, d, t, f"{name}) ({WITH}")
    pairs = [("v[1:]", "v[:-1]"), ("v[:3]", "v[3:]"), ("x", "x.mT"), ("x", "x[:]"), ("v", "v[2]"),
             ("v[::2]", "v[1::2]"), ("x[1:]", "x[:2]"), ("x[1]", "x[:, 1]"), ("row", "row[0]"),
             ("v[2::2]", "v[:-2:2]"), ("v.view(6, 1)", "v.view(6, 1).mT")]  # fmt: skip
    for name, dst, src in named_pairs(dd, pairs, **r):
        check_partial(dd, dst, src, f"{name}) ({WITH}")


@case("_is_non_overlapping_and_dense: views of every kind and records built directly", public=True)
def dense_layouts(ctx):
    dd = ctx.solution
    for name, d, t in named(dd, LAYOUTS, **roots(dd)):
        check_dense(dd, d, t, f"{name}) ({WITH}")
    cells12 = list(range(12))
    for shape, strides, offset in [
        ((2, 3), (3, 1), 5), ((2, 3), (1, 2), 5), ((3, 2), (2, 1), 0), ((3, 2), (1, 3), 4),
        ((2, 3), (2, 1), 0), ((2, 3), (1, 3), 0), ((2, 3), (3, 2), 0), ((2, 2), (2, 2), 0),
        ((2, 2), (1, 1), 3), ((2, 3, 2), (6, 2, 1), 0), ((2, 3, 2), (1, 2, 6), 0),
        ((2, 3, 2), (3, 1, 6), 0), ((2, 3, 2), (2, 4, 1), 0), ((2, 3, 2), (6, 1, 3), 0),
        ((1, 4), (9, 1), 7), ((4, 1), (1, 9), 7), ((1, 4), (0, 1), 2), ((1, 4), (1, 2), 2),
        ((1, 1), (5, 0), 11), ((1, 1, 1), (0, 0, 0), 3), ((1, 3, 1, 2), (7, 2, 0, 1), 1),
        ((1, 3, 1, 2), (7, 1, 0, 3), 1), ((4,), (1,), 8), ((4,), (2,), 2), ((4,), (0,), 2),
        ((1,), (0,), 2), ((1,), (5,), 2), ((), (), 9), ((2, 1, 2), (2, 0, 1), 0),
    ]:  # fmt: skip
        d, t = dc.raw_pair(dd, cells12, shape, strides, offset, "int64")
        check_dense(dd, d, t, f"a tensor with {record(t)}")


@case("_check_no_internal_overlap: stride 0 on an axis of 2 or more, and nothing else", public=True)
def internal_layouts(ctx):
    dd = ctx.solution
    for name, d, t in named(dd, LAYOUTS, **roots(dd)):
        check_internal(dd, d, t, f"{name}) ({WITH}")
    cells12 = [float(p) for p in range(12)]
    for shape, strides, offset in [
        ((2, 3), (0, 1), 4), ((2, 3), (3, 0), 4), ((2, 3), (0, 0), 11), ((1, 3), (0, 1), 4),
        ((3, 1), (1, 0), 4), ((1, 1), (0, 0), 4), ((1, 4), (0, 2), 1), ((4,), (0,), 6),
        ((1,), (0,), 6), ((2, 2), (1, 1), 0), ((2, 2), (2, 2), 0), ((3, 2), (2, 3), 0),
        ((2, 3), (1, 1), 2), ((2, 1, 3), (0, 5, 1), 2), ((2, 1, 3), (3, 0, 1), 2),
        ((2, 3, 2), (6, 0, 1), 0), ((), (), 5),
    ]:  # fmt: skip
        d, t = dc.raw_pair(dd, cells12, shape, strides, offset)
        check_internal(dd, d, t, f"a tensor with {record(t)}")
    # A tensor over a storage that has more cells than the tensor has elements.
    big = (dd.zeros(40), torch.zeros(40))
    for name, d, t in named(dd, ["big[:1].expand(5)", "big[7:10].expand(2, 3)", "big[::8]"], big=big):
        check_internal(dd, d, t, f"{name}) (with big = dd.zeros(40)")


@case("_check_no_partial_overlap: dense blocks, layouts that are too hard, other storages", public=True)
def partial_pairs(ctx):
    dd = ctx.solution
    r = roots(dd)
    for name, dst, src in named_pairs(dd, PAIRS, **r):
        check_partial(dd, dst, src, f"{name}) ({WITH}")
    # A square tensor and its transpose: one block, one shape, two strides tuples.
    y = (dd.arange(9.0).view(3, 3), torch.arange(9.0).view(3, 3))
    square = [("y", "y.mT"), ("y.mT", "y"), ("y", "y[:]"), ("y.mT", "y.mT[:]"), ("y[:2]", "y.mT[:2]"),
              ("y[0]", "y.mT[0]")]  # fmt: skip
    for name, dst, src in named_pairs(dd, square, y=y):
        check_partial(dd, dst, src, f"{name}) (with y = dd.arange(9.0).view(3, 3)")
    # One tensor as both arguments, whatever its layout.
    for name, d, t in named(dd, LAYOUTS, **r):
        check_partial(dd, (d, t), (d, t), f"t, t) (with t = {name}, {WITH}")
    # Two storages: nothing is shared, also when the records are equal.
    other = roots(dd)
    for name in ["x", "x.mT", "v[1:]", "v[::2]", "row"]:
        ((_, da, ta),) = named(dd, [name], **r)
        for second in ["x", "v[:-1]", "v", "row[0]", name]:
            ((_, db, tb),) = named(dd, [second], **other)
            check_partial(dd, (da, ta), (db, tb), f"{name}, the tensor {second} of another storage) ({WITH}")


@case("tensors with no elements are dense, whatever their strides are", public=True)
def empty_tensors(ctx):
    dd = ctx.solution
    r = roots(dd)
    names = ["x[:0]", "x[:, :0]", "x[1:1].mT", "x[:1].expand(0, 4)", "x[:, :1].expand(3, 0)",
             "row.expand(0, 3)", "v[2:2]", "v[:1].expand(0)", "x[:0, ::2]"]  # fmt: skip
    for name, d, t in named(dd, names, **r):
        check_dense(dd, d, t, f"{name}) ({WITH}", EMPTY)
        check_internal(dd, d, t, f"{name}) ({WITH}", EMPTY)
    cells12 = [float(p) for p in range(12)]
    for shape, strides, offset in [
        ((0, 3), (3, 1), 0), ((0, 3), (5, 2), 0), ((0, 3), (0, 0), 4), ((3, 0), (0, 5), 2),
        ((0,), (0,), 0), ((0,), (7,), 11), ((2, 0, 3), (0, 0, 0), 0), ((2, 0, 3), (1, 1, 1), 5),
        ((0, 1), (0, 0), 0), ((4, 0), (0, 1), 0),
    ]:  # fmt: skip
        d, t = dc.raw_pair(dd, cells12, shape, strides, offset)
        what = f"a tensor with {record(t)}"
        check_dense(dd, d, t, what, EMPTY)
        check_internal(dd, d, t, what, EMPTY)
        # As dst or src of a pair, an empty tensor shares nothing.
        for name, other_d, other_t in named(dd, ["x", "x.mT", "v[1:]"], **r):
            for dst, src in (((d, t), (other_d, other_t)), ((other_d, other_t), (d, t))):
                result = outcome(lambda dst=dst, src=src: dd._check_no_partial_overlap(dst[0], src[0]))
                check_refusal(result, False, f"_check_no_partial_overlap of {what} and {name} ({WITH})", PARTIAL, "")


def layouts_of_one_storage(dd, rng, device=None):
    """Random views of one 36-cell storage, as (text, dyad, torch): blocks of nine cells in
    several shapes, slices with and without steps, permutations, expanded axes, windows."""
    root, troot = dc.random_pair(dd, rng, (6, 6), device=device)
    views = []
    for _ in range(4):
        if rng.random() < 0.5:
            k = rng.randint(0, 27)
            d, t = root.view(36)[k : k + 9], troot.view(36)[k : k + 9]
            if rng.random() < 0.8:
                d, t = d.view(3, 3), t.view(3, 3)
                if rng.random() < 0.4:
                    d, t = d.mT, t.mT
            views.append((d, t))
            continue
        i, j = rng.randint(0, 3), rng.randint(0, 3)
        index = (slice(i, i + 3), slice(j, j + 3))
        if rng.random() < 0.3:
            index = (slice(i % 2, i % 2 + 6, 2), slice(j, j + 3))
        d, t = root[index], troot[index]
        kind = rng.random()
        if kind < 0.25:
            d, t = d.permute(1, 0), t.permute(1, 0)
        elif kind < 0.4:
            d, t = d[:1].expand(3, 3), t[:1].expand(3, 3)
        elif kind < 0.5:
            d, t = d[:, :1].expand(3, 4), t[:, :1].expand(3, 4)
        elif kind < 0.6:
            d, t = d[0].unfold(0, 2, 1), t[0].unfold(0, 2, 1)
        elif kind < 0.65:
            d, t = d[1, 1], t[1, 1]
        views.append((d, t))
    return views


@case("seeded random views of one storage: each tensor, and each pair of them")
def random_views(ctx):
    dd = ctx.solution
    rng = random.Random(ctx.seed)
    seen = {"dense": 0, "internal": 0, "refused": 0, "allowed": 0}
    for _ in range(60):
        views = layouts_of_one_storage(dd, rng)
        for d, t in views:
            what = f"a view of a 6 by 6 tensor with {record(t)}"
            check_dense(dd, d, t, what)
            check_internal(dd, d, t, what)
            seen["dense"] += torch._debug_has_internal_overlap(t) == 0
            seen["internal"] += torch._debug_has_internal_overlap(t) == 1
        for (da, ta), (db, tb) in itertools.permutations(views, 2):
            what = f"dst, src) (two views of one 6 by 6 tensor: dst with {record(ta)}, src with {record(tb)}"
            refused = partial(triple(ta), triple(tb), True)
            seen["refused" if refused else "allowed"] += 1
            check_partial(dd, (da, ta), (db, tb), what)
    check.that(all(count > 10 for count in seen.values()), f"the test is wrong: too few cases of a kind, {seen}")


@case("records of 10**12 elements: the checks read the record and visit no cell", public=True, time_limit_s=2)
def records_only(ctx):
    dd = ctx.solution
    n = 10**6
    storage = dd.Storage(dd._find_device("python"), dd.float32, values=[0.0] * 8)
    other = dd.Storage(dd._find_device("python"), dd.float32, values=[0.0] * 8)

    def tensor(shape, strides, offset=0, over=storage):
        return dd.Tensor(over, shape, strides, offset)

    for shape, strides in [
        ((n, n), (n, 1)), ((n, n), (1, n)), ((n, n), (n, 2)), ((n, n), (2 * n, 1)), ((n, n), (0, 1)),
        ((n, n), (1, 1)), ((n, 1, n), (n, 0, 1)), ((n, n), (n, 0)), ((n * n,), (1,)), ((n * n,), (3,)),
    ]:  # fmt: skip
        t = tensor(shape, strides)
        what = f"a record with shape {shape} and strides {strides}"
        want = dense(shape, strides)
        got = budgeted(lambda t=t: dd._is_non_overlapping_and_dense(t), f"_is_non_overlapping_and_dense({what})")
        check.that(got is want, f"_is_non_overlapping_and_dense({what}): expected {want}, got {got!r}; {DENSE}")
        refused = any(size > 1 and stride == 0 for size, stride in zip(shape, strides, strict=True))
        name = f"_check_no_internal_overlap({what})"
        result = budgeted(lambda t=t: outcome(lambda: dd._check_no_internal_overlap(t)), name)
        check_refusal(result, refused, name, INTERNAL, "")
    block, turned = ((n, n), (n, 1)), ((n, n), (1, n))
    for a, oa, b, ob, over in [
        (block, 0, block, 0, storage), (block, 0, turned, 0, storage), (block, 0, block, 5, storage),
        (block, 5, block, 0, storage), (block, 0, block, n * n, storage), (block, n * n, block, 0, storage),
        (block, 0, block, n * n - 1, storage), (block, 0, turned, 5, other), (block, 0, block, 5, other),
        (block, 0, ((n, n), (n, 2)), 5, storage), (((n, n), (0, 1)), 0, block, 5, storage),
        (block, 7, ((n * n,), (1,)), 7, storage), (block, 7, ((1, n, n), (9, n, 1)), 7, storage),
    ]:  # fmt: skip
        dst, src = tensor(*a, oa), tensor(*b, ob, over)
        refused = partial((*a, oa), (*b, ob), over is storage)
        what = (
            f"dst, src) (dst with shape {a[0]}, strides {a[1]}, offset {oa}; src with shape "
            f"{b[0]}, strides {b[1]}, offset {ob}, over {'the same' if over is storage else 'another'} storage"
        )
        name = f"_check_no_partial_overlap({what})"
        result = budgeted(lambda dst=dst, src=src: outcome(lambda: dd._check_no_partial_overlap(dst, src)), name)
        check_refusal(result, refused, name, PARTIAL, "")


@case("on a device with opaque buffers and on one that counts calls: no device call at all")
def devices(ctx):
    dd = ctx.solution
    for device in (dc.opaque_device(dd), dc.counting_device(dd)):
        r = roots(dd, device)
        tensors = named(dd, LAYOUTS, **r)
        pairs = named_pairs(dd, PAIRS, **r)
        if hasattr(device, "reset"):
            device.reset()
        for name, d, t in tensors:
            check_dense(dd, d, t, f"{name}) ({WITH}, on the {device.name} device")
            check_internal(dd, d, t, f"{name}) ({WITH}, on the {device.name} device")
        for name, dst, src in pairs:
            check_partial(dd, dst, src, f"{name}) ({WITH}, on the {device.name} device")
        if hasattr(device, "calls"):
            made = {name: count for name, count in device.calls.items() if count}
            check.that(not made, f"device calls made by the three checks: expected none, got {made}; {RECORDS}")

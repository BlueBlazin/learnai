"""Tests for dyad-gather, a lesson of the chain `dyad` (the computing group).

`x.gather(dim, index)` and `x.index_select(dim, index)` are run on the same tensors in
dyad and in PyTorch and compared exactly on shape, dtype, and values. Each result must
be a new contiguous tensor that owns a storage of exactly its elements, on the device of
`x`.

`_positions_along`, which `dyad-scatter` calls by name, is tested directly before each
`gather`, so that a failure names the part that went wrong. Its expected result is what
PyTorch gathers from a tensor that holds its own storage positions:
`arange(n).as_strided(shape, strides, offset).gather(dim, index)`.

Errors are compared by kind with PyTorch's: for an element of `index` out of range
`index_select` raises IndexError or RuntimeError by PyTorch's rule, and the tests expect
the one PyTorch raises. An `index` on another device than `x` raises RuntimeError, which
PyTorch does too (run on its MPS device).

Which case is written for which mutant:
    gather_reads_along_the_last_axis, negative_dim_not_wrapped   worked_example, every_axis
    other_axes_sized_like_x                                      worked_example, every_axis
    positions_ignore_the_offset, positions_of_a_contiguous_tensor  worked_example, views
    negative_index_wraps, index_not_checked                      errors
    larger_index_not_refused, rank_not_checked                   errors
    index_select_is_x_index, index_select_takes_a_grid           errors
    index_select_along_axis_zero                                 select_slices
    index_select_returns_a_view                                  new_tensors
    gathers_on_the_host                                          kernel_calls
    empty_index_checked, zero_d_refused                          zero_d_and_empty
    index_select_always_index_error, error_argument_ignored      errors
    devices_not_compared                                         devices
"""

import random

import torch

from learnai.judge import case, check
from learnai.kit import dyadcheck as dc

NAMES = ("float32", "float64", "int64", "bool")

GATHER = (
    "the result of gather has the shape of index, and its element at (i0, ..., ik) is the "
    "element of x at the same coordinates with the one on axis dim replaced by "
    "index[i0, ..., ik]"
)
POSITIONS = (
    "the position of a gathered element is offset + index * strides[dim] + the sum over "
    "the other axes d of i_d * strides[d], with the offset and strides of x; i_d runs over "
    "axis d of index, which may be smaller than x there"
)
SELECT = (
    "index_select(dim, index) returns x with len(index) slices on axis dim, slice i being "
    "slice index[i] of x: the elements of x[:, index] for dim 1"
)
COPY = (
    "gather and index_select return a new contiguous tensor that owns a storage of exactly "
    "its elements, with the dtype and device of x; neither returns a view"
)
RANGE = (
    "gather and index_select do not wrap a negative index: an element of index outside "
    "[0, size) raises, also when the cell it would reach lies inside the storage; gather "
    "raises RuntimeError, and index_select raises IndexError, except RuntimeError when x has "
    "two or more axes and either dim is axis 1 or x has no elements"
)
ONE = (
    "a 0-d x and a 0-d index each count as one axis of one element, and the result of "
    "gather has the shape of index; index_select of a 0-d x takes an index of exactly one "
    "0 and returns a 0-d tensor"
)
EMPTY = (
    "gather with an index that has no elements returns a tensor of the shape of index "
    "without checking the dtype, the number of axes, or the sizes of index; dim and the "
    "device are still checked"
)
ERROR_CLASS = (
    "_positions_along(t, dim, index, name, error) raises the class error for a dtype of "
    "index that is not int64 and for an element outside [0, size), and RuntimeError for an "
    "index with another number of axes than t or larger than t off dim"
)
TYPES = "gather and index_select raise TypeError for an index that is not a tensor"
DEVICE = (
    "gather and index_select raise RuntimeError for an index on another device than x, "
    "whatever the number of axes of x, as PyTorch does"
)
ERRORS = (
    "gather raises RuntimeError when index and x differ in the number of axes, when index "
    "is larger than x on an axis other than dim, when the dtype of index is not int64, and "
    "when an element is outside [0, size); a dim out of range raises IndexError"
)
SELECT_ERRORS = (
    "index_select raises IndexError for a dim out of range and for an index with two or "
    "more axes, and RuntimeError when the dtype of index is not int64 and for a 0-d x with "
    "an index of another length than 1"
)
COST = (
    "one take kernel call gathers the elements and nothing is downloaded; the host reads at "
    "most two single elements in gather (the bounds of index) and four in index_select"
)


def numbers(rng, n, dtype):
    """Distinct values where the dtype allows it, so that a wrong cell shows."""
    if dtype == "bool":
        return [rng.random() < 0.5 for _ in range(n)]
    start = rng.randint(-20, 20)
    order = list(range(start, start + n))
    rng.shuffle(order)
    return order if dtype == "int64" else [v / 4 for v in order]


def make(dd, rng, shape, dtype="float32", device=None, layout="strided"):
    build = dc.random_pair if layout == "plain" else dc.strided_pair
    return build(dd, rng, tuple(shape), dtype, device, draw=numbers)


def below(size):
    """A `draw` for index tensors: elements in [0, size)."""
    return lambda rng, n, dtype: [rng.randrange(size) for _ in range(n)]


def ix(dd, data, device=None, dtype="int64"):
    return dc.pair(dd, data, dtype, device)


def text(x):
    name = str(x.dtype).removeprefix("torch.")
    if x.dim() == 0:
        return f"a 0-d {name} tensor"
    return f"({name}, shape {tuple(x.shape)}, strides {tuple(x.stride())}, offset {x.storage_offset()})"


def index_text(t):
    if t.numel() <= 8 and t.is_contiguous():
        name = "" if t.dtype == torch.int64 else f", dtype={str(t.dtype).removeprefix('torch.')}"
        return f"tensor({t.tolist()}{name})"
    return text(t)


def cells_of(x):
    """A torch tensor laid out like `x` whose elements are their own storage positions."""
    d, t = x
    return torch.arange(d._storage.size).as_strided(tuple(t.shape), tuple(t.stride()), t.storage_offset())


def check_positions(dd, x, dim, index, what, rule=None):
    rule = rule or POSITIONS
    want = cells_of(x).gather(dim, index[1])
    label = f"_positions_along(x, {dim}, index, 'index') for {what}"
    try:
        got = dd._positions_along(x[0], dim, index[0], "index")
    except NotImplementedError:
        raise
    except Exception as error:  # noqa: BLE001
        check.that(False, f"{label}: raised {type(error).__name__}: {error}; {rule}")
    dc.check(got, want, label, dd=dd, exact=True, rule=rule)
    home = x[0]._storage.device
    check.that(
        got._storage.device is home,
        f"device of {label}: expected the device of x ({home.name}), got {got._storage.device.name}; {POSITIONS}",
    )


def check_new(dd, got, x, what):
    check.that(
        got is not x[0] and got._storage is not x[0]._storage,
        f"shared storage after {what}: expected a new storage, got a view of the storage of x; {COPY}",
    )
    dc.check_fresh(got, what, COPY)
    home = x[0]._storage.device
    check.that(
        got._storage.device is home,
        f"device after {what}: expected the device of x ({home.name}), got {got._storage.device.name}; {COPY}",
    )


def gather(dd, x, dim, index, rule=GATHER, name="x", parts=True):
    """`x.gather(dim, index)` in both libraries. Returns the pair, or None when both raise."""
    what = f"{name}.gather({dim}, index) with {name} = {text(x[1])} and index = {index_text(index[1])}"
    try:
        x[1].gather(dim, index[1])
    except Exception:  # noqa: BLE001
        dc.both(lambda: x[0].gather(dim, index[0]), lambda: x[1].gather(dim, index[1]), what, rule)
        return None
    if parts:
        check_positions(dd, x, dim % max(x[1].dim(), 1), index, what, ONE if rule is ONE else None)
    got, want = dc.both(lambda: x[0].gather(dim, index[0]), lambda: x[1].gather(dim, index[1]), what, rule)
    dc.check(got, want, what, dd=dd, exact=True, rule=rule)
    check_new(dd, got, x, what)
    return got, want


def select(dd, x, dim, index, rule=SELECT, name="x"):
    """`x.index_select(dim, index)` in both libraries. Returns the pair, or None when both raise."""
    what = f"{name}.index_select({dim}, index) with {name} = {text(x[1])} and index = {index_text(index[1])}"
    result = dc.both(
        lambda: x[0].index_select(dim, index[0]), lambda: x[1].index_select(dim, index[1]), what, rule
    )
    if result is None:
        return None
    got, want = result
    dc.check(got, want, what, dd=dd, exact=True, rule=rule)
    check_new(dd, got, x, what)
    return result


def expect(dd, call, kinds, what, rule):
    """`call()` must raise one of `kinds` (and not NotImplementedError)."""
    try:
        call()
    except NotImplementedError:
        raise
    except Exception as error:  # noqa: BLE001
        names = " or ".join(kind.__name__ for kind in kinds)
        check.that(isinstance(error, kinds), f"{what}: expected {names}, got {type(error).__name__}: {error}; {rule}")
        return
    check.that(False, f"{what}: expected {' or '.join(kind.__name__ for kind in kinds)}, got a result; {rule}")


def select_refuses(dd, x, dim, index, name="x"):
    """An element of `index` out of range: the kind of error PyTorch raises for this `x` and `dim`."""
    ran = select(dd, x, dim, index, RANGE, name)
    check.that(ran is None, f"the test is wrong: PyTorch accepts {name}.index_select({dim}, {index[1].tolist()})")


@case("the statement's examples: positions by arithmetic, one element per element of index", public=True)
def worked_example(ctx):
    dd = ctx.solution
    x = dc.pair(dd, dc.nest(list(range(12)), (3, 4)), "int64")  # dd.arange(12).view(3, 4)
    gather(dd, x, 1, ix(dd, [[2], [0], [3]]))
    gather(dd, x, 0, ix(dd, [[2, 0, 0, 1]]))
    gather(dd, x, 1, ix(dd, [[3, 3], [0, 1]]))
    gather(dd, (x[0].mT, x[1].mT), 1, ix(dd, [[2], [0]]), POSITIONS, name="x.mT")
    gather(dd, (x[0][1:, ::2], x[1][1:, ::2]), 0, ix(dd, [[1, 0]]), POSITIONS, name="x[1:, ::2]")
    ran = gather(dd, x, 1, ix(dd, [[-1]]), RANGE)
    check.that(ran is None, "the test is wrong: PyTorch accepts a negative index in gather")
    select(dd, x, 1, ix(dd, [2, 0, 3]))
    select(dd, x, 0, ix(dd, 1))
    select(dd, x, 0, ix(dd, [2, 2]))
    gather(dd, (x[0][0], x[1][0]), 0, ix(dd, 3), ONE, name="x[0]")
    # The check of the statement: the same three numbers, as a column for gather and as a list.
    column = ix(dd, [[2], [0], [3]])
    got, _ = gather(dd, x, 1, column)
    check.that(tuple(got.shape) == (3, 1), f"shape of x.gather(1, index) for an index of shape (3, 1): got {tuple(got.shape)}; {GATHER}")
    got, _ = select(dd, x, 1, (column[0].view(3), column[1].view(3)))
    check.that(tuple(got.shape) == (3, 3), f"shape of x.index_select(1, index.view(3)): got {tuple(got.shape)}; {SELECT}")
    # The use in a loss: the log-probability of each row's target.
    logp = dc.pair(dd, [[-0.25, -2.5, -4.0], [-1.25, -0.75, -1.5]], "float32")
    targets = ix(dd, [0, 2])
    gather(dd, logp, 1, (targets[0].view(2, 1), targets[1].view(2, 1)), name="logp")


@case("gather along every axis, also a negative dim, with an index smaller than x on the other axes", public=True)
def every_axis(ctx):
    dd = ctx.solution
    rng = random.Random(ctx.seed)
    for shape in [(5,), (3, 4), (1, 4), (3, 1), (2, 3, 4), (1, 3, 4), (2, 1, 4), (2, 3, 1)]:
        for dtype in NAMES if len(shape) < 3 else ("float32", "int64"):
            x = make(dd, rng, shape, dtype, layout="plain")
            for dim in range(-len(shape), len(shape)):
                size = shape[dim]
                # The shape of x with another size on dim, then smaller on the other axes.
                full = list(shape)
                full[dim] = rng.choice([1, 2, size + 2])
                small = [rng.randint(1, n) for n in shape]
                small[dim] = rng.randint(1, 3)
                for index_shape in (full, small):
                    index = dc.random_pair(dd, rng, index_shape, "int64", draw=below(size))
                    gather(dd, x, dim, index)
    # An index without elements, of a shape that an index with elements could have.
    x = make(dd, rng, (3, 4), "float32", layout="plain")
    for index_shape, dim in [((3, 0), 1), ((0, 4), 0), ((0, 9), 1), ((2, 0), 0)]:
        index = dc.random_pair(dd, rng, index_shape, "int64")
        gather(dd, x, dim, index)


@case("x and index that are views: strided, offset, and expanded", public=True)
def views(ctx):
    dd = ctx.solution
    rng = random.Random(ctx.seed)
    for shape in [(4,), (3, 5), (1, 5), (2, 3, 4), (2, 1, 4)]:
        for dtype in NAMES:
            x = make(dd, rng, shape, dtype)
            for dim in range(len(shape)):
                index_shape = [rng.randint(1, n) for n in shape]
                index_shape[dim] = 3
                gather(dd, x, dim, dc.random_pair(dd, rng, index_shape, "int64", draw=below(shape[dim])), POSITIONS)
                # The index is a permuted, stepped view with an offset of its own.
                gather(dd, x, dim, dc.strided_pair(dd, rng, index_shape, "int64", draw=below(shape[dim])), POSITIONS)
    # x made by expand, a transpose, a slice with a step, and a row of a matrix.
    base = make(dd, rng, (1, 4), "float32", layout="plain")
    wide = (base[0].expand(3, 4), base[1].expand(3, 4))
    gather(dd, wide, 0, ix(dd, [[2, 0, 1, 1], [0, 0, 2, 2]]), POSITIONS, name="b.expand(3, 4)")
    gather(dd, wide, 1, ix(dd, [[3, 3, 0], [1, 2, 0], [0, 0, 0]]), POSITIONS, name="b.expand(3, 4)")
    x = make(dd, rng, (3, 5), "int64", layout="plain")
    for (d, t), name in [((x[0].mT, x[1].mT), "x.mT"), ((x[0][::2, 1:], x[1][::2, 1:]), "x[::2, 1:]")]:
        for dim in (0, 1):
            index = dc.random_pair(dd, rng, (2, 2), "int64", draw=below(t.shape[dim]))
            gather(dd, (d, t), dim, index, POSITIONS, name=name)
    gather(dd, (x[0][1], x[1][1]), 0, ix(dd, [4, 0, 0, 2, 4, 1]), POSITIONS, name="x[1]")
    # An index made by expand: one row of numbers under every row.
    row = ix(dd, [[4, 0, 2]])
    gather(dd, x, 1, (row[0].expand(3, 3), row[1].expand(3, 3)), POSITIONS)


@case("index_select picks whole slices along every axis: repeats, a 0-d index, no index at all", public=True)
def select_slices(ctx):
    dd = ctx.solution
    rng = random.Random(ctx.seed)
    for shape in [(5,), (3, 4), (1, 4), (3, 1), (2, 3, 4), (2, 1, 4)]:
        for dtype in NAMES if len(shape) < 3 else ("float32", "bool"):
            for layout in ("plain", "strided"):
                x = make(dd, rng, shape, dtype, layout=layout)
                for dim in range(-len(shape), len(shape)):
                    size = shape[dim]
                    select(dd, x, dim, dc.random_pair(dd, rng, (5,), "int64", draw=below(size)))
                    select(dd, x, dim, ix(dd, rng.randrange(size)))  # 0-d: one slice
    x = make(dd, rng, (3, 4), "float32")
    select(dd, x, 0, dc.random_pair(dd, rng, (0,), "int64"))
    select(dd, x, 1, dc.random_pair(dd, rng, (0,), "int64"))
    # An index that is a stepped view, and one made by expand.
    wide = ix(dd, [3, 9, 0, 9, 3, 9])
    select(dd, x, 1, (wide[0][::2], wide[1][::2]))
    one = ix(dd, [2])
    select(dd, x, 0, (one[0].expand(4), one[1].expand(4)))
    base = make(dd, rng, (1, 4), "int64", layout="plain")
    select(dd, (base[0].expand(3, 4), base[1].expand(3, 4)), 0, ix(dd, [2, 0]), name="b.expand(3, 4)")


@case("errors: a negative or too large index, the shape and dtype of index, a dim out of range", public=True)
def errors(ctx):
    dd = ctx.solution
    rng = random.Random(ctx.seed)
    x = make(dd, rng, (3, 4), "float32", layout="plain")
    for dim, data, dtype, rule in [
        (1, [[-1]], "int64", RANGE), (1, [[4]], "int64", RANGE), (0, [[3, 0, 0, 0]], "int64", RANGE),
        (0, [[0, -3, 0, 0]], "int64", RANGE), (1, [[0, 1], [3, 4], [0, 0]], "int64", RANGE),
        (1, [0, 1], "int64", ERRORS), (1, [[[0]]], "int64", ERRORS), (0, [0, 1, 2, 0], "int64", ERRORS),
        (1, [[0], [1], [2], [0]], "int64", ERRORS), (0, [[0, 1, 2, 0, 1]], "int64", ERRORS),
        (1, [[0.0]], "float32", ERRORS), (0, [[1.0, 2.0]], "float64", ERRORS), (1, [[True]], "bool", ERRORS),
        (2, [[0]], "int64", ERRORS), (-3, [[0]], "int64", ERRORS),
    ]:  # fmt: skip
        ran = gather(dd, x, dim, ix(dd, data, dtype=dtype), rule)
        check.that(ran is None, f"the test is wrong: PyTorch accepts x.gather({dim}, {data})")
    # An index that reaches a cell of the storage outside the view: refused, not read.
    y = make(dd, rng, (4, 5), "int64", layout="plain")
    inner = (y[0][1:3, 1:4], y[1][1:3, 1:4])  # shape (2, 3) inside a storage of 20 cells
    for dim, data in [(1, [[3]]), (1, [[0], [-1]]), (0, [[2, 0, 0]]), (0, [[0, 0, -1]])]:
        ran = gather(dd, inner, dim, ix(dd, data), RANGE, name="y[1:3, 1:4]")
        check.that(ran is None, "the test is wrong: PyTorch accepts an index out of range")
    # An index larger than the view on the other axis, whose positions lie inside the storage.
    for dim, data in [(1, [[0], [1], [2]]), (0, [[0, 1, 0, 1]]), (1, [[0], [0], [0], [0]])]:
        ran = gather(dd, inner, dim, ix(dd, data), ERRORS, name="y[1:3, 1:4]")
        check.that(ran is None, "the test is wrong: PyTorch accepts an index larger than x")
    # _positions_along raises RuntimeError itself, whatever name it is given.
    for dim, data, dtype in [(1, [0, 1], "int64"), (1, [[0], [0], [0], [0]], "int64"), (1, [[4]], "int64"),
                             (0, [[-1]], "int64"), (1, [[0.0]], "float32")]:  # fmt: skip
        index = ix(dd, data, dtype=dtype)[0]
        what = f"_positions_along(x, {dim}, dd.tensor({data}), 'source') with x of shape (3, 4)"
        expect(dd, lambda index=index, dim=dim: dd._positions_along(x[0], dim, index, "source"), (RuntimeError,), what, ERRORS)
    # The fifth argument is the class raised for a wrong dtype and for an element out of range.
    for dim, data, dtype in [(1, [[4]], "int64"), (0, [[-1]], "int64"), (1, [[0.0]], "float32")]:
        index = ix(dd, data, dtype=dtype)[0]
        what = f"_positions_along(x, {dim}, dd.tensor({data}), 'source', IndexError) with x of shape (3, 4)"
        expect(dd, lambda index=index, dim=dim: dd._positions_along(x[0], dim, index, "source", IndexError), (IndexError,), what, ERROR_CLASS)
    what = "_positions_along(x, 1, dd.tensor([0, 1]), 'source', IndexError) with x of shape (3, 4)"
    expect(dd, lambda: dd._positions_along(x[0], 1, dd.tensor([0, 1]), "source", IndexError), (RuntimeError,), what, ERROR_CLASS)
    # index_select: IndexError, except on axis 1 of a tensor with two or more axes, and
    # except when x has two or more axes and no elements.
    for dim, data in [(1, [-1]), (1, [4]), (0, [0, 3]), (0, [2, -3]), (0, -1), (1, 4), (-1, [4]), (-2, [3])]:
        select_refuses(dd, x, dim, ix(dd, data))
    line = make(dd, rng, (5,), "float32")
    cube = make(dd, rng, (2, 3, 4), "int64")
    for target, name, dim, data in [
        (line, "v", 0, [5]), (line, "v", 0, [0, -1]), (line, "v", -1, 5), (cube, "c", 0, [2]), (cube, "c", 1, [3]),
        (cube, "c", 2, [4]), (cube, "c", -1, [0, -1]), (cube, "c", -2, [-1]), ((x[0].mT, x[1].mT), "x.mT", 0, [4]),
        ((x[0].mT, x[1].mT), "x.mT", 1, [3]), (blank(dd, (0, 4)), "e", 0, [0]), (blank(dd, (0, 4)), "e", 1, [4]),
        (blank(dd, (2, 0, 4)), "e", 2, [4]), (blank(dd, (2, 0, 4)), "e", 0, [2]), (blank(dd, (0,)), "e", 0, [0]),
    ]:  # fmt: skip
        select_refuses(dd, target, dim, ix(dd, data), name=name)
    # An index that is not a tensor.
    for shown, call in [
        ("x.gather(0, [[0]])", lambda v, m: v.gather(0, [[0]])), ("x.gather(1, None)", lambda v, m: v.gather(1, None)),
        ("x.gather(0, 1)", lambda v, m: v.gather(0, 1)), ("x.index_select(0, [0])", lambda v, m: v.index_select(0, [0])),
        ("x.index_select(1, 2)", lambda v, m: v.index_select(1, 2)),
    ]:  # fmt: skip
        ran = dc.both(lambda call=call: call(x[0], dd), lambda call=call: call(x[1], torch), f"{shown} with x of shape (3, 4)", TYPES)
        check.that(ran is None, f"the test is wrong: PyTorch accepts {shown}")
    for dim, data, dtype in [
        (1, [[0, 1]], "int64"), (0, [[0], [1]], "int64"), (1, [[[2]]], "int64"), (1, [0.0], "float32"),
        (0, [1.0, 2.0], "float64"), (1, [True, False], "bool"), (2, [0], "int64"), (-3, [0], "int64"),
    ]:  # fmt: skip
        ran = select(dd, x, dim, ix(dd, data, dtype=dtype), SELECT_ERRORS)
        check.that(ran is None, f"the test is wrong: PyTorch accepts x.index_select({dim}, {data})")
    for dim, data in [(1, [3]), (1, [0, -1]), (0, [2]), (0, [-2])]:
        select_refuses(dd, inner, dim, ix(dd, data), name="y[1:3, 1:4]")


def blank(dd, shape, dtype="float32"):
    """A tensor of `shape` with a 0 in it, in both libraries."""
    return dc.random_pair(dd, random.Random(0), shape, dtype)


@case("0-d tensors count as one element, and an index with no elements is not checked", public=True)
def zero_d_and_empty(ctx):
    dd = ctx.solution
    rng = random.Random(ctx.seed)
    s = dc.pair(dd, 5.5)
    v = make(dd, rng, (4,), "int64")
    x = make(dd, rng, (3, 4), "float32")
    # gather: a 0-d x is one element, a 0-d index gives a 0-d result.
    for target, name, dim, data in [
        (s, "s", 0, 0), (s, "s", -1, 0), (s, "s", 0, [0]), (s, "s", 0, [0, 0, 0]), (v, "v", 0, 3), (v, "v", -1, 0),
    ]:
        ran = gather(dd, target, dim, ix(dd, data), ONE, name=name)
        check.that(ran is not None, f"the test is wrong: PyTorch refuses {name}.gather({dim}, {data})")
    for target, name, dim, data in [(s, "s", 0, 1), (s, "s", 0, [-1]), (s, "s", 1, 0), (v, "v", 0, 4), (x, "x", 0, 0), (s, "s", 0, [[0]])]:
        ran = gather(dd, target, dim, ix(dd, data), ONE, name=name)
        check.that(ran is None, f"the test is wrong: PyTorch accepts {name}.gather({dim}, {data})")
    # index_select of a 0-d x: an index of exactly one 0.
    for data in (0, [0]):
        ran = select(dd, s, 0, ix(dd, data), ONE, name="s")
        check.that(ran is not None, f"the test is wrong: PyTorch refuses s.index_select(0, {data})")
    ran = select(dd, s, -1, ix(dd, [0]), ONE, name="s")
    check.that(ran is not None, "the test is wrong: PyTorch refuses s.index_select(-1, [0])")
    for dim, data in [(0, [0, 0]), (0, [1]), (0, [-1]), (1, [0]), (0, [[0]])]:
        ran = select(dd, s, dim, ix(dd, data), SELECT_ERRORS, name="s")
        check.that(ran is None, f"the test is wrong: PyTorch accepts s.index_select({dim}, {data})")
    ran = select(dd, s, 0, dc.random_pair(dd, rng, (0,), "int64"), SELECT_ERRORS, name="s")
    check.that(ran is None, "the test is wrong: PyTorch accepts an index of no elements for a 0-d tensor")
    # gather with an index of no elements: nothing about the index is checked.
    for index_shape, dtype, dim in [((0,), "int64", 0), ((0,), "float32", 1), ((0, 9), "int64", 0), ((2, 0, 5), "bool", 1), ((7, 0), "int64", -1)]:
        ran = gather(dd, x, dim, dc.random_pair(dd, rng, index_shape, dtype), EMPTY, parts=False)
        check.that(ran is not None, f"the test is wrong: PyTorch refuses an index of shape {index_shape}")
    for dtype in ("int64", "bool"):
        t_other = make(dd, rng, (3, 4), dtype)
        ran = gather(dd, t_other, 0, dc.random_pair(dd, rng, (0, 4), "int64"), EMPTY, parts=False)
        check.that(ran is not None, f"the test is wrong: PyTorch refuses empty-index gather on {dtype}")
    ran = gather(dd, s, 0, dc.random_pair(dd, rng, (0, 2), "float32"), EMPTY, name="s", parts=False)
    check.that(ran is not None, "the test is wrong: PyTorch refuses an empty index for a 0-d tensor")
    for dim in (2, -3):
        ran = gather(dd, x, dim, dc.random_pair(dd, rng, (0,), "int64"), EMPTY, parts=False)
        check.that(ran is None, f"the test is wrong: PyTorch accepts dim {dim} for a tensor with two axes")
    # index_select still checks an index of no elements.
    ran = select(dd, x, 0, dc.random_pair(dd, rng, (0,), "float32"), SELECT_ERRORS)
    check.that(ran is None, "the test is wrong: PyTorch accepts a float index of no elements in index_select")
    ran = select(dd, x, 0, dc.random_pair(dd, rng, (0, 2), "int64"), SELECT_ERRORS)
    check.that(ran is None, "the test is wrong: PyTorch accepts an index of shape (0, 2) in index_select")
    # x without elements.
    none = blank(dd, (0, 4))
    gather(dd, none, 1, dc.random_pair(dd, rng, (0, 6), "int64"), parts=False)
    select(dd, none, 1, ix(dd, [3, 3]), name="e")
    select(dd, blank(dd, (2, 0, 4)), 2, ix(dd, [3, 0, 3]), name="e")


@case("new tensors: index_select of every slice in order, one element, and a result that is written to")
def new_tensors(ctx):
    dd = ctx.solution
    rng = random.Random(ctx.seed)
    x = make(dd, rng, (3, 4), "float32", layout="plain")
    select(dd, x, 0, ix(dd, [0, 1, 2]), COPY)
    select(dd, x, 1, ix(dd, [0, 1, 2, 3]), COPY)
    select(dd, x, 0, ix(dd, [1]), COPY)
    select(dd, x, 1, ix(dd, 2), COPY)
    select(dd, x, 0, ix(dd, [1, 2]), COPY)
    select(dd, x, 0, ix(dd, [0, 2]), COPY)  # every second row: not x[::2]
    select(dd, x, 1, ix(dd, [3, 3, 3]), COPY)  # one column three times: not a stretched view
    rows = dc.pair(dd, dc.nest([0, 1, 2] * 4, (4, 3)), "int64")
    gather(dd, x, 0, (rows[0].mT, rows[1].mT), COPY)  # every element in place
    gather(dd, x, 1, ix(dd, [[0]]), COPY)
    before = x[0].tolist()
    for label, picked in [
        ("r = x.index_select(0, dd.tensor([0, 1, 2]))", x[0].index_select(0, dd.tensor([0, 1, 2]))),
        ("r = x.gather(0, dd.tensor([[0, 0, 0, 0]]))", x[0].gather(0, dd.tensor([[0, 0, 0, 0]]))),
    ]:
        picked[0, 1] = 99.0
        check.that(
            x[0].tolist() == before,
            f"x after `{label}; r[0, 1] = 99.0`: expected x unchanged, got x[0, 1] = {x[0][0, 1].item()}; {COPY}",
        )
    version = x[0]._storage._version
    x[0].gather(1, dd.tensor([[1]]))
    x[0].index_select(1, dd.tensor([1]))
    check.that(x[0]._storage._version == version, f"the version of x after gather and index_select: reading writes nothing; {COPY}")


@case("on a device that counts calls: one take call, no download, two reads for gather and four for index_select")
def kernel_calls(ctx):
    dd = ctx.solution
    device = dc.counting_device(dd)
    rng = random.Random(ctx.seed)
    x = make(dd, rng, (2, 3, 4), "float32", device)
    for dim in (0, 1, 2, -1):
        index_shape = [2, 2, 3]
        index_shape[dim] = 5
        size = x[1].shape[dim]
        runs = [
            ("gather", dc.random_pair(dd, rng, index_shape, "int64", device, draw=below(size)), 2),
            ("index_select", dc.random_pair(dd, rng, (6,), "int64", device, draw=below(size)), 4),
        ]
        for method, index, reads in runs:
            what = f"x.{method}({dim}, index) with x = {text(x[1])} and index of shape {tuple(index[1].shape)}"
            device.reset()
            try:
                got = getattr(x[0], method)(dim, index[0])
            except NotImplementedError:
                raise
            except Exception as error:  # noqa: BLE001
                rule = GATHER if method == "gather" else SELECT
                check.that(False, f"{what}: expected a result, got {type(error).__name__}: {error}; {rule}")
            calls = dict(device.calls)
            check.that(
                calls.get("take", 0) == 1 and calls.get("write", 0) == 0 and calls.get("download", 0) == 0,
                f"device calls during {what}: expected one take call, no write, and no download, got take "
                f"{calls.get('take', 0)}, write {calls.get('write', 0)}, download {calls.get('download', 0)}; {COST}",
                f"{what}\n  all calls  {calls}\n",
            )
            check.that(
                calls.get("read", 0) <= reads,
                f"device calls during {what}: expected at most {reads} single-element reads, got {calls.get('read', 0)}; {COST}",
                f"{what}\n  all calls  {calls}\n",
            )
            check.that(
                isinstance(got, dd.Tensor) and got._storage.device is device,
                f"device after {what}: expected the device of x (counting); {COPY}",
            )
            dc.check(got, getattr(x[1], method)(dim, index[1]), f"{what} on the counting device", exact=True, rule=GATHER)


@case("gather and index_select on a device with opaque buffers, and an index on another device")
def devices(ctx):
    dd = ctx.solution
    device = dc.opaque_device(dd)
    rng = random.Random(ctx.seed)
    for dtype in NAMES:
        x = make(dd, rng, (2, 3, 4), dtype, device)
        for dim in (0, 1, -1):
            size = x[1].shape[dim]
            index_shape = [2, 3, 2]
            index_shape[dim] = 4
            gather(dd, x, dim, dc.strided_pair(dd, rng, index_shape, "int64", device, draw=below(size)))
            select(dd, x, dim, dc.random_pair(dd, rng, (3,), "int64", device, draw=below(size)))
        gather(dd, x, 0, dc.random_pair(dd, rng, (0, 2), "int64", device), EMPTY, parts=False)
    # An index on another device, in both directions. With one axis no arithmetic mixes the
    # two tensors, so the method has to compare the devices itself.
    x = make(dd, rng, (3, 4), "float32", device)
    line = make(dd, rng, (5,), "float32", device)
    home = make(dd, rng, (5,), "float32")
    for what, call in [
        ("x.gather(1, index) with x of shape (3, 4) on the device `opaque` and index on `python`", lambda: x[0].gather(1, dd.tensor([[0], [1], [2]]))),
        ("v.gather(0, index) with v of shape (5,) on the device `opaque` and index on `python`", lambda: line[0].gather(0, dd.tensor([4, 0, 0]))),
        ("v.gather(0, index) with v of shape (5,) on the device `python` and index on `opaque`", lambda: home[0].gather(0, dd.tensor([4, 0, 0], device=device))),
        ("v.gather(0, index) with an index of no elements on another device", lambda: line[0].gather(0, dd.tensor([], dtype=dd.int64))),
        ("x.index_select(0, index) with x of shape (3, 4) on the device `opaque` and index on `python`", lambda: x[0].index_select(0, dd.tensor([2, 0]))),
        ("v.index_select(0, index) with v of shape (5,) on the device `opaque` and index on `python`", lambda: line[0].index_select(0, dd.tensor([4, 0]))),
        ("v.index_select(0, index) with v of shape (5,) on the device `python` and index on `opaque`", lambda: home[0].index_select(0, dd.tensor([4, 0], device=device))),
        ("v.index_select(0, index) with an index of no elements on another device", lambda: line[0].index_select(0, dd.tensor([], dtype=dd.int64))),
        ("v.index_select(0, index) with v on `python` and an empty index on `opaque`", lambda: home[0].index_select(0, dd.tensor([], dtype=dd.int64, device=device))),
    ]:  # fmt: skip
        expect(dd, call, (RuntimeError,), what, DEVICE)


@case("random tensors, axes, and index shapes (seeded)")
def random_gathers(ctx):
    dd = ctx.solution
    rng = random.Random(ctx.seed)
    for _ in range(40):
        shape = rng.choice([(6,), (2, 5), (4, 3), (1, 6), (2, 3, 4), (3, 1, 2), (2, 3, 1, 4)])
        x = make(dd, rng, shape, rng.choice(NAMES), layout=rng.choice(["plain", "strided"]))
        dim = rng.randrange(-len(shape), len(shape))
        size = shape[dim]
        index_shape = [rng.randint(1, n) for n in shape]
        index_shape[dim] = rng.randint(1, 5)
        build = rng.choice([dc.random_pair, dc.strided_pair])
        # About one index in six holds an element out of range, on either side.
        if rng.random() < 0.17:
            bad = rng.choice([-1, -size, size, size + 2])

            def draw(r, n, _dtype, bad=bad, size=size):
                return [bad] + [r.randrange(size) for _ in range(n - 1)]

            index = dc.random_pair(dd, rng, index_shape, "int64", draw=draw)
            ran = gather(dd, x, dim, index, RANGE)
            check.that(ran is None, "the test is wrong: PyTorch accepts an index out of range")
            select_refuses(dd, x, dim, dc.pair(dd, [0, bad], "int64"))
            continue
        gather(dd, x, dim, build(dd, rng, index_shape, "int64", draw=below(size)))
        select(dd, x, dim, dc.random_pair(dd, rng, (rng.randint(1, 6),), "int64", draw=below(size)))

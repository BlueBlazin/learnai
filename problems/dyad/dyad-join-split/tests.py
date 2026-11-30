"""Tests for dyad-join-split, a lesson of the chain `dyad` (the computing group).

`dd.cat` and `dd.stack` are run on the same tensors in dyad and in PyTorch and compared
exactly on shape, dtype, and values. A joined result must be a new contiguous tensor
that owns a storage of exactly its elements, on the device of its inputs.

`split`, `chunk`, and `unbind` must return a tuple with PyTorch's number of pieces. Each
piece is compared with PyTorch's on shape, dtype, strides, offset, contiguity, and
values, and must be a new tensor object over the storage of `x` whose `_base` is the
tensor that owns that storage.

Which case is written for which mutant:
    stack_is_cat, stack_dim_like_cat                         worked_example, stack_axes
    split_drops_the_rest, chunk_floor_size                   worked_example, cut_pieces
    chunk_exactly_k_pieces, unbind_keeps_the_axis            worked_example, cut_pieces
    cat_dtype_of_the_first                                   worked_example, promotion
    cat_ignores_input_strides                                cat_axes
    legacy_empty_not_skipped, every_empty_skipped            empties
    cat_checks_dim_on_all_empty                              empties
    cat_checks_off_dim_product_only                          errors
    split_sizes_not_checked, split_negative_section_accepted errors
    split_copies, split_piece_is_x, cat_of_one_returns_it    copies_and_views
    cat_converts_first                                       kernel_calls
"""

import random

import torch

from learnai.judge import case, check
from learnai.kit import dyadcheck as dc

NAMES = ("float32", "float64", "int64", "bool")

CAT = (
    "cat joins its inputs along dim: the result has the sum of their sizes on dim, and "
    "each input fills its block out[:, start:stop] in order"
)
PROMOTE = (
    "the result of cat and stack has the dtype result_type(*tensors), and each input is "
    "cast to it while it is copied"
)
FRESH = (
    "cat and stack return a new contiguous tensor that owns a storage of exactly its "
    "elements, on the device of the inputs, also when there is one input"
)
LEGACY = (
    "cat leaves out an input of shape (0,) whatever the shapes of the others, though it "
    "counts for the dtype; an input of any other shape must match the others off dim, "
    "also when it has no elements"
)
STACK = (
    "stack joins tensors of one shape along a new axis: the result has one axis more, of "
    "size len(tensors) at dim, with input i as slice i along it; dim is in [-(n + 1), n] "
    "for inputs with n axes"
)
VIEWS = (
    "split, chunk, and unbind return a tuple of views: each piece is a new tensor object "
    "over the storage of x, with a larger offset and the root as _base; nothing is copied"
)
SPLIT = (
    "split(s) cuts pieces of size s along dim, the last holding what is left; split(sizes) "
    "cuts the sizes given, which sum to the size of the axis"
)
CHUNK = (
    "chunk(k) is split with the size ceil(n / k) for an axis of n elements, so there can be "
    "fewer than k pieces; an axis of size 0 gives k empty pieces"
)
UNBIND = "unbind(dim) returns shape[dim] views with axis dim removed: x.unbind(1)[j] is x[:, j]"
JOIN_ERRORS = (
    "cat raises ValueError for an empty list, IndexError for a dim out of range, and "
    "RuntimeError for a 0-d tensor and for inputs that differ in the number of axes or in "
    "a size off dim; stack raises RuntimeError for an empty list and for shapes that differ"
)
CUT_ERRORS = (
    "split and chunk raise RuntimeError for a 0-d tensor; split for an int below 0, for 0 "
    "when the axis has elements, and for sizes with another sum; chunk for chunks below 1; "
    "unbind raises IndexError for a 0-d tensor; a dim out of range raises IndexError"
)
COST = (
    "joining inputs that have elements is one copy kernel call per input and no other "
    "kernel call; split, chunk, and unbind make no call to the device"
)


def numbers(rng, n, dtype):
    """Distinct small values where the dtype allows it, exact in every dtype they are cast to."""
    if dtype == "bool":
        return [rng.random() < 0.5 for _ in range(n)]
    start = rng.randint(-20, 20)
    order = list(range(start, start + n))
    rng.shuffle(order)
    return order if dtype == "int64" else [v / 4 for v in order]


def make(dd, rng, shape, dtype="float32", device=None, layout="strided"):
    build = dc.random_pair if layout == "plain" or 0 in shape else dc.strided_pair
    return build(dd, rng, tuple(shape), dtype, device, draw=numbers)


def name_of(t):
    return str(t.dtype).removeprefix("torch.")


def text(x):
    if x.dim() == 0:
        return f"a 0-d {name_of(x)} tensor"
    return f"({name_of(x)}, shape {tuple(x.shape)}, strides {tuple(x.stride())}, offset {x.storage_offset()})"


def brief(x):
    return f"{name_of(x)} {tuple(x.shape)}"


def join(dd, fn, pairs, dim=None, rule=None, as_tuple=False):
    """`dd.cat` or `dd.stack` of the dyad tensors against torch's. Returns the pair, or None when both raise."""
    rule = rule or (CAT if fn == "cat" else STACK)
    ds = [d for d, _ in pairs]
    ts = [t for _, t in pairs]
    if as_tuple:
        ds, ts = tuple(ds), tuple(ts)
    args = () if dim is None else (dim,)
    shown = ", ".join(brief(t) for t in ts)
    what = f"dd.{fn}([{shown}]{'' if dim is None else f', {dim}'})"
    result = dc.both(lambda: getattr(dd, fn)(ds, *args), lambda: getattr(torch, fn)(ts, *args), what, rule)
    if result is None:
        return None
    got, want = result
    detail = "; ".join(f"input {k} = {text(t)}" for k, t in enumerate(ts))
    label = f"{what} with {detail}"
    if isinstance(got, dd.Tensor) and getattr(got.dtype, "name", None) != name_of(want):
        dc.check(got, want, label, dd=dd, exact=True, rule=PROMOTE)
    dc.check(got, want, label, dd=dd, exact=True, rule=rule)
    for k, d in enumerate(ds):
        check.that(
            got is not d and got._storage is not d._storage,
            f"shared storage after {what}: expected a new storage, got the storage of input {k}; {FRESH}",
        )
    dc.check_fresh(got, what, FRESH)
    if ds:
        home = ds[0]._storage.device
        check.that(
            got._storage.device is home,
            f"device after {what}: expected the device of the inputs ({home.name}), got {got._storage.device.name}; {FRESH}",
        )
    return got, want


def pieces(dd, x, shown, call, rule, name="x"):
    """A cutting method on both tensors. Returns the tuples, or None when both raise."""
    what = f"{name}.{shown} with {name} = {text(x[1])}"
    result = dc.both(lambda: call(x[0]), lambda: call(x[1]), what, rule)
    if result is None:
        return None
    got, want = result
    check.that(isinstance(got, tuple), f"the result of {what}: expected a tuple of tensors, got {type(got).__name__}; {VIEWS}")
    sizes = [tuple(p.shape) for p in got if hasattr(p, "shape")]
    check.that(
        len(got) == len(want),
        f"the number of pieces of {what}: expected {len(want)}, got {len(got)}; {rule}",
        f"{what}\n  dyad   shapes {sizes}\n  torch  shapes {[tuple(p.shape) for p in want]}\n",
    )
    for k, (piece, t_piece) in enumerate(zip(got, want, strict=True)):
        label = f"piece {k} of {what}"
        if isinstance(piece, dd.Tensor) and tuple(piece.shape) != tuple(t_piece.shape):
            dc.check(piece, t_piece, label, dd=dd, exact=True, rule=rule)
        dc.check_view(piece, t_piece, label, root=x, dd=dd, rule=VIEWS)
    return got, want


def split(dd, x, size, dim=None, rule=SPLIT, name="x"):
    args = (size,) if dim is None else (size, dim)
    return pieces(dd, x, f"split({', '.join(map(repr, args))})", lambda v: v.split(*args), rule, name)


def chunk(dd, x, chunks, dim=None, rule=CHUNK, name="x"):
    args = (chunks,) if dim is None else (chunks, dim)
    return pieces(dd, x, f"chunk({', '.join(map(repr, args))})", lambda v: v.chunk(*args), rule, name)


def unbind(dd, x, dim=None, rule=UNBIND, name="x"):
    args = () if dim is None else (dim,)
    return pieces(dd, x, f"unbind({', '.join(map(repr, args))})", lambda v: v.unbind(*args), rule, name)


@case("the statement's examples: two copies into one storage, a new axis, and pieces that are views", public=True)
def worked_example(ctx):
    dd = ctx.solution
    a = dc.pair(dd, [[0, 1, 2], [3, 4, 5]], "int64")
    b = dc.pair(dd, [[6.5, 7.5, 8.5]], "float32")
    join(dd, "cat", [a, b])
    join(dd, "cat", [a, a], 1)
    more = dc.pair(dd, [[10, 11, 12], [13, 14, 15]], "int64")  # a + 10
    for dim in (None, 0, 1, 2, -1):
        join(dd, "stack", [a, more], dim)
    empty = (dd.zeros(0), torch.zeros(0))
    join(dd, "cat", [a, empty, a], rule=LEGACY)
    x = dc.pair(dd, dc.nest(list(range(14)), (7, 2)), "int64")  # dd.arange(14).view(7, 2)
    split(dd, x, 3)
    split(dd, x, [1, 6])
    split(dd, x, 1, 1)
    unbind(dd, x, 1)
    chunk(dd, x, 3)
    got, _ = chunk(dd, x, 5)  # the check of the statement: four pieces of 2, 2, 2, and 1 rows
    rows = [p.shape[0] for p in got]
    check.that(rows == [2, 2, 2, 1], f"the rows of the pieces of x.chunk(5) for 7 rows: expected [2, 2, 2, 1], got {rows}; {CHUNK}")


@case("cat along every axis, also a negative dim, of inputs that are strided and offset", public=True)
def cat_axes(ctx):
    dd = ctx.solution
    rng = random.Random(ctx.seed)
    for shape in [(4,), (3, 5), (1, 5), (3, 1), (2, 3, 4), (2, 1, 4), (2, 3, 1, 2)]:
        for dtype in NAMES if len(shape) < 3 else ("float32", "int64"):
            for dim in range(-len(shape), len(shape)):
                parts = []
                for size in (rng.randint(1, 3), 1, rng.randint(2, 4)):
                    part = list(shape)
                    part[dim] = size
                    parts.append(make(dd, rng, part, dtype))
                join(dd, "cat", parts, dim)
                join(dd, "cat", parts[:2], dim, as_tuple=True)
    # Inputs made by expand, a transpose, and a slice with a step; the same input twice.
    x = make(dd, rng, (3, 4), "float32", layout="plain")
    row = make(dd, rng, (1, 4), "float32", layout="plain")
    wide = (row[0].expand(2, 4), row[1].expand(2, 4))
    join(dd, "cat", [x, wide, (x[0][::2], x[1][::2])])
    join(dd, "cat", [(x[0].mT, x[1].mT), (x[0].mT[:, 1:], x[1].mT[:, 1:])], 1)
    join(dd, "cat", [x, x, x], 1)
    join(dd, "cat", [x])
    join(dd, "cat", [(x[0][1:], x[1][1:])], -1)


@case("dtype promotion: the result has result_type of the inputs, and the copy casts", public=True)
def promotion(ctx):
    dd = ctx.solution
    rng = random.Random(ctx.seed)
    for first in NAMES:
        for second in NAMES:
            a, b = make(dd, rng, (2, 3), first), make(dd, rng, (1, 3), second)
            join(dd, "cat", [a, b], rule=PROMOTE)
            join(dd, "cat", [b, a], 0, rule=PROMOTE)
            join(dd, "stack", [a, make(dd, rng, (2, 3), second)], 1, rule=PROMOTE)
    for names in [("bool", "int64", "float32"), ("int64", "bool", "bool"), ("float32", "int64", "float64"), ("bool", "bool", "bool")]:
        parts = [make(dd, rng, (2, k + 1), name) for k, name in enumerate(names)]
        join(dd, "cat", parts, 1, rule=PROMOTE)
        join(dd, "stack", [make(dd, rng, (3,), name) for name in names], rule=PROMOTE)
    # A large int64 next to a float: the value is rounded to float32, as a cast does.
    big = dc.pair(dd, [2**53 + 1, -7], "int64")
    half = dc.pair(dd, [0.5], "float32")
    join(dd, "cat", [big, half], rule=PROMOTE)
    flags = dc.pair(dd, [True, False], "bool")
    join(dd, "cat", [flags, half, big], rule=PROMOTE)


def blank(dd, shape, dtype="float32", device=None):
    """A tensor of `shape` with a 0 in it, in both libraries."""
    return dc.random_pair(dd, random.Random(0), shape, dtype, device)


@case("inputs without elements: a size of 0 on dim or off it, and the rule for the shape (0,)", public=True)
def empties(ctx):
    dd = ctx.solution
    rng = random.Random(ctx.seed)
    x = make(dd, rng, (2, 3), "float32")
    y = make(dd, rng, (2, 3), "int64")
    # A size of 0 on dim joins like any other size.
    join(dd, "cat", [blank(dd, (0, 3)), x], rule=LEGACY)
    join(dd, "cat", [x, blank(dd, (2, 0)), y], 1, rule=LEGACY)
    join(dd, "cat", [blank(dd, (0, 3)), blank(dd, (0, 3), "int64")], rule=LEGACY)
    join(dd, "cat", [blank(dd, (0, 3)), blank(dd, (0, 3))], 1, rule=LEGACY)
    join(dd, "cat", [blank(dd, (2, 0)), blank(dd, (2, 0))], 0, rule=LEGACY)
    join(dd, "cat", [blank(dd, (2, 0), "float64"), y], 1, rule=LEGACY)
    # A size of 0 off dim has to match like any other size: these raise.
    for parts, dim in [([blank(dd, (0, 3)), x], 1), ([x, blank(dd, (1, 0))], 0), ([blank(dd, (0, 0)), x], 0), ([x, blank(dd, (2, 0))], 0)]:
        ran = join(dd, "cat", parts, dim, rule=LEGACY)
        check.that(ran is None, "the test is wrong: PyTorch joins tensors whose sizes differ off dim")
    # The shape (0,) is left out, in any place, next to tensors with any number of axes.
    none = blank(dd, (0,))
    join(dd, "cat", [none, x], rule=LEGACY)
    join(dd, "cat", [x, none, y], 1, rule=LEGACY)
    join(dd, "cat", [x, none], -1, rule=LEGACY)
    join(dd, "cat", [none, x], 1, rule=LEGACY)  # dim is counted on the inputs that take part
    join(dd, "cat", [none, none, x, y], -2, rule=LEGACY)
    join(dd, "cat", [none, make(dd, rng, (4,), "float32"), none], rule=LEGACY)
    join(dd, "cat", [make(dd, rng, (1, 2, 3), "int64"), none], 2, rule=LEGACY)
    # It still counts for the dtype.
    join(dd, "cat", [blank(dd, (0,), "float64"), y], rule=LEGACY)
    join(dd, "cat", [y, blank(dd, (0,), "float32")], 1, rule=LEGACY)
    join(dd, "cat", [blank(dd, (0,), "bool"), y], rule=LEGACY)
    # When every input has that shape, so has the result, and dim is not range-checked.
    join(dd, "cat", [none, none], rule=LEGACY)
    join(dd, "cat", [none, blank(dd, (0,), "int64")], 0, rule=LEGACY)
    join(dd, "cat", [blank(dd, (0,), "int64")], rule=LEGACY)
    join(dd, "cat", [blank(dd, (0,), "bool")], rule=LEGACY)
    join(dd, "cat", [none], rule=LEGACY)
    join(dd, "cat", [none, none], 5, rule=LEGACY)
    join(dd, "cat", [none, none], -5, rule=LEGACY)
    # stack gives every input an axis first, so the rule does not apply to it.
    join(dd, "stack", [none, none])
    join(dd, "stack", [none, none], 1)
    join(dd, "stack", [blank(dd, (0, 3)), blank(dd, (0, 3))], 2)


@case("stack at every place of the new axis, of 0-d tensors, and of strided inputs", public=True)
def stack_axes(ctx):
    dd = ctx.solution
    rng = random.Random(ctx.seed)
    for shape in [(), (4,), (3, 5), (1, 5), (3, 1), (2, 3, 4)]:
        for dtype in NAMES if len(shape) < 3 else ("float32",):
            for dim in range(-len(shape) - 1, len(shape) + 1):
                count = rng.randint(1, 3)
                join(dd, "stack", [make(dd, rng, shape, dtype) for _ in range(count)], dim)
    x = make(dd, rng, (3, 4), "float32", layout="plain")
    join(dd, "stack", [(x[0].mT, x[1].mT), (x[0].mT, x[1].mT)], 1)
    join(dd, "stack", [(x[0][0], x[1][0]), (x[0][2], x[1][2]), (x[0][1], x[1][1])], as_tuple=True)
    row = make(dd, rng, (1, 4), "float32", layout="plain")
    join(dd, "stack", [(row[0].expand(3, 4), row[1].expand(3, 4)), x], 2)


@case("split, chunk, and unbind return views: every axis, sizes that do not divide, an axis of size 0", public=True)
def cut_pieces(ctx):
    dd = ctx.solution
    rng = random.Random(ctx.seed)
    for shape in [(7,), (5, 2), (1, 5), (3, 1), (2, 3, 4)]:
        for layout in ("plain", "strided"):
            x = make(dd, rng, shape, rng.choice(NAMES), layout=layout)
            for dim in range(-len(shape), len(shape)):
                n = shape[dim]
                for size in sorted({1, 2, 3, n, n + 1, 100}):
                    split(dd, x, size, dim)
                for count in sorted({1, 2, 3, 4, 5, n, n + 1}):
                    chunk(dd, x, count, dim)
                unbind(dd, x, dim)
                first = rng.randint(0, n)
                split(dd, x, [first, n - first], dim)
                split(dd, x, (n,), dim)
                split(dd, x, [0, n, 0], dim)
                split(dd, x, [1] * n, dim)
    x = make(dd, rng, (7, 2), "int64", layout="plain")
    for count in range(1, 9):
        chunk(dd, x, count)  # 7 rows: the sizes are 7, 4, 3, 2, 2, 2, 1, 1
    split(dd, x, 3)
    unbind(dd, x)
    split(dd, (x[0].mT, x[1].mT), 2, name="x.mT")
    unbind(dd, (x[0][1:, ::2], x[1][1:, ::2]), 1, name="x[1:, ::2]")
    # An axis of size 0: one empty piece for an int, `chunks` empty pieces, no slices.
    none = blank(dd, (0, 2))
    for size in (0, 1, 3):
        split(dd, none, size, name="e")
    split(dd, none, [], name="e")
    split(dd, none, [0, 0], name="e")
    for count in (1, 3):
        chunk(dd, none, count, name="e")
    unbind(dd, none, name="e")
    unbind(dd, none, 1, name="e")
    split(dd, none, 1, 1, name="e")
    # A piece of a view has the root as _base, not the view.
    base = make(dd, rng, (4, 6), "float32", layout="plain")
    inner = (base[0][1:, 1:], base[1][1:, 1:])
    split(dd, inner, 2, 1, name="x[1:, 1:]")
    chunk(dd, inner, 2, name="x[1:, 1:]")
    unbind(dd, inner, name="x[1:, 1:]")


@case("errors of joining and of cutting", public=True)
def errors(ctx):
    dd = ctx.solution
    rng = random.Random(ctx.seed)
    a, b, c = make(dd, rng, (2, 3)), make(dd, rng, (4, 3)), make(dd, rng, (3,))
    s = dc.pair(dd, 1.5)
    for fn, parts, dim in [
        ("cat", [a, b], 1), ("cat", [a, c], 0), ("cat", [c, a], 0), ("cat", [], None), ("cat", [], 1),
        ("cat", [s, s], None), ("cat", [c, s], 0), ("cat", [a, a], 2), ("cat", [a, a], -3), ("cat", [a], 2),
        ("cat", [a, make(dd, rng, (2, 3, 1))], 0), ("cat", [a, make(dd, rng, (2, 4)), a], 0),
        # Off-dim sizes with the same product (2*6 == 3*4) must still be refused.
        ("cat", [make(dd, rng, (2, 6, 3)), make(dd, rng, (3, 4, 3))], 2),
        ("cat", [make(dd, rng, (5, 2, 6)), make(dd, rng, (5, 3, 4))], 0),
        ("cat", [make(dd, rng, (2, 5, 6)), make(dd, rng, (3, 5, 4))], 1),
        ("stack", [a, b], None), ("stack", [a, c], 0), ("stack", [a, a], 3), ("stack", [a, a], -4), ("stack", [], None),
        ("stack", [s, s], 1), ("stack", [s, c], 0), ("stack", [a, make(dd, rng, (3, 2))], 1),
    ]:  # fmt: skip
        ran = join(dd, fn, parts, dim, rule=JOIN_ERRORS)
        check.that(ran is None, f"the test is wrong: PyTorch accepts {fn} of {[brief(t) for _, t in parts]}, dim {dim}")
    x = make(dd, rng, (7, 2), "float32")
    for shown, call in [
        ("split(0)", lambda v: v.split(0)), ("split(-1)", lambda v: v.split(-1)), ("split(0, 1)", lambda v: v.split(0, 1)),
        ("split([3, 3])", lambda v: v.split([3, 3])), ("split([3, 5])", lambda v: v.split([3, 5])), ("split([])", lambda v: v.split([])),
        ("split([8, -1])", lambda v: v.split([8, -1])), ("split([-1, 8])", lambda v: v.split([-1, 8])),
        ("split([3.0, 4.0])", lambda v: v.split([3.0, 4.0])), ("split([3, 4.0])", lambda v: v.split([3, 4.0])),
        ("split([True, False])", lambda v: v.split([True, False])),
        ("split(True)", lambda v: v.split(True)), ("split(2.0)", lambda v: v.split(2.0)), ("split(None)", lambda v: v.split(None)),
        ("split([7], 1)", lambda v: v.split([7], 1)), ("split(1, 2)", lambda v: v.split(1, 2)), ("split(1, -3)", lambda v: v.split(1, -3)),
        ("split([7], 2)", lambda v: v.split([7], 2)), ("chunk(0)", lambda v: v.chunk(0)), ("chunk(-1)", lambda v: v.chunk(-1)),
        ("chunk(2.0)", lambda v: v.chunk(2.0)), ("chunk(True)", lambda v: v.chunk(True)),
        ("chunk(2, 2)", lambda v: v.chunk(2, 2)), ("chunk(2, -3)", lambda v: v.chunk(2, -3)), ("unbind(2)", lambda v: v.unbind(2)),
        ("unbind(-3)", lambda v: v.unbind(-3)), ("unbind(True)", lambda v: v.unbind(True)),
    ]:  # fmt: skip
        ran = pieces(dd, x, shown, call, CUT_ERRORS)
        check.that(ran is None, f"the test is wrong: PyTorch accepts x.{shown}")
    # Also test split([True, False]) on an axis of length 1 (where int(True) + int(False) == 1).
    one_row = (x[0][:1], x[1][:1])
    ran = pieces(dd, one_row, "split([True, False])", lambda v: v.split([True, False]), CUT_ERRORS, name="x[:1]")
    check.that(ran is None, "the test is wrong: PyTorch accepts x[:1].split([True, False])")
    # Non-list/tuple tensors and non-int dim in cat and stack.
    for shown, d_call, t_call in [
        ("cat(a)", lambda: dd.cat(a[0]), lambda: torch.cat(a[1])),
        ("cat([a, 1.0])", lambda: dd.cat([a[0], 1.0]), lambda: torch.cat([a[1], 1.0])),
        ("cat([a, a], 0.0)", lambda: dd.cat([a[0], a[0]], 0.0), lambda: torch.cat([a[1], a[1]], 0.0)),
        ("cat([a, a], True)", lambda: dd.cat([a[0], a[0]], True), lambda: torch.cat([a[1], a[1]], True)),
        ("cat([zeros(0)], True)", lambda: dd.cat([dd.zeros(0)], True), lambda: torch.cat([torch.zeros(0)], True)),
        ("stack(a)", lambda: dd.stack(a[0]), lambda: torch.stack(a[1])),
        ("stack([a, 1.0])", lambda: dd.stack([a[0], 1.0]), lambda: torch.stack([a[1], 1.0])),
        ("stack([a, a], True)", lambda: dd.stack([a[0], a[0]], True), lambda: torch.stack([a[1], a[1]], True)),
    ]:
        ran = dc.both(d_call, t_call, shown, JOIN_ERRORS)
        check.that(ran is None, f"the test is wrong: PyTorch accepts {shown}")
    for shown, call in [
        ("split(1)", lambda v: v.split(1)), ("split([1])", lambda v: v.split([1])), ("chunk(1)", lambda v: v.chunk(1)),
        ("unbind()", lambda v: v.unbind()), ("unbind(0)", lambda v: v.unbind(0)),
    ]:
        ran = pieces(dd, s, shown, call, CUT_ERRORS, name="s")
        check.that(ran is None, f"the test is wrong: PyTorch accepts s.{shown} for a 0-d s")
    ran = pieces(dd, blank(dd, (0, 2)), "chunk(0)", lambda v: v.chunk(0), CUT_ERRORS, name="e")
    check.that(ran is None, "the test is wrong: PyTorch accepts chunk(0) on an axis of size 0")


@case("a joined result is a copy and a piece is a view: writes, versions, one input, one piece")
def copies_and_views(ctx):
    dd = ctx.solution
    rng = random.Random(ctx.seed)
    d, t = make(dd, rng, (4, 3), "float32", layout="plain")
    other = make(dd, rng, (1, 3), "float32", layout="plain")
    # One input: still a new tensor. One piece: still a new object.
    join(dd, "cat", [(d, t)], rule=FRESH)
    join(dd, "stack", [(d, t)], rule=FRESH)
    split(dd, (d, t), 4, rule=VIEWS)
    split(dd, (d, t), 9, rule=VIEWS)
    split(dd, (d, t), [4], rule=VIEWS)
    chunk(dd, (d, t), 1, rule=VIEWS)
    split(dd, (d, t), 3, 1, rule=VIEWS)
    # Writing to the result leaves the inputs alone, and the inputs' versions are untouched.
    before, version = d.tolist(), d._version
    for label, joined in [("c = dd.cat([x, y])", dd.cat([d, other[0]])), ("c = dd.stack([x, x])", dd.stack([d, d])), ("c = dd.cat([x])", dd.cat([d]))]:
        check.that(joined._version == 0, f"_version of the result of `{label}`: a new tensor starts at 0, got {joined._version}; {FRESH}")
        joined[0] = 99.0
        check.that(d.tolist() == before, f"x after `{label}; c[0] = 99.0`: expected x unchanged; {FRESH}")
    check.that(d._version == version, f"_version of x after joins: reading writes nothing, expected {version}, got {d._version}; {FRESH}")
    # Writing to a piece writes to x.
    for label, piece, t_piece in [
        ("p = x.split(3)[1]", d.split(3)[1], t.split(3)[1]),
        ("p = x.chunk(2)[1]", d.chunk(2)[1], t.chunk(2)[1]),
        ("p = x.unbind(1)[2]", d.unbind(1)[2], t.unbind(1)[2]),
        ("p = x.split([1, 3])[0]", d.split([1, 3])[0], t.split([1, 3])[0]),
    ]:
        piece[0] = -5.0
        t_piece[0] = -5.0
        dc.check(d, t, f"x after `{label}; p[0] = -5.0`", dd=dd, exact=True, rule=VIEWS)
    check.that(d._version == version + 4, f"_version of x after four writes through its pieces: expected {version + 4}, got {d._version}; {VIEWS}")
    # A piece taken before a write to x reads the new values.
    piece, t_piece = d.split(2)[1], t.split(2)[1]
    d[2, 1] = 7.25
    t[2, 1] = 7.25
    dc.check(piece, t_piece, "a piece x.split(2)[1] made before `x[2, 1] = 7.25`", dd=dd, exact=True, rule=VIEWS)


@case("on a device that counts calls: one copy call per joined input, and no device call for split, chunk, unbind")
def kernel_calls(ctx):
    dd = ctx.solution
    device = dc.counting_device(dd)
    rng = random.Random(ctx.seed)
    a = make(dd, rng, (2, 3, 4), "float32", device)
    b = make(dd, rng, (1, 3, 4), "int64", device)
    c = make(dd, rng, (2, 3, 4), "bool", device)
    none = (dd.zeros(0, device=device), torch.zeros(0))
    runs = [
        ("dd.cat([a, b, a]) with a float32 (2, 3, 4) and b int64 (1, 3, 4)", 3, lambda m, x, y, z, e: m.cat([x, y, x])),
        ("dd.cat([a, c], 2) with a float32 and c bool, both (2, 3, 4)", 2, lambda m, x, y, z, e: m.cat([x, z], 2)),
        ("dd.cat([a]) with a float32 (2, 3, 4)", 1, lambda m, x, y, z, e: m.cat([x])),
        ("dd.cat([a, e, a]) with e of shape (0,)", 2, lambda m, x, y, z, e: m.cat([x, e, x])),
        ("dd.stack([a, c, a], 1) with a float32 and c bool, both (2, 3, 4)", 3, lambda m, x, y, z, e: m.stack([x, z, x], 1)),
        ("dd.stack([a, a], -1)", 2, lambda m, x, y, z, e: m.stack([x, x], -1)),
    ]  # fmt: skip
    for what, copies, call in runs:
        device.reset()
        try:
            got = call(dd, a[0], b[0], c[0], none[0])
        except NotImplementedError:
            raise
        except Exception as error:  # noqa: BLE001
            check.that(False, f"{what} on the counting device: expected a result, got {type(error).__name__}: {error}; {CAT}")
        dc.check_calls(device, {"copy": copies}, what, COST)
        check.that(isinstance(got, dd.Tensor) and got._storage.device is device, f"device after {what}: expected the device of the inputs (counting); {FRESH}")
        dc.check(got, call(torch, a[1], b[1], c[1], none[1]), f"{what} on the counting device", exact=True, rule=CAT)
    for what, call in [
        ("a.split(2, 2)", lambda v: v.split(2, 2)), ("a.split([1, 2], 1)", lambda v: v.split([1, 2], 1)),
        ("a.chunk(3, 2)", lambda v: v.chunk(3, 2)), ("a.unbind(1)", lambda v: v.unbind(1)), ("a.unbind()", lambda v: v.unbind()),
    ]:
        device.reset()
        try:
            call(a[0])
        except NotImplementedError:
            raise
        except Exception as error:  # noqa: BLE001
            check.that(False, f"{what} on the counting device: expected a result, got {type(error).__name__}: {error}; {VIEWS}")
        calls = {name: count for name, count in device.calls.items() if count}
        check.that(not calls, f"device calls during {what}: expected none, got {calls}; {COST}")


@case("joining and cutting on a device with opaque buffers, and inputs on two devices")
def devices(ctx):
    dd = ctx.solution
    device = dc.opaque_device(dd)
    rng = random.Random(ctx.seed)
    for dtype, second in [("float32", "int64"), ("bool", "float64"), ("int64", "int64")]:
        a = make(dd, rng, (2, 3, 4), dtype, device)
        b = make(dd, rng, (2, 1, 4), second, device)
        join(dd, "cat", [a, b, a], 1)
        join(dd, "stack", [a, make(dd, rng, (2, 3, 4), second, device)], 2)
        join(dd, "cat", [a, (dd.zeros(0, device=device), torch.zeros(0))], rule=LEGACY)
        join(dd, "cat", [blank(dd, (0,), dtype, device)], rule=LEGACY)
        split(dd, a, 3, 2)
        chunk(dd, a, 2, 1)
        unbind(dd, a, -1)
    here = make(dd, rng, (2, 3), "float32", device)
    there = make(dd, rng, (2, 3), "float32")
    for what, call in [
        ("dd.cat of tensors on two devices", lambda: dd.cat([here[0], there[0]])),
        ("dd.stack of tensors on two devices", lambda: dd.stack([here[0], there[0]])),
        ("dd.cat with a (0,) tensor on another device", lambda: dd.cat([here[0], dd.zeros(0)])),
        ("dd.cat with a leading (0,) tensor on another device", lambda: dd.cat([dd.zeros(0), here[0]])),
        ("dd.cat of two (0,) tensors on different devices", lambda: dd.cat([dd.zeros(0, device=device), dd.zeros(0)])),
    ]:
        try:
            call()
        except NotImplementedError:
            raise
        except RuntimeError:
            continue
        except Exception as error:  # noqa: BLE001
            check.that(False, f"{what}: expected RuntimeError, got {type(error).__name__}; an operation on tensors of two devices raises RuntimeError, as in PyTorch")
        check.that(False, f"{what}: expected RuntimeError, got a result; an operation on tensors of two devices raises RuntimeError, as in PyTorch")


@case("random joins and cuts (seeded)")
def random_joins(ctx):
    dd = ctx.solution
    rng = random.Random(ctx.seed)
    for _ in range(40):
        shape = rng.choice([(5,), (2, 4), (3, 1), (2, 3, 4), (1, 3, 2), (2, 1, 2, 3)])
        dim = rng.randrange(-len(shape), len(shape))
        parts = []
        for _ in range(rng.randint(1, 4)):
            part = list(shape)
            part[dim] = rng.randint(0, 3)
            parts.append(make(dd, rng, part, rng.choice(NAMES), layout=rng.choice(["plain", "strided"])))
        if rng.random() < 0.2:
            parts.insert(rng.randint(0, len(parts)), blank(dd, (0,), rng.choice(NAMES)))
        if all(tuple(t.shape) == (0,) for _, t in parts):
            dim = 0
        join(dd, "cat", parts, dim, rule=LEGACY if any(t.numel() == 0 for _, t in parts) else None)
        same = [make(dd, rng, shape, rng.choice(NAMES), layout=rng.choice(["plain", "strided"])) for _ in range(rng.randint(1, 3))]
        join(dd, "stack", same, rng.randrange(-len(shape) - 1, len(shape) + 1))
        x = make(dd, rng, shape, rng.choice(NAMES), layout=rng.choice(["plain", "strided"]))
        n = shape[dim]
        split(dd, x, rng.randint(1, n + 1), dim)
        chunk(dd, x, rng.randint(1, n + 2), dim)
        unbind(dd, x, dim)
        cuts = sorted(rng.randint(0, n) for _ in range(rng.randint(0, 3)))
        sizes = [stop - start for start, stop in zip([0, *cuts], [*cuts, n], strict=True)]
        if rng.random() < 0.15:
            sizes[-1] += 1  # the sizes no longer sum to the size of the axis
            ran = split(dd, x, sizes, dim, rule=CUT_ERRORS)
            check.that(ran is None, "the test is wrong: PyTorch accepts sizes with another sum")
        else:
            split(dd, x, sizes, dim)

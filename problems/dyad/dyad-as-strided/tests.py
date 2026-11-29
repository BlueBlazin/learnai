"""Tests for dyad-as-strided, lesson 5 of the chain `dyad` and the milestone of its memory group.

Every result is compared with PyTorch on its record (shape, strides, offset),
contiguity, values, whether it shares the storage of the tensor it came from, and
`_base`. The check that the result is a view comes first, so that a copy is reported
as a copy.

The hidden cases are the gauntlet: seeded random chains of every view operation of
lessons 2 to 5. Each generated call is one whose result the statements of those lessons
define: `permute` always names every axis (`permute(())` on a 0-d tensor), sizes and
storage offsets are never negative, and the arguments that PyTorch refuses are ones for
which a statement names the error.

Which case is written for which mutant:
    diagonal_stride_first_axis, unfold_windows_do_not_overlap     worked_example
    unfold_window_axis_first, unfold_step_not_in_stride           worked_example
    as_strided_offset_relative, as_strided_default_offset_zero    as_strided
    as_strided_unchanged_is_self                                  as_strided
    as_strided_no_bounds_check, bounds_check_assumes_contiguous   as_strided_bounds
    bounds_check_on_empty                                         as_strided_bounds
    diagonal_negative_offset_wrong_axis, diagonal_length_not_clamped   diagonal
    diagonal_axis_in_place, diagonal_copies                       diagonal, writes
    unfold_keeps_partial_window                                   unfold
"""

# ruff: noqa: B023
# The lambdas below close over loop variables on purpose: `dc.both` calls each at once,
# before the loop moves on.

import itertools
import random
import warnings

from learnai.judge import case, check
from learnai.kit import dyadcheck as dc

# PyTorch warns once that mT of a 0-d tensor is deprecated. The random chains reach it.
warnings.filterwarnings("ignore", message="Tensor.mT is deprecated on 0-D tensors")

VIEW = "the result is a view: a new offset, shape, and strides over the same storage"
ROOT = "`_base` is the tensor that owns the storage (the root), not the view it was made from"
NEW = (
    "every operation of this lesson returns a new tensor object whose `_base` is the root, "
    "also when the record does not change"
)
RECORD = (
    "as_strided(size, stride, storage_offset) is the view with exactly that record; the "
    "offset is a position in the storage, and None means the offset of the tensor"
)
BOUNDS = (
    "as_strided raises RuntimeError when the view has an element and its last one, at "
    "offset + sum((size - 1) * stride), lies beyond the storage; a view with no elements "
    "is never refused for its reach"
)
NEGATIVE = "a negative stride raises RuntimeError: strides are never negative in PyTorch"
LENGTHS = "size and stride of different lengths raise RuntimeError"
DIAGONAL = (
    "diagonal removes axes dim1 and dim2 and appends the diagonal as the last axis, with "
    "stride strides[dim1] + strides[dim2]; a positive offset moves the start along dim2, "
    "a negative one along dim1, and the length is the number of elements that exist"
)
UNFOLD = (
    "unfold(dim, size, step): element [..., w, ..., j] is the element w * step + j of "
    "axis dim; axis dim counts the (n - size) // step + 1 windows that fit and a new last "
    "axis of size `size` runs inside a window"
)
SHARED = "a write through a view lands in the storage that the base and every other view read"
GAUNTLET = "every view is an offset, a shape, and strides over the storage of its root"

# Every axis has its own size, and a size of 1 appears in every position.
SHAPES = [(), (4,), (1,), (3, 5), (1, 5), (3, 1), (2, 3, 4), (1, 3, 4), (2, 1, 4), (2, 3, 1)]
SHAPES_4D = [(2, 3, 4, 5), (1, 3, 4, 5), (2, 3, 1, 5), (2, 3, 4, 1)]


def compare(d, t, what, root, rule):
    """`d` is a view of the root's storage with PyTorch's record, values, and `_base`."""
    root_d = root[0]
    check.that(
        isinstance(d, type(root_d)) and d._storage is root_d._storage,
        f"shared storage after {what}: expected a view of the same storage, got a tensor "
        f"with a storage of its own; {VIEW}",
        f"{what}\n  torch  {dc.describe(t)}\n",
    )
    owner = root_d if root_d._base is None else root_d._base
    if d is not root_d:
        got = "None" if d._base is None else "another tensor"
        check.that(
            d._base is owner,
            f"`_base` after {what}: expected the tensor that owns the storage, got {got}; {ROOT}",
        )
    dc.check_view(d, t, what, root=root, rule=rule)


def apply(call, d, t, what, root, rule):
    """Run one view operation on both. Returns the pair, or None when both refuse it."""
    result = dc.both(lambda: call(d), lambda: call(t), what, rule)
    if result is not None:
        if result[1] is not t:  # PyTorch returns the tensor itself only for mT of a 0-d tensor
            dc.check_new_view(result[0], d, what)
        compare(*result, what, root, rule)
    return result


def counting(dd, shape=(3, 4)):
    """An int64 tensor whose element is its storage position."""
    n = 1
    for size in shape:
        n *= size
    return dc.pair(dd, dc.nest(list(range(n)), shape), "int64")


def strided(dd, rng, shape):
    """A tensor of `shape` that is a permuted, stepped slice with an offset, and its root."""
    order = list(range(len(shape)))
    rng.shuffle(order)
    big = [2 * shape[axis] + 1 for axis in order]
    d, t = dc.random_pair(dd, rng, big)
    if not shape:
        return (d, t), (d, t)
    steps = (slice(1, None, 2),) * len(shape)
    back = [order.index(axis) for axis in range(len(shape))]
    return (d[steps].permute(back), t[steps].permute(back)), (d, t)


def random_layout(dd, rng):
    """A tensor laid directly over a storage with random strides (0 included) and an offset."""
    shape = rng.sample([1, 2, 3, 4], rng.randint(0, 3))
    strides = [rng.randint(0, 5) for _ in shape]
    offset = rng.randint(0, 5)
    reach = offset + sum((n - 1) * s for n, s in zip(shape, strides, strict=True))
    flat = dc.values(rng, reach + rng.randint(1, 3), "float32")
    name = f"x (shape {tuple(shape)}, strides {tuple(strides)}, offset {offset})"
    return dc.raw_pair(dd, flat, shape, strides, offset), name


def index_text(index):
    """An index as a learner writes it: `1, ::2, None, ...`."""
    if index == ():
        return "()"
    items = index if isinstance(index, tuple) else (index,)

    def one(item):
        if item is None:
            return "None"
        if item is Ellipsis:
            return "..."
        if isinstance(item, slice):
            start, stop = ("" if v is None else str(v) for v in (item.start, item.stop))
            return f"{start}:{stop}" + ("" if item.step is None else f":{item.step}")
        return repr(item)

    return ", ".join(one(item) for item in items)


def random_index(rng, shape):
    """A random basic index of lesson 2: integers, slices with steps, None, and `...`."""

    def maybe(value, p=0.3):
        return None if rng.random() < p else value

    items = []
    for n in shape:
        r = rng.random()
        if r < 0.3 and n > 0:
            items.append(rng.randint(-n, n - 1))
        elif r < 0.85:
            start = maybe(rng.randint(-n - 1, n + 1))
            stop = maybe(rng.randint(-n - 1, n + 1))
            items.append(slice(start, stop, maybe(rng.randint(1, 3))))
        else:
            items.append(slice(None))
        if rng.random() < 0.15:
            items.append(None)
    if rng.random() < 0.3:
        items = items[: rng.randint(0, len(items))]
    if rng.random() < 0.3:
        i = rng.randint(0, len(items))
        j = rng.randint(i, len(items))
        items[i:j] = [Ellipsis]
    if len(items) == 1 and rng.random() < 0.5:
        return items[0]
    return tuple(items)


def random_op(rng, ndim, shape):
    """One random view operation of lessons 2 to 5: `(call, text)`."""
    kind = rng.choice(
        ["index", "permute", "transpose", "mT", "squeeze", "unsqueeze", "contiguous"]
        + ["as_strided", "diagonal", "diagonal", "unfold", "unfold"]
    )
    if kind == "index":
        index = random_index(rng, shape)
        return (lambda x: x[index]), f"[{index_text(index)}]"
    if kind == "permute":
        dims = list(range(ndim))
        rng.shuffle(dims)
        dims = [k - ndim if rng.random() < 0.3 else k for k in dims]
        if not dims:  # a 0-d tensor: the spelling of lesson 3, never `permute()`
            return (lambda x: x.permute(())), ".permute(())"
        if rng.random() < 0.5:
            return (lambda x: x.permute(dims)), f".permute({dims})"
        return (lambda x: x.permute(*dims)), f".permute({', '.join(map(str, dims))})"
    if kind == "transpose":
        i, j = (rng.randint(-ndim, ndim) for _ in range(2))
        return (lambda x: x.transpose(i, j)), f".transpose({i}, {j})"
    if kind == "mT":
        return (lambda x: x.mT), ".mT"
    if kind == "squeeze":
        r = rng.random()
        if r < 0.3:
            return (lambda x: x.squeeze()), ".squeeze()"
        if r < 0.8:
            dim = rng.randint(-ndim - 1, ndim)
            return (lambda x: x.squeeze(dim)), f".squeeze({dim})"
        dims = tuple(rng.sample(range(ndim), rng.randint(1, ndim))) if ndim else (0,)
        return (lambda x: x.squeeze(dims)), f".squeeze({dims})"
    if kind == "unsqueeze":
        dim = rng.randint(-ndim - 2, ndim + 1)
        return (lambda x: x.unsqueeze(dim)), f".unsqueeze({dim})"
    if kind == "contiguous":
        return (lambda x: x.contiguous()), ".contiguous()"
    if kind == "as_strided":
        size = [rng.choice([0, 1, 1, 2, 2, 3, 3]) for _ in range(rng.randint(0, 3))]
        stride = [rng.randint(0, 3) for _ in size]
        offset = None if rng.random() < 0.3 else rng.randint(0, 4)
        if rng.random() < 0.5:
            size, stride = tuple(size), tuple(stride)
        if offset is None:
            return (lambda x: x.as_strided(size, stride)), f".as_strided({size}, {stride})"
        return (
            lambda x: x.as_strided(size, stride, offset)
        ), f".as_strided({size}, {stride}, {offset})"
    if kind == "diagonal":
        offset = rng.randint(-3, 3)
        dim1, dim2 = (rng.randint(-ndim, max(ndim - 1, 0)) for _ in range(2))
        if rng.random() < 0.1:
            dim2 = ndim
        return (
            lambda x: x.diagonal(offset, dim1, dim2)
        ), f".diagonal({offset}, {dim1}, {dim2})"
    dim = rng.randint(-ndim, max(ndim - 1, 0))
    n = shape[dim] if ndim else 1
    size, step = rng.randint(0, n + 1), rng.randint(0, 3)
    if rng.random() < 0.1:  # an axis out of range, with a size and a step that are valid
        dim, size, step = ndim + 1, 1, 1
    return (lambda x: x.unfold(dim, size, step)), f".unfold({dim}, {size}, {step})"


def run_chain(dd, rng, d, t, steps, rule=GAUNTLET, name="x"):
    """Apply random view operations to both, comparing after every step.

    When PyTorch refuses an operation dyad must refuse it too, and the chain goes on
    from the tensor before it. Returns the number of operations that were compared.
    """
    root = (d, t)
    compared = 0
    for _ in range(steps):
        call, text = random_op(rng, d.dim(), d.shape)
        what = name + text
        if text == ".contiguous()":
            packed = d.contiguous()
            same = "contiguous() returns the tensor itself when it is contiguous, else a copy"
            check.that(
                (packed is d) == t.is_contiguous(),
                f"{what}: expected {'the tensor itself' if t.is_contiguous() else 'a copy'}; {same}",
                f"{what}\n  dyad   {dc.describe(d)}\n  torch  {dc.describe(t)}\n",
            )
            if packed is not d:
                dc.check(packed, t.contiguous(), what, dd=dd, exact=True, rule=same)
                dc.check_fresh(packed, what, same)
                d, t, name = packed, t.contiguous(), what
                root = (d, t)
            compared += 1
            continue
        result = apply(call, d, t, what, root, rule)
        compared += 1
        if result is not None and result[1].numel() <= 400 and result[1].dim() <= 6:
            d, t = result
            name = what
    return compared


@case(
    "the statement's example: as_strided, diagonal, and the offset and strides of unfold",
    public=True,
)
def worked_example(ctx):
    dd = ctx.solution
    d, t = counting(dd)
    for size, stride, offset in [((2, 2), (4, 1), 1), ((2, 3), (0, 1), 4), ((2, 3), (4, 2), 3)]:
        what = f"x.as_strided({size}, {stride}, {offset})"
        apply(lambda x: x.as_strided(size, stride, offset), d, t, what, (d, t), RECORD)
    view_d, view_t = d[1:], t[1:]
    apply(lambda x: x.as_strided((2,), (1,)), view_d, view_t, "x[1:].as_strided((2,), (1,))", (d, t), RECORD)
    apply(lambda x: x.as_strided((2,), (1,), 1), view_d, view_t, "x[1:].as_strided((2,), (1,), 1)", (d, t), RECORD)
    dc.check_raises(
        lambda: d.as_strided((2, 3), (4, 2), 4),
        lambda: t.as_strided((2, 3), (4, 2), 4),
        "x.as_strided((2, 3), (4, 2), 4) on a storage of 12 cells",
        BOUNDS,
    )
    for args in [(), (-1,), (1,), (3,), (4,), (1, 1, 0)]:
        what = f"x.diagonal({', '.join(map(str, args))})"
        apply(lambda x: x.diagonal(*args), d, t, what, (d, t), DIAGONAL)
    got = d.diagonal(-1).tolist()
    check.that(got == [4, 9], f"x.diagonal(-1).tolist(): expected [4, 9], got {got}; {DIAGONAL}")
    z_d, z_t = counting(dd, (2, 3, 4))
    apply(lambda x: x.diagonal(1, 1, 2), z_d, z_t, "z.diagonal(1, 1, 2) on shape (2, 3, 4)", (z_d, z_t), DIAGONAL)
    r_d, r_t = counting(dd, (7,))
    for size, step in [(3, 2), (3, 1), (2, 3)]:
        what = f"arange(7).unfold(0, {size}, {step})"
        apply(lambda x: x.unfold(0, size, step), r_d, r_t, what, (r_d, r_t), UNFOLD)
    apply(lambda x: x.unfold(1, 2, 2), d, t, "x.unfold(1, 2, 2)", (d, t), UNFOLD)
    apply(lambda x: x.unfold(0, 2, 1), d, t, "x.unfold(0, 2, 1)", (d, t), UNFOLD)
    got = d.unfold(0, 2, 1)[0, 1].tolist()
    check.that(got == [1, 5], f"x.unfold(0, 2, 1)[0, 1].tolist(): expected [1, 5], got {got}; {UNFOLD}")
    check.that(
        d._storage.tolist() == list(range(12)),
        "storage of x after these views: a view changes the record and never a cell",
    )


@case("as_strided: any record, the default offset, an offset outside the view, no-op records", public=True)
def as_strided(ctx):
    dd = ctx.solution
    d, t = counting(dd, (24,))
    for size, stride, offset in [
        ((2, 3, 4), (12, 4, 1), 0),
        ((4, 3, 2), (1, 4, 12), 0),
        ((3, 2), (7, 2), 5),
        ([2, 2], [3, 1], 1),
        ((2, 2), [3, 1], None),
        ((5,), (0,), 23),
        ((2, 3), (0, 0), 7),
        ((1, 1), (9, 9), 23),
        ((), (), 5),
        ((), (), 23),
        ((24,), (1,), None),
        ((0,), (1,), 3),
        ((3, 0), (2, 5), 1),
    ]:
        args = (size, stride) if offset is None else (size, stride, offset)
        what = f"x.as_strided({', '.join(map(str, args))}) on a storage of 24 cells"
        apply(lambda x: x.as_strided(*args), d, t, what, (d, t), RECORD)
    # The offset is a storage position: None keeps the offset of the tensor, and a number
    # is not counted from the tensor's own first element.
    for view, name in [(lambda x: x[3:], "x[3:]"), (lambda x: x[4::2], "x[4::2]")]:
        v_d, v_t = view(d), view(t)
        for args in [((2, 2), (3, 1)), ((2, 2), (3, 1), 0), ((2, 2), (3, 1), 1), ((3,), (2,), 9)]:
            what = f"{name}.as_strided({', '.join(map(str, args))})"
            apply(lambda x: x.as_strided(*args), v_d, v_t, what, (d, t), RECORD)
        what = f"{name}.as_strided((), ())"
        apply(lambda x: x.as_strided((), ()), v_d, v_t, what, (d, t), RECORD)
    # The shape and strides of the tensor are not used: any view of x gives the same result.
    odd_d, odd_t = d[1::5].unsqueeze(0), t[1::5].unsqueeze(0)
    apply(lambda x: x.as_strided((2, 3), (4, 1), 2), odd_d, odd_t, "x[1::5].unsqueeze(0).as_strided((2, 3), (4, 1), 2)", (d, t), RECORD)
    # A record that equals the tensor's own still makes a new view.
    m_d, m_t = counting(dd)
    for source_d, source_t, name in [(m_d, m_t, "x"), (m_d[1:, ::2], m_t[1:, ::2], "x[1:, ::2]")]:
        size, stride = source_d.shape, source_d.stride()
        for args in [(size, stride), (size, stride, source_d.storage_offset())]:
            what = f"{name}.as_strided({', '.join(map(str, args))})"
            got = source_d.as_strided(*args)
            check.that(got is not source_d, f"{what}: expected a new tensor object; {NEW}")
            check.that(got._base is m_d, f"`_base` after {what}: expected x, the root; {NEW}")
            apply(lambda x: x.as_strided(*args), source_d, source_t, what, (m_d, m_t), NEW)


@case("as_strided refuses negative strides, unequal lengths, and a view that leaves the storage", public=True)
def as_strided_bounds(ctx):
    dd = ctx.solution
    d, t = counting(dd, (24,))
    for size, stride in [((2, 2), (-1, 1)), ((2,), (-1,)), ((1, 3), (-2, 0)), ((0,), (-1,))]:
        what = f"x.as_strided({size}, {stride})"
        dc.check_raises(lambda: d.as_strided(size, stride), lambda: t.as_strided(size, stride), what, NEGATIVE)
    for size, stride in [((2,), (1, 1)), ((2, 2), (1,)), ((), (1,)), ((3,), ())]:
        what = f"x.as_strided({size}, {stride})"
        dc.check_raises(lambda: d.as_strided(size, stride), lambda: t.as_strided(size, stride), what, LENGTHS)
    # Pairs of records: the first reaches cell 23, the last cell of the storage, and the
    # second reaches cell 24.
    for size, stride, offset in [
        ((24,), (1,), 0), ((24,), (1,), 1),
        ((2, 3), (12, 5), 1), ((2, 3), (12, 5), 2),
        ((2, 2), (3, 1), 19), ((2, 2), (3, 1), 20),
        ((4, 6), (6, 1), 0), ((4, 6), (6, 1), 1),
        ((3, 4), (10, 1), 0), ((3, 4), (10, 1), 1),
        ((), (), 23), ((), (), 24),
        ((1, 1), (50, 50), 23), ((1, 1), (50, 50), 24),
        ((6,), (0,), 23), ((6,), (0,), 24),
        ((3, 9), (0, 2), 7), ((3, 9), (0, 2), 8),
        ((20, 20), (3, 1), 0), ((2,), (30,), 0),
    ]:  # fmt: skip
        what = f"x.as_strided({size}, {stride}, {offset}) on a storage of 24 cells"
        apply(lambda x: x.as_strided(size, stride, offset), d, t, what, (d, t), BOUNDS)
    # The bound is the storage, not the tensor as_strided is called on.
    v_d, v_t = d[20:], t[20:]
    for args in [((6,), (1,), 18), ((5,), (1,)), ((4,), (1,)), ((2, 3), (4, 2), 15), ((2, 3), (4, 2), 16)]:
        what = f"x[20:].as_strided({', '.join(map(str, args))}) on a storage of 24 cells"
        apply(lambda x: x.as_strided(*args), v_d, v_t, what, (d, t), BOUNDS)
    # A view with no elements reaches no cell.
    for size, stride, offset in [((0,), (1,), 100), ((0, 5), (100, 100), 3), ((3, 0), (9, 9), 24), ((2, 0, 2), (30, 1, 30), 0)]:
        what = f"x.as_strided({size}, {stride}, {offset}) on a storage of 24 cells"
        apply(lambda x: x.as_strided(size, stride, offset), d, t, what, (d, t), BOUNDS)


@case("diagonal: every offset and pair of axes; axes of size 1; errors", public=True)
def diagonal(ctx):
    dd = ctx.solution
    rng = random.Random(ctx.seed)
    for shape in [(3, 4), (3, 1), (1, 4), (2, 3, 4), (1, 3, 4)]:
        d, t = counting(dd, shape)
        dims = range(-len(shape), len(shape))
        for offset, dim1, dim2 in itertools.product(range(-4, 5), dims, dims):
            what = f"x.diagonal({offset}, {dim1}, {dim2}) on shape {shape}"
            apply(lambda x: x.diagonal(offset, dim1, dim2), d, t, what, (d, t), DIAGONAL)
        apply(lambda x: x.diagonal(), d, t, f"x.diagonal() on shape {shape}", (d, t), DIAGONAL)
        apply(lambda x: x.diagonal(dim1=-1, dim2=0), d, t, f"x.diagonal(dim1=-1, dim2=0) on shape {shape}", (d, t), DIAGONAL)
    for shape in [(2, 3), (2, 3, 4)]:
        (d, t), root = strided(dd, rng, shape)
        dims = range(len(shape))
        for offset, dim1, dim2 in itertools.product(range(-3, 4), dims, dims):
            what = f"x.diagonal({offset}, {dim1}, {dim2}) with x a permuted, stepped view of shape {shape}"
            apply(lambda x: x.diagonal(offset, dim1, dim2), d, t, what, root, DIAGONAL)
    d, t = counting(dd, (2, 3, 4))
    same = "two equal axes raise RuntimeError, also when one is written from the end"
    for dim1, dim2 in [(0, 0), (1, 1), (1, -2), (-1, 2)]:
        what = f"x.diagonal(0, {dim1}, {dim2}) on shape (2, 3, 4)"
        dc.check_raises(lambda: d.diagonal(0, dim1, dim2), lambda: t.diagonal(0, dim1, dim2), what, same)
    out = "an axis out of range raises IndexError"
    for dim1, dim2 in [(0, 3), (3, 0), (-4, 1), (0, -4)]:
        what = f"x.diagonal(0, {dim1}, {dim2}) on shape (2, 3, 4)"
        dc.check_raises(lambda: d.diagonal(0, dim1, dim2), lambda: t.diagonal(0, dim1, dim2), what, out)
    one_d, one_t = counting(dd, (5,))
    dc.check_raises(lambda: one_d.diagonal(), lambda: one_t.diagonal(), "x.diagonal() on shape (5,)", "the default dim2 = 1 is out of range for a tensor with one axis: IndexError")
    dc.check_raises(lambda: one_d.diagonal(0, 0, 0), lambda: one_t.diagonal(0, 0, 0), "x.diagonal(0, 0, 0) on shape (5,)", same)
    zero_d, zero_t = dc.pair(dd, 5.0)
    dc.check_raises(lambda: zero_d.diagonal(), lambda: zero_t.diagonal(), "x.diagonal() on a 0-d tensor", out)
    dc.check_raises(lambda: zero_d.diagonal(0, 0, -1), lambda: zero_t.diagonal(0, 0, -1), "x.diagonal(0, 0, -1) on a 0-d tensor",
                    "a 0-d tensor accepts 0 and -1 as an axis, and they are the same axis: RuntimeError")  # fmt: skip


@case("unfold: every axis, size, and step; windows that overlap, touch, and skip; errors", public=True)
def unfold(ctx):
    dd = ctx.solution
    rng = random.Random(ctx.seed)
    for shape in [(7,), (1,), (3, 5), (2, 3, 4), (2, 1, 4)]:
        d, t = counting(dd, shape)
        for dim in range(-len(shape), len(shape)):
            n = shape[dim]
            for size, step in itertools.product(range(n + 2), range(4)):
                what = f"x.unfold({dim}, {size}, {step}) on shape {shape}"
                apply(lambda x: x.unfold(dim, size, step), d, t, what, (d, t), UNFOLD)
    for shape in [(6,), (3, 5)]:
        (d, t), root = strided(dd, rng, shape)
        for dim in range(len(shape)):
            for size, step in itertools.product(range(1, shape[dim] + 1), range(1, 4)):
                what = f"x.unfold({dim}, {size}, {step}) with x a permuted, stepped view of shape {shape}"
                apply(lambda x: x.unfold(dim, size, step), d, t, what, root, UNFOLD)
    d, t = counting(dd, (3, 5))
    for dim, size, step, rule in [
        (1, 6, 1, "a size above the size of the axis raises RuntimeError"),
        (0, 4, 2, "a size above the size of the axis raises RuntimeError"),
        (1, 2, 0, "a step below 1 raises RuntimeError"),
        (1, 2, -1, "a step below 1 raises RuntimeError"),
        (2, 1, 1, "an axis out of range raises IndexError"),
        (-3, 1, 1, "an axis out of range raises IndexError"),
    ]:
        what = f"x.unfold({dim}, {size}, {step}) on shape (3, 5)"
        dc.check_raises(lambda: d.unfold(dim, size, step), lambda: t.unfold(dim, size, step), what, rule)
    zero = "a 0-d tensor counts as one axis of size 1: the result has shape (size,) and strides (1,)"
    base_d, base_t = counting(dd, (7,))
    for source_d, source_t, root, name in [
        (*dc.pair(dd, 5.0), None, "a 0-d tensor"),
        (base_d[5], base_t[5], (base_d, base_t), "x[5], a 0-d view at offset 5,"),
    ]:
        root = root or (source_d, source_t)
        for dim, size, step in [(0, 1, 1), (-1, 1, 3), (0, 0, 1), (0, 0, 2), (0, 2, 1), (0, 1, 0), (1, 1, 1)]:
            what = f"unfold({dim}, {size}, {step}) on {name}"
            apply(lambda x: x.unfold(dim, size, step), source_d, source_t, what, root, zero)


@case("writes through a diagonal and through overlapping windows reach the base", public=True)
def writes(ctx):
    dd = ctx.solution
    d, t = counting(dd)
    diag_d, diag_t = d.diagonal(), t.diagonal()
    diag_d[1], diag_t[1] = -5, -5
    dc.check_view(d, t, "d = x.diagonal(); d[1] = -5, read through x", rule=SHARED)
    low_d, low_t = d.diagonal(-1), t.diagonal(-1)
    low_d[-1], low_t[-1] = 77, 77
    dc.check_view(d, t, "x.diagonal(-1)[-1] = 77, read through x", rule=SHARED)
    r_d, r_t = counting(dd, (7,))
    w_d, w_t = r_d.unfold(0, 3, 2), r_t.unfold(0, 3, 2)
    w_d[1, 0], w_t[1, 0] = 99, 99
    overlap = (
        "overlapping windows share cells: w[1, 0] and w[0, 2] of x.unfold(0, 3, 2) are both "
        "cell 2; " + SHARED
    )
    what = "w = x.unfold(0, 3, 2); w[1, 0] = 99"
    got = w_d[0, 2].item()
    check.that(got == 99, f"w[0, 2] after {what}: expected 99, got {got}; {overlap}")
    compare(w_d, w_t, f"{what}, read through w", (r_d, r_t), overlap)
    dc.check_view(r_d, r_t, f"{what}, read through x", rule=overlap)
    check.that(
        r_d._version == 1 and w_d._version == 1,
        f"`_version` of x and w after {what}: expected 1 and 1, got {r_d._version} and "
        f"{w_d._version}; {SHARED}",
    )
    s_d, s_t = d.as_strided((2, 3), (0, 1), 4), t.as_strided((2, 3), (0, 1), 4)
    s_d[0, 1], s_t[0, 1] = -1, -1
    compare(s_d, s_t, "s = x.as_strided((2, 3), (0, 1), 4); s[0, 1] = -1, read through s", (d, t), SHARED)
    dc.check_view(d, t, "s = x.as_strided((2, 3), (0, 1), 4); s[0, 1] = -1, read through x", rule=SHARED)


@case("diagonal and unfold on four axes, on sizes of 1 in every position, and on empty axes")
def more_axes(ctx):
    dd = ctx.solution
    rng = random.Random(ctx.seed)
    for shape in SHAPES_4D:
        (d, t), root = strided(dd, rng, shape)
        name = f"x (shape {shape}, a permuted, stepped view)"
        for offset, dim1, dim2 in itertools.product((-2, -1, 0, 1, 3), range(4), range(-4, 0)):
            what = f"{name}.diagonal({offset}, {dim1}, {dim2})"
            apply(lambda x: x.diagonal(offset, dim1, dim2), d, t, what, root, DIAGONAL)
        for dim in range(4):
            for size, step in [(1, 1), (2, 1), (shape[dim], 1), (1, 2), (2, 3), (0, 1)]:
                what = f"{name}.unfold({dim}, {size}, {step})"
                apply(lambda x: x.unfold(dim, size, step), d, t, what, root, UNFOLD)
    for shape in SHAPES:
        (d, t), root = strided(dd, rng, shape)
        name = f"x (shape {shape}, a permuted, stepped view)"
        for dim in range(-max(len(shape), 1), max(len(shape), 1)):
            n = shape[dim] if shape else 1
            for size, step in itertools.product(range(n + 2), range(3)):
                what = f"{name}.unfold({dim}, {size}, {step})"
                apply(lambda x: x.unfold(dim, size, step), d, t, what, root, UNFOLD)
    base_d, base_t = counting(dd, (2, 3, 4))
    for view, name in [(lambda x: x[:, :0], "x[:, :0]"), (lambda x: x[:0], "x[:0]"), (lambda x: x[..., 4:], "x[..., 4:]")]:
        e_d, e_t = view(base_d), view(base_t)
        for offset, (dim1, dim2) in itertools.product((-1, 0, 1), [(0, 1), (1, 2), (2, 0)]):
            what = f"{name}.diagonal({offset}, {dim1}, {dim2}) on shape (2, 3, 4)"
            apply(lambda x: x.diagonal(offset, dim1, dim2), e_d, e_t, what, (base_d, base_t), DIAGONAL)
        for dim, size, step in [(0, 0, 1), (1, 0, 1), (1, 1, 1), (2, 1, 2), (0, 1, 1), (2, 0, 3)]:
            what = f"{name}.unfold({dim}, {size}, {step}) on shape (2, 3, 4)"
            apply(lambda x: x.unfold(dim, size, step), e_d, e_t, what, (base_d, base_t), UNFOLD)


@case("as_strided with seeded random records over storages of random length")
def random_records(ctx):
    dd = ctx.solution
    rng = random.Random(ctx.seed)
    for _ in range(300):
        cells = rng.randint(1, 30)
        d, t = dc.random_pair(dd, rng, (cells,), rng.choice(["float32", "int64"]))
        if rng.random() < 0.4:
            start = rng.randint(0, cells)
            d_view, t_view, name = d[start:], t[start:], f"x[{start}:]"
        else:
            d_view, t_view, name = d, t, "x"
        size = [rng.choice([0, 1, 2, 2, 3, 3, 4]) for _ in range(rng.randint(0, 3))]
        stride = [rng.randint(0, 6) for _ in size]
        if rng.random() < 0.05 and stride:
            stride[rng.randrange(len(stride))] = -rng.randint(1, 3)
        if rng.random() < 0.05:
            stride = stride + [1] if rng.random() < 0.5 else stride[:-1]
        # Aim near the edge of the storage, so that both sides of the bound are hit.
        if len(size) == len(stride):
            reach = sum((max(n, 1) - 1) * s for n, s in zip(size, stride, strict=True))
            offset = max(cells - 1 - reach + rng.choice([-2, -1, 0, 0, 1, 2]), 0)
        else:
            offset = 0
        args = (size, stride) if rng.random() < 0.2 else (size, stride, offset)
        what = f"{name}.as_strided({', '.join(map(str, args))}) on a storage of {cells} cells"
        rule = NEGATIVE if any(s < 0 for s in stride) else BOUNDS
        apply(lambda x: x.as_strided(*args), d_view, t_view, what, (d, t), rule)


@case("the gauntlet: random chains of every view operation of lessons 2 to 5 on random shapes")
def gauntlet(ctx):
    dd = ctx.solution
    rng = random.Random(ctx.seed)
    compared = 0
    for _ in range(300):
        shape = rng.choice([*SHAPES, SHAPES_4D[0]])
        d, t = dc.random_pair(dd, rng, shape, rng.choice(["float32", "int64"]))
        compared += run_chain(dd, rng, d, t, 6, name=f"x (shape {shape})")
    ctx.metric("view operations compared with PyTorch", compared)


@case("the gauntlet on tensors built with unusual strides and offsets")
def gauntlet_strided(ctx):
    dd = ctx.solution
    rng = random.Random(ctx.seed)
    compared = 0
    for _ in range(150):
        (d, t), name = random_layout(dd, rng)
        compared += run_chain(dd, rng, d, t, 4, name=name)
    for _ in range(60):
        shape = rng.choice(SHAPES[1:] + SHAPES_4D)
        (d, t), root = strided(dd, rng, shape)
        call, text = random_op(rng, d.dim(), d.shape)
        if text != ".contiguous()":
            apply(call, d, t, f"x (shape {shape}, a permuted, stepped view){text}", root, GAUNTLET)
            compared += 1
    ctx.metric("view operations compared with PyTorch", compared)


@case("the gauntlet on a device with opaque buffers: a view never looks inside a buffer")
def gauntlet_opaque(ctx):
    dd = ctx.solution
    device = dc.opaque_device(dd)
    rng = random.Random(ctx.seed)
    rule = "a view operation is arithmetic on offset, shape, and strides and never looks inside a buffer"
    for _ in range(60):
        shape = rng.choice([*SHAPES, SHAPES_4D[0]])
        d, t = dc.random_pair(dd, rng, shape, "float32", device)
        run_chain(dd, rng, d, t, 5, rule=rule, name=f"x (shape {shape})")

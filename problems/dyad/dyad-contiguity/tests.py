"""Tests for dyad-contiguity, lesson 4 of the chain `dyad`.

`strided_positions` is compared with the address formula. The kernels `copy` and `fill`
are called directly with `View` records over buffers of the python device and compared
with PyTorch's `copy_` and `fill_` on the same layout: the whole destination storage is
compared, so a write outside the destination view shows. `is_contiguous()` is compared
with PyTorch on views and on tensors laid directly over a storage.

A clone is laid out contiguously in dyad, where PyTorch keeps the strides of a dense
source (the statement says so). Clones are therefore compared with PyTorch on shape,
dtype, and values, and with dyad's own rule for the layout (`dc.check_fresh`).

Which case is written for which mutant:
    copy_reads_row_major, clone_keeps_layout                    worked_example
    size_one_axes_not_skipped, empty_not_contiguous             contiguity
    contiguous_needs_offset_zero                                contiguity
    carry_resets_wrong_axis, reset_one_step_short               positions
    stride_zero_breaks_range, zero_size_axis_yields_offset      positions
    copy_writes_row_major                                       kernels
    contiguous_always_copies, clone_shares_storage              copies
    full_always_float32, arange_floors_count                    factories
    arange_dtype_from_start, arange_counts_by_adding            factories
    negative_size_by_product                                    factories
    arange_int64_casts_elements                                 arange_arguments
    clone_reads_elements                                        kernel_calls

A float `arange` is compared with PyTorch within the tolerance of the dtype
(`dc.tolerance`), not exactly: PyTorch 2.15 differs from the statement's
`start + i * step` in the last bit (`arange(0, 2, 0.1)` at indices 9, 13, and 14). The
number of elements is compared exactly.

No case passes an input whose result the statement does not define. In particular the
arguments of `arange` are ints and floats, never bools.
"""

# ruff: noqa: B023
# The lambdas below close over loop variables on purpose: `dc.both` calls each at once,
# before the loop moves on.

import itertools
import math
import random

import torch

from learnai.judge import case, check
from learnai.kit import dyadcheck as dc

ORDER = (
    "strided_positions yields offset + sum(i_d * strides[d]) for every index, the last "
    "index fastest"
)
CARRY = (
    ORDER + "; a reset takes back size * stride of the axis that overflowed, and then the "
    "axis to its left advances by its own stride"
)
ZERO_STRIDE = (
    "with a stride of 0 the index still advances and the position stays, so one position is "
    "yielded once per index; arithmetic on the position does that by itself, and a run made "
    "with `range` needs its own branch, because `range` cannot step by 0"
)
NO_ELEMENTS = "a shape with a 0 in it has no elements, so strided_positions yields nothing"
ZERO_D = "a 0-d view has one element, at its offset"
COPY = (
    "copy(dst, src) walks each view by its own offset and strides, casts to the dtype of "
    "dst, and changes only the cells that dst covers"
)
FILL = (
    "fill(dst, value) writes the value, cast to the dtype of dst, to the cells that dst "
    "covers and to no other cell"
)
CONTIGUOUS = (
    "a tensor is contiguous when every axis whose size is not 1 has the stride that is "
    "the product of the sizes to its right; an axis of size 1 is skipped, a tensor with "
    "no elements is contiguous, and the offset plays no part"
)
SELF = "contiguous() returns the tensor itself when it is already contiguous, and never copies it"
CLONE = (
    "clone() copies the elements in row-major order into a new storage of exactly numel() "
    "cells: offset 0, contiguous strides, `_base` None"
)
OWN = "a clone owns its storage: a write to the clone never reaches the tensor it came from"
FACTORY = (
    "a factory returns a tensor that owns a new storage of exactly its elements, in "
    "row-major order"
)
DTYPE = (
    "zeros and ones are float32 unless dtype is given; full takes the dtype of its Python "
    "scalar; arange is int64 when start, end, and step are all ints and float32 otherwise"
)
COUNT = (
    "arange has ceil((end - start) / step) elements, with the division done once in Python "
    "floats; adding step until end is reached counts differently, because the sum collects "
    "rounding errors"
)
NEGATIVE = "a negative size raises RuntimeError, whatever the other sizes are"
INT64 = (
    "with dtype=dd.int64 the count comes from start, end, and step as given, and then start "
    "and step are truncated to ints before the elements are computed"
)
KERNEL = (
    "clone is one call of the copy kernel, full and ones are one call of the fill kernel, "
    "zeros runs no kernel, and the front end reads and writes no single element"
)

# Every axis has its own size, and a size of 1 appears in every position.
SHAPES = [(), (4,), (1,), (3, 5), (1, 5), (3, 1), (2, 3, 4), (1, 3, 4), (2, 1, 4), (2, 3, 1)]
SHAPES += [(2, 3, 4, 5)]
DTYPES = ("float32", "float64", "int64", "bool")


def record(offset, shape, strides):
    return f"offset {offset}, shape {tuple(shape)}, strides {tuple(strides)}"


def formula(offset, shape, strides):
    """The positions of a record in row-major order, by the address formula."""
    return [
        offset + sum(i * s for i, s in zip(index, strides, strict=True))
        for index in itertools.product(*map(range, shape))
    ]


def check_positions(dd, offset, shape, strides, rule):
    what = f"strided_positions of a view with {record(offset, shape, strides)}"
    want = formula(offset, shape, strides)
    view = dd.View(None, offset, tuple(shape), tuple(strides))
    try:
        # One more than expected is enough to see a walk that does not stop.
        got = list(itertools.islice(dd.strided_positions(view), len(want) + 1))
    except NotImplementedError:
        raise
    except Exception as error:  # noqa: BLE001
        check.that(False, f"{what}: raised {type(error).__name__}: {error}; {rule}")
    detail = f"{what}\n  expected  {want}\n  got       {got}\n"
    if len(got) != len(want):
        count = f"more than {len(want)}" if len(got) > len(want) else str(len(got))
        check.that(False, f"{what}: expected {len(want)} positions, got {count}; {rule}", detail)
    indices = list(itertools.product(*map(range, shape)))
    for k, (g, w) in enumerate(zip(got, want, strict=True)):
        if g == w:
            continue
        # The index of the place and of the one before it show which axes carried.
        where = f"the position at place {k} of the walk (counting from 0), index {indices[k]}"
        if k:
            before, here = indices[k - 1], indices[k]
            changed = [d for d in range(len(shape)) if before[d] != here[d]]
            resets = [f"axis {d} resets to 0" for d in reversed(changed[1:])]
            moves = ", ".join([*resets, f"axis {changed[0]} advances"])
            where += f", which follows index {before}"
            detail += f"  place {k - 1}  index {before}  position {want[k - 1]}\n"
            detail += f"  place {k}  index {here}  position {w}, got {g}  ({moves})\n"
        check.that(False, f"{what}: {where}: expected {w}, got {g}; {rule}", detail)


def run_kernel(call, what, rule):
    try:
        result = call()
    except NotImplementedError:
        raise
    except Exception as error:  # noqa: BLE001
        check.that(False, f"{what}: raised {type(error).__name__}: {error}; {rule}")
    check.that(result is None, f"{what}: a kernel returns None, got {result!r}; {rule}")


def check_copy(dd, dst, src, shape, rule=COPY):
    """`dst` and `src` are (flat values, dtype name, offset, strides) over one shape."""
    (dst_flat, dst_dtype, dst_offset, dst_strides) = dst
    (src_flat, src_dtype, src_offset, src_strides) = src
    device = dd.PythonDevice()
    out = device.upload(list(dst_flat), dc.dyad_dtype(dd, dst_dtype))
    data = device.upload(list(src_flat), dc.dyad_dtype(dd, src_dtype))
    what = (
        f"copy(dst, src) with dst ({dst_dtype}, {record(dst_offset, shape, dst_strides)}) and "
        f"src ({src_dtype}, {record(src_offset, shape, src_strides)})"
    )
    run_kernel(
        lambda: device.copy(
            dd.View(out, dst_offset, tuple(shape), tuple(dst_strides)),
            dd.View(data, src_offset, tuple(shape), tuple(src_strides)),
        ),
        what,
        rule,
    )
    t_out = torch.tensor(list(dst_flat), dtype=dc.torch_dtype(dst_dtype))
    t_data = torch.tensor(list(src_flat), dtype=dc.torch_dtype(src_dtype))
    t_out.as_strided(tuple(shape), tuple(dst_strides), dst_offset).copy_(
        t_data.as_strided(tuple(shape), tuple(src_strides), src_offset)
    )
    got, want = device.download(out), t_out.tolist()
    check.that(
        got == want and repr(got) == repr(want),
        f"storage of dst after {what}: expected {want}, got {got}; {rule}",
        f"storage of dst before  {list(dst_flat)}\nstorage of src         {list(src_flat)}\n",
    )
    check.that(
        device.download(data) == t_data.tolist(),
        f"storage of src after {what}: copy must not change src; {rule}",
    )


def check_fill(dd, flat, dtype, offset, shape, strides, value, rule=FILL):
    device = dd.PythonDevice()
    out = device.upload(list(flat), dc.dyad_dtype(dd, dtype))
    what = f"fill(dst, {value!r}) with dst ({dtype}, {record(offset, shape, strides)})"
    run_kernel(
        lambda: device.fill(dd.View(out, offset, tuple(shape), tuple(strides)), value), what, rule
    )
    t_out = torch.tensor(list(flat), dtype=dc.torch_dtype(dtype))
    t_out.as_strided(tuple(shape), tuple(strides), offset).fill_(value)
    got, want = device.download(out), t_out.tolist()
    check.that(
        got == want and repr(got) == repr(want),
        f"storage of dst after {what}: expected {want}, got {got}; {rule}",
        f"storage of dst before  {list(flat)}\n",
    )


def check_contiguity(d, t, what, rule=CONTIGUOUS):
    got = d.is_contiguous()
    want = t.is_contiguous()
    check.that(
        got is want,
        f"is_contiguous() of {what}: expected {want}, got {got!r}; {rule}",
        f"{what}\n  {record(d.storage_offset(), d.shape, d.stride())}\n",
    )


def check_copies(dd, d, t, what):
    """`is_contiguous`, `contiguous`, and `clone` of one tensor against PyTorch."""
    check_contiguity(d, t, what)
    state = f"{what}\n  {record(d.storage_offset(), d.shape, d.stride())}\n"
    packed = d.contiguous()
    if t.is_contiguous():
        check.that(
            packed is d,
            f"{what}.contiguous(): expected the tensor itself (it is contiguous), got "
            f"another tensor; {SELF}",
            state,
        )
    else:
        dc.check(packed, t.contiguous(), f"{what}.contiguous()", dd=dd, exact=True, rule=CLONE)
        dc.check_fresh(packed, f"{what}.contiguous()", CLONE)
    copy = d.clone()
    dc.check(copy, t, f"{what}.clone()", dd=dd, exact=True, rule=CLONE)
    dc.check_fresh(copy, f"{what}.clone()", CLONE)
    check.that(
        copy._storage is not d._storage and copy._storage.device is d._storage.device,
        f"{what}.clone(): expected a new storage on the device of the tensor; {OWN}",
        state,
    )


def counting(dd, dtype="int64"):
    """`x` of the statement: shape (3, 4), element = its storage position."""
    return dc.pair(dd, dc.nest(list(range(12)), (3, 4)), dtype)


def distinct_layout(rng, shape):
    """Strides and an offset under which every index has its own cell: a stepped,
    permuted slice of a contiguous block. Returns `(offset, strides, cells)`."""
    order = list(range(len(shape)))
    rng.shuffle(order)
    steps = [rng.randint(1, 2) for _ in shape]
    big = [max(shape[a], 1) * steps[a] + rng.randint(0, 1) for a in order]
    base = [math.prod(big[k + 1 :]) for k in range(len(big))]
    strides, offset = [0] * len(shape), 0
    for k, a in enumerate(order):
        strides[a] = base[k] * steps[a]
        offset += rng.randint(0, big[k] - (max(shape[a], 1) - 1) * steps[a] - 1) * base[k]
    return offset, strides, math.prod(big)


def any_layout(rng, shape):
    """Any strides (0 included) and offset. Returns `(offset, strides, cells)`."""
    strides = [rng.randint(0, 5) for _ in shape]
    offset = rng.randint(0, 5)
    reach = offset + sum((max(n, 1) - 1) * s for n, s in zip(shape, strides, strict=True))
    return offset, strides, reach + rng.randint(1, 3)


def nearly_contiguous(rng, shape):
    """Contiguous strides with random changes: often only on axes of size 1."""
    strides, expected = [0] * len(shape), 1
    for k in range(len(shape) - 1, -1, -1):
        strides[k] = expected
        expected *= shape[k]
    for k, n in enumerate(shape):
        if (n == 1 and rng.random() < 0.6) or rng.random() < 0.1:
            strides[k] = rng.randint(0, 4)
    return strides


def index_text(index):
    def one(item):
        if item is None:
            return "None"
        if not isinstance(item, slice):
            return str(item)
        start, stop = ("" if v is None else str(v) for v in (item.start, item.stop))
        return f"{start}:{stop}" + ("" if item.step is None else f":{item.step}")

    return ", ".join(one(item) for item in index)


def random_view(rng, d, t, name="x"):
    """A view of `d` made with the operations of lessons 2 and 3, and the same view of `t`."""
    for _ in range(rng.randint(0, 3)):
        kind = rng.choice(["permute", "index", "index", "unsqueeze", "squeeze"])
        if kind == "permute" and d.dim() > 0:
            dims = list(range(d.dim()))
            rng.shuffle(dims)
            d, t, name = d.permute(dims), t.permute(dims), f"{name}.permute({dims})"
        elif kind == "index" and d.dim() > 0:
            index = tuple(
                rng.choice(
                    [slice(None), slice(None, None, 2), slice(1, None), slice(None, 1)]
                    + [rng.randrange(n) if n else slice(None), None]
                )
                for n in d.shape[: rng.randint(1, d.dim())]
            )
            d, t, name = d[index], t[index], f"{name}[{index_text(index)}]"
        elif kind == "unsqueeze":
            dim = rng.randint(0, d.dim())
            d, t, name = d.unsqueeze(dim), t.unsqueeze(dim), f"{name}.unsqueeze({dim})"
        elif kind == "squeeze":
            d, t, name = d.squeeze(), t.squeeze(), f"{name}.squeeze()"
    return d, t, name


@case(
    "the statement's example: the positions of v, v.clone(), and contiguous()", public=True
)
def worked_example(ctx):
    dd = ctx.solution
    d, t = counting(dd)
    v_d, v_t = d[:, 1::2].permute(1, 0), t[:, 1::2].permute(1, 0)
    name = "v = x[:, 1::2].permute(1, 0)"
    check_positions(dd, 1, (2, 3), (2, 4), CARRY)
    operand = v_d._operand()
    got = (operand.offset, tuple(operand.shape), tuple(operand.strides))
    check.that(
        got == (1, (2, 3), (2, 4)) and operand.buffer is d._storage.buffer,
        f"{name}: v._operand() must be the View of v over the buffer of x, got {got}",
    )
    check_contiguity(v_d, v_t, name)
    copy = v_d.clone()
    dc.check(copy, v_t, "v.clone()", dd=dd, exact=True, rule=CLONE)
    dc.check_fresh(copy, "v.clone()", CLONE)
    got = copy._storage.tolist()
    check.that(
        got == [1, 5, 9, 3, 7, 11],
        f"storage of v.clone(): expected [1, 5, 9, 3, 7, 11], got {got}; {CLONE}",
    )
    check.that(
        d._storage.tolist() == list(range(12)),
        "storage of x after v.clone(): a clone reads the storage of x and never writes it",
    )
    packed = v_d.contiguous()
    dc.check(packed, v_t.contiguous(), "v.contiguous()", dd=dd, exact=True, rule=CLONE)
    dc.check_fresh(packed, "v.contiguous()", CLONE)
    check_contiguity(d, t, "x")
    check.that(
        d.contiguous() is d,
        f"x.contiguous(): expected x itself, got another tensor; {SELF}",
    )


@case(
    "is_contiguous: slices, permutations, axes of size 1, tensors with no elements", public=True
)
def contiguity(ctx):
    dd = ctx.solution
    d, t = counting(dd)
    s = slice
    table = [
        ("x[1:]", lambda x: x[1:]),
        ("x[:, 1:]", lambda x: x[:, 1:]),
        ("x[::2]", lambda x: x[::2]),
        ("x[:, ::2]", lambda x: x[:, ::2]),
        ("x.permute(1, 0)", lambda x: x.permute(1, 0)),
        ("x[:1].permute(1, 0)", lambda x: x[:1].permute(1, 0)),
        ("x[2:, 1:]", lambda x: x[s(2, None), s(1, None)]),
        ("x[:, :1]", lambda x: x[:, :1]),
        ("x[:, 3:]", lambda x: x[:, 3:]),
        ("x[1, 2]", lambda x: x[1, 2]),
        ("x[1, ::3]", lambda x: x[1, ::3]),
        ("x[1:2, ::2]", lambda x: x[1:2, ::2]),
        ("x[:, None]", lambda x: x[:, None]),
        ("x[:, 1:2].permute(1, 0)", lambda x: x[:, 1:2].permute(1, 0)),
        ("x[:0].permute(1, 0)", lambda x: x[:0].permute(1, 0)),
        ("x[:, 4:]", lambda x: x[:, 4:]),
        ("x[::2, :0]", lambda x: x[::2, :0]),
    ]
    for name, view in table:
        check_contiguity(view(d), view(t), name)
    flat = [float(p) for p in range(40)]
    for shape, strides, offset in [
        ((2, 1, 3), (3, 7, 1), 0),  # the axis of size 1 has a stride no contiguous layout has
        ((1, 4), (9, 1), 5),
        ((4, 1), (1, 0), 2),
        ((1, 1, 1), (5, 3, 2), 6),
        ((2, 3), (3, 1), 7),  # contiguous at a nonzero offset
        ((2, 3), (4, 1), 0),
        ((2, 3), (3, 2), 0),
        ((2, 3), (1, 2), 0),
        ((2, 1, 3), (4, 3, 1), 0),
        ((3,), (2,), 0),
        ((3,), (0,), 1),
        ((1,), (0,), 1),
        ((), (), 9),
        ((0, 3), (7, 5), 2),  # no elements: contiguous whatever the strides
        ((3, 0, 2), (1, 1, 9), 0),
    ]:
        raw_d, raw_t = dc.raw_pair(dd, flat, shape, strides, offset)
        check_contiguity(raw_d, raw_t, f"a tensor with {record(offset, shape, strides)}")


@case(
    "strided_positions: the address formula in row-major order; stride 0, sizes 1 and 0, no axes",
    public=True,
)
def positions(ctx):
    dd = ctx.solution
    for offset, shape, strides in [
        (0, (2, 3), (3, 1)),
        (0, (3, 2), (1, 3)),
        (2, (2, 2, 3), (1, 6, 2)),  # the statement's [!CHECK]: two carries in one move
        (5, (4,), (3,)),
        (0, (2, 3, 4), (12, 4, 1)),
        (3, (4, 2, 3), (2, 20, 7)),
        (1, (2, 3, 4, 5), (60, 1, 5, 20)),
        (0, (3, 3), (1, 5)),
    ]:
        check_positions(dd, offset, shape, strides, CARRY)
    for offset, shape, strides in [(4, (2, 3), (0, 1)), (1, (2, 3), (4, 0)), (6, (3, 2), (0, 0))]:
        check_positions(dd, offset, shape, strides, ZERO_STRIDE)
    for offset, shape, strides in [(7, (3,), (0,)), (2, (2, 1, 3), (5, 0, 1))]:
        check_positions(dd, offset, shape, strides, ZERO_STRIDE)
    one = "an axis of size 1 resets every time it is advanced; " + ORDER
    for offset, shape, strides in [
        (2, (1, 3), (9, 2)),
        (2, (3, 1), (2, 9)),
        (0, (2, 1, 3), (3, 7, 1)),
        (4, (1,), (6,)),
        (1, (1, 1), (3, 5)),
    ]:
        check_positions(dd, offset, shape, strides, one)
    for offset, shape, strides in [(3, (0,), (1,)), (3, (0, 3), (3, 1)), (5, (2, 0), (4, 2))]:
        check_positions(dd, offset, shape, strides, NO_ELEMENTS)
    check_positions(dd, 2, (2, 0, 3), (1, 6, 2), NO_ELEMENTS)
    check_positions(dd, 7, (), (), ZERO_D)
    check_positions(dd, 0, (), (), ZERO_D)


@case(
    "the kernels copy and fill: views with strides and offsets, casts, cells outside dst", public=True
)
def kernels(ctx):
    dd = ctx.solution
    cells = list(range(12))
    blank = [-1.0] * 12
    # The statement's copy: v into six new cells.
    check_copy(dd, ([0] * 6, "int64", 0, (3, 1)), (cells, "int64", 1, (2, 4)), (2, 3))
    # A destination that is itself a strided view: six of twelve cells change.
    check_copy(dd, (blank, "float32", 1, (2, 4)), ([10, 11, 12, 13, 14, 15], "int64", 0, (3, 1)), (2, 3))
    check_copy(dd, (blank, "float32", 2, (1, 4)), (cells, "float32", 0, (4, 1)), (3, 2))
    check_copy(dd, (blank, "float64", 3, (4,)), (cells, "float64", 11, (0,)), (3,))
    # A source with stride 0 reads one cell for a whole axis.
    check_copy(dd, ([0] * 8, "int64", 1, (3, 1)), ([7, 8, 9], "int64", 1, (0, 1)), (2, 2))
    check_copy(dd, ([0] * 6, "int64", 0, (2, 1)), ([7, 8, 9], "int64", 2, (0, 0)), (3, 2))
    # The cast to the dtype of dst.
    floats = [2.7, -2.7, 0.0, 0.5, -0.5, 1e3]
    check_copy(dd, ([9] * 6, "int64", 0, (1,)), (floats, "float64", 0, (1,)), (6,))
    check_copy(dd, ([False] * 6, "bool", 0, (1,)), (floats, "float32", 0, (1,)), (6,))
    check_copy(dd, ([0.0] * 6, "float32", 0, (1,)), ([0.1, 1 / 3, 2.5, 0, -1, 7], "float64", 0, (1,)), (6,))
    check_copy(dd, ([0.5] * 4, "float64", 0, (2,)), ([True, False, True], "bool", 1, (1,)), (2,))
    check_copy(dd, ([5] * 4, "int64", 1, (2,)), ([True, False, True], "bool", 0, (2,)), (2,))
    # One element, and none.
    check_copy(dd, (blank, "float32", 3, ()), (cells, "int64", 7, ()), ())
    check_copy(dd, (blank, "float32", 3, (4, 1)), (cells, "int64", 7, (1, 4)), (0, 3))
    check_copy(dd, (blank, "float32", 3, (4, 1)), (cells, "int64", 7, (1, 4)), (2, 0))

    check_fill(dd, blank, "float32", 1, (2, 3), (2, 4), 2.5)
    check_fill(dd, cells, "int64", 2, (3, 2), (1, 4), 2.7)
    check_fill(dd, cells, "int64", 0, (2, 2), (6, 5), -2.7)
    check_fill(dd, [False] * 5, "bool", 1, (2,), (2,), 0.1)
    check_fill(dd, [True] * 5, "bool", 0, (2,), (3,), 0)
    check_fill(dd, blank, "float64", 4, (), (), True)
    check_fill(dd, blank, "float32", 4, (0, 2), (3, 1), 9.0)
    check_fill(dd, [0.0] * 3, "float32", 0, (3,), (1,), 0.1)


@case(
    "clone owns its storage; contiguous() returns the tensor itself when it can", public=True
)
def copies(ctx):
    dd = ctx.solution
    d, t = counting(dd, "float32")
    for name, view in [
        ("x", lambda x: x),
        ("x[1:]", lambda x: x[1:]),
        ("x[2:, 1:]", lambda x: x[2:, 1:]),
        ("x[:1].permute(1, 0)", lambda x: x[:1].permute(1, 0)),
        ("x[1, 2]", lambda x: x[1, 2]),
        ("x[:0].permute(1, 0)", lambda x: x[:0].permute(1, 0)),
        ("x.permute(1, 0)", lambda x: x.permute(1, 0)),
        ("x[:, 1:]", lambda x: x[:, 1:]),
        ("x[::2, ::3]", lambda x: x[::2, ::3]),
        ("x[:, 1::2].permute(1, 0)", lambda x: x[:, 1::2].permute(1, 0)),
        ("x[:, None, 2]", lambda x: x[:, None, 2]),
    ]:
        check_copies(dd, view(d), view(t), name)
    view = d[1:]
    check.that(
        view.contiguous()._base is d and view.contiguous()._storage is d._storage,
        f"x[1:].contiguous(): expected the view itself, still over the storage of x; {SELF}",
    )
    # A write to a clone stays in the clone.
    for name, make in [("x", lambda x: x), ("x.permute(1, 0)", lambda x: x.permute(1, 0))]:
        source_d, source_t = make(d), make(t)
        copy_d, copy_t = source_d.clone(), source_t.clone()
        copy_d[0, 1] = 99.0
        copy_t[0, 1] = 99.0
        what = f"c = {name}.clone(); c[0, 1] = 99.0"
        dc.check(copy_d, copy_t, f"{what}, read through c", exact=True, rule=OWN)
        dc.check(d, t, f"{what}, read through x", exact=True, rule=OWN)
        check.that(
            d._version == 0 and copy_d._version == 1,
            f"`_version` of x and c after {what}: expected 0 and 1, got {d._version} and "
            f"{copy_d._version}; {OWN}",
        )
    # A clone of a clone, a clone of each dtype, and a source that repeats cells.
    for dtype in DTYPES:
        typed_d, typed_t = dc.random_pair(dd, random.Random(ctx.seed), (2, 3, 4), dtype)
        check_copies(dd, typed_d.permute(2, 0, 1), typed_t.permute(2, 0, 1), f"x.permute(2, 0, 1) ({dtype})")
        dc.check(typed_d.clone().clone(), typed_t, f"x.clone().clone() ({dtype})", dd=dd, exact=True)
    flat = [0.5 * p for p in range(12)]
    for shape, strides, offset in [((2, 3), (0, 1), 4), ((3, 2), (0, 0), 5), ((2, 2, 3), (1, 6, 2), 0)]:
        raw_d, raw_t = dc.raw_pair(dd, flat, shape, strides, offset)
        check_copies(dd, raw_d, raw_t, f"a tensor with {record(offset, shape, strides)}")


FACTORIES = [
    ("zeros(2, 3)", lambda m: m.zeros(2, 3)),
    ("zeros((3, 1))", lambda m: m.zeros((3, 1))),
    ("zeros([1, 4])", lambda m: m.zeros([1, 4])),
    ("zeros(())", lambda m: m.zeros(())),
    ("zeros(5)", lambda m: m.zeros(5)),
    ("zeros(0, 3)", lambda m: m.zeros(0, 3)),
    ("zeros(2, 3, 4, 1)", lambda m: m.zeros(2, 3, 4, 1)),
    ("ones(4)", lambda m: m.ones(4)),
    ("ones((2, 1, 3))", lambda m: m.ones((2, 1, 3))),
    ("ones(())", lambda m: m.ones(())),
    ("ones(3, 0)", lambda m: m.ones(3, 0)),
    ("full((2, 3), 3)", lambda m: m.full((2, 3), 3)),
    ("full((2,), 3.5)", lambda m: m.full((2,), 3.5)),
    ("full((2,), True)", lambda m: m.full((2,), True)),
    ("full((3, 1), False)", lambda m: m.full((3, 1), False)),
    ("full((), 7)", lambda m: m.full((), 7)),
    ("full([2, 1], -1)", lambda m: m.full([2, 1], -1)),
    ("full((0, 2), 1.5)", lambda m: m.full((0, 2), 1.5)),
    ("full((2,), 0.1)", lambda m: m.full((2,), 0.1)),
    ("arange(5)", lambda m: m.arange(5)),
    ("arange(1, 4)", lambda m: m.arange(1, 4)),
    ("arange(0, 5, 2)", lambda m: m.arange(0, 5, 2)),
    ("arange(1, 8, 3)", lambda m: m.arange(1, 8, 3)),
    ("arange(1, 7, 3)", lambda m: m.arange(1, 7, 3)),
    ("arange(5, 0, -2)", lambda m: m.arange(5, 0, -2)),
    ("arange(4, -1, -1)", lambda m: m.arange(4, -1, -1)),
    ("arange(-3, 3)", lambda m: m.arange(-3, 3)),
    ("arange(2, 2)", lambda m: m.arange(2, 2)),
    ("arange(0)", lambda m: m.arange(0)),
    ("arange(1, 2.5, 0.5)", lambda m: m.arange(1, 2.5, 0.5)),
    ("arange(0, 5, 2.0)", lambda m: m.arange(0, 5, 2.0)),
    ("arange(5.0)", lambda m: m.arange(5.0)),
    ("arange(0, 2.5)", lambda m: m.arange(0, 2.5)),
    ("arange(0.5, 3)", lambda m: m.arange(0.5, 3)),
    ("arange(0, 1, 0.25)", lambda m: m.arange(0, 1, 0.25)),
    ("arange(1, 0, -0.25)", lambda m: m.arange(1, 0, -0.25)),
    ("arange(0, 1, 0.3)", lambda m: m.arange(0, 1, 0.3)),
    ("arange(0, 6, step=2)", lambda m: m.arange(0, 6, step=2)),
]
# Ranges whose count shows how it was computed: (end - start) / step is a whole number,
# or just beside one, and a sum of steps lands on the other side of `end`.
COUNTED = [
    ((0, 1, 0.1), 10),
    ((1, 1.3, 0.1), 4),
    ((0, 0.3, 0.1), 3),
    ((0, 2, 0.1), 20),
    ((1, 0, -0.1), 10),
    ((0, 0.7, 0.1), 7),
    ((0, 1.1, 0.1), 11),
]
REFUSED = [
    ("zeros(-1)", lambda m: m.zeros(-1), "a negative size raises RuntimeError"),
    ("zeros(2, -3)", lambda m: m.zeros(2, -3), "a negative size raises RuntimeError"),
    ("ones((2, -1))", lambda m: m.ones((2, -1)), "a negative size raises RuntimeError"),
    ("full((-1,), 2)", lambda m: m.full((-1,), 2), "a negative size raises RuntimeError"),
    ("zeros(-2, -3)", lambda m: m.zeros(-2, -3), NEGATIVE),
    ("zeros(-1, 0)", lambda m: m.zeros(-1, 0), NEGATIVE),
    ("ones(0, -1)", lambda m: m.ones(0, -1), NEGATIVE),
    ("full((-2, -3), 1)", lambda m: m.full((-2, -3), 1), NEGATIVE),
    ("zeros()", lambda m: m.zeros(), "zeros and ones need a size and raise TypeError without one"),
    ("ones()", lambda m: m.ones(), "zeros and ones need a size and raise TypeError without one"),
    ("full(2, 3)", lambda m: m.full(2, 3), "the size of full is a tuple or a list, and anything else raises TypeError"),
    ("arange(0, 5, 0)", lambda m: m.arange(0, 5, 0), "a step of 0 raises RuntimeError"),
    ("arange(5, 0)", lambda m: m.arange(5, 0), "an end on the wrong side of start for the sign of step raises RuntimeError"),
    ("arange(0, 5, -1)", lambda m: m.arange(0, 5, -1), "an end on the wrong side of start for the sign of step raises RuntimeError"),
    ("arange(-3)", lambda m: m.arange(-3), "an end on the wrong side of start for the sign of step raises RuntimeError"),
]  # fmt: skip


def check_count(dd, args, count, dtype=None):
    """The number of elements of an `arange`, with the quotient the count comes from."""
    start, end, step = args
    what = f"arange({start}, {end}, {step}" + (f", dtype=dd.{dtype})" if dtype else ")")
    d = dd.arange(*args, dtype=dc.dyad_dtype(dd, dtype)) if dtype else dd.arange(*args)
    got = tuple(d.shape) if isinstance(d, dd.Tensor) else type(d).__name__
    check.that(
        got == (count,),
        f"shape after {what}: expected ({count},), got {got}; {COUNT}",
        f"{what}\n  (end - start) / step in Python floats: {(end - start) / step!r}\n",
    )


def check_factory(dd, d, t, what):
    dc.check(d, t, what, dd=dd, rule=DTYPE)
    dc.check_fresh(d, what, FACTORY)
    check.that(
        d._storage.device is dd._find_device(None),
        f"{what}: without device=, the tensor is on the default device",
    )


@case("zeros, ones, full, arange: elements, shapes, dtypes, and refusals", public=True)
def factories(ctx):
    dd = ctx.solution
    for what, make in FACTORIES:
        check_factory(dd, make(dd), make(torch), what)
    for args, count in COUNTED:
        check_count(dd, args, count)
        what = f"arange({', '.join(map(str, args))})"
        check_factory(dd, dd.arange(*args), torch.arange(*args), what)
    for what, make, rule in REFUSED:
        dc.check_raises(lambda: make(dd), lambda: make(torch), what, rule)
    named = "device= takes None, a registered name, or a Device (`_find_device`)"
    for what, made in [
        ('zeros(2, device="python")', dd.zeros(2, device="python")),
        ('ones(2, device="python")', dd.ones(2, device="python")),
        ('full((2,), 1, device="python")', dd.full((2,), 1, device="python")),
        ('arange(2, device="python")', dd.arange(2, device="python")),
    ]:
        check.that(made._storage.device is dd._find_device("python"), f"{what}: wrong device; {named}")


@case("the factories with dtype=: every dtype, and the cast of the fill value")
def factory_dtypes(ctx):
    dd = ctx.solution
    cast = "with dtype=, the elements are cast to it: full((2,), 2.7, dtype=dd.int64) holds 2"
    for name in DTYPES:
        mine, theirs = dc.dyad_dtype(dd, name), dc.torch_dtype(name)
        for what, make in [
            ("zeros(2, 3, dtype=dd.{})", lambda m, dt: m.zeros(2, 3, dtype=dt)),
            ("zeros((), dtype=dd.{})", lambda m, dt: m.zeros((), dtype=dt)),
            ("ones((3, 1), dtype=dd.{})", lambda m, dt: m.ones((3, 1), dtype=dt)),
            ("full((2,), 2.7, dtype=dd.{})", lambda m, dt: m.full((2,), 2.7, dtype=dt)),
            ("full((2, 2), -2.7, dtype=dd.{})", lambda m, dt: m.full((2, 2), -2.7, dtype=dt)),
            ("full((3,), 0, dtype=dd.{})", lambda m, dt: m.full((3,), 0, dtype=dt)),
            ("full((1,), True, dtype=dd.{})", lambda m, dt: m.full((1,), True, dtype=dt)),
        ]:
            what = what.format(name)
            d, t = make(dd, mine), make(torch, theirs)
            dc.check(d, t, what, dd=dd, rule=cast)
            dc.check_fresh(d, what, FACTORY)
    for name in ("float32", "float64", "int64"):
        mine, theirs = dc.dyad_dtype(dd, name), dc.torch_dtype(name)
        for what, make in [
            ("arange(4, dtype=dd.{})", lambda m, dt: m.arange(4, dtype=dt)),
            ("arange(6, 1, -2, dtype=dd.{})", lambda m, dt: m.arange(6, 1, -2, dtype=dt)),
            ("arange(3, 3, dtype=dd.{})", lambda m, dt: m.arange(3, 3, dtype=dt)),
        ]:
            what = what.format(name)
            dc.check(make(dd, mine), make(torch, theirs), what, dd=dd, rule=cast)
    d = dd.arange(0, 1, 0.125, dtype=dd.float64)
    dc.check(d, torch.arange(0, 1, 0.125, dtype=torch.float64), "arange(0, 1, 0.125, dtype=dd.float64)", dd=dd)
    for args, count in COUNTED:
        check_count(dd, args, count, "float64")
        what = f"arange({', '.join(map(str, args))}, dtype=dd.float64)"
        dc.check(dd.arange(*args, dtype=dd.float64), torch.arange(*args, dtype=torch.float64), what, dd=dd)


@case("arange: dtype=dd.int64 with float arguments, dtype=dd.bool, and a step without an end")
def arange_arguments(ctx):
    dd = ctx.solution
    for args in [(0.5, 3, 0.7), (1.5, 6.2, 1.7), (-1.5, 6.2, 2.7), (6.9, -1.5, -2.7), (2.5,), (0, 2.5)]:
        what = f"arange({', '.join(map(str, args))}, dtype=dd.int64)"
        d, t = dd.arange(*args, dtype=dd.int64), torch.arange(*args, dtype=torch.int64)
        dc.check(d, t, what, dd=dd, exact=True, rule=INT64)
        dc.check_fresh(d, what, FACTORY)
    no_bool = "arange has no bool version: dtype=dd.bool raises RuntimeError"
    for args in [(4,), (0,), (1, 3)]:
        what = f"arange({', '.join(map(str, args))}, dtype=dd.bool)"
        dc.check_raises(
            lambda: dd.arange(*args, dtype=dd.bool), lambda: torch.arange(*args, dtype=torch.bool), what, no_bool
        )
    lone = "a step without an end raises TypeError: arange(6, step=2) is not arange(0, 6, 2)"
    for what, make in [
        ("arange(6, step=2)", lambda m: m.arange(6, step=2)),
        ("arange(6, step=1)", lambda m: m.arange(6, step=1)),
        ("arange(2.5, step=0.5)", lambda m: m.arange(2.5, step=0.5)),
    ]:
        dc.check_raises(lambda: make(dd), lambda: make(torch), what, lone)


@case("the given rand and randn: shape, dtype, and elements drawn in row-major order")
def given_random(ctx):
    dd = ctx.solution
    given = "rand and randn are given complete: they draw their elements in row-major order from the generator"
    for what, make, draw in [
        ("rand(2, 3, generator=random.Random(5))", lambda g, **k: dd.rand(2, 3, generator=g, **k), lambda g: g.random()),
        ("rand((2, 3), generator=random.Random(5))", lambda g, **k: dd.rand((2, 3), generator=g, **k), lambda g: g.random()),
        ("randn(3, 2, generator=random.Random(5))", lambda g, **k: dd.randn(3, 2, generator=g, **k), lambda g: g.gauss(0.0, 1.0)),
    ]:  # fmt: skip
        generator = random.Random(5)
        drawn = [draw(generator) for _ in range(6)]
        shape = (3, 2) if "randn" in what else (2, 3)
        for name in ("float32", "float64"):
            typed = what if name == "float32" else what[:-1] + ", dtype=dd.float64)"
            kwargs = {} if name == "float32" else {"dtype": dd.float64}
            d = make(random.Random(5), **kwargs)
            want = torch.tensor(drawn, dtype=dc.torch_dtype(name)).reshape(shape)
            dc.check(d, want, typed, dd=dd, exact=True, rule=given)
            dc.check_fresh(d, typed, FACTORY)


@case("strided_positions on seeded random records, strides of 0 and sizes of 0 and 1 included")
def random_positions(ctx):
    dd = ctx.solution
    rng = random.Random(ctx.seed)
    for _ in range(200):
        shape = [rng.choice([0, 1, 2, 3, 4, 5]) for _ in range(rng.randint(0, 4))]
        if rng.random() < 0.7:
            shape = rng.sample([1, 2, 3, 4, 5], len(shape))
        strides = [rng.randint(0, 6) for _ in shape]
        check_positions(dd, rng.randint(0, 9), shape, strides, CARRY)


@case("arange on seeded random ranges: the number of elements, and the elements")
def random_ranges(ctx):
    dd = ctx.solution
    rng = random.Random(ctx.seed)
    steps = [0.1, 0.2, 0.3, 0.7, 0.25, 0.01, 0.05, 1.5, 1, 2, 3]
    for _ in range(200):
        step = rng.choice(steps)
        start = rng.choice([0, 1, -3, round(rng.uniform(-5, 5), 1)])
        end = round(start + rng.randint(0, 40) * step, 2)
        if rng.random() < 0.3:
            start, end, step = end, start, -step
        t = torch.arange(start, end, step)
        check_count(dd, (start, end, step), t.numel())
        dc.check(dd.arange(start, end, step), t, f"arange({start}, {end}, {step})", dd=dd, rule=DTYPE)


@case("copy and fill on seeded random pairs of views and every pair of dtypes")
def random_kernels(ctx):
    dd = ctx.solution
    rng = random.Random(ctx.seed)
    for _ in range(120):
        shape = rng.sample([1, 2, 3, 4], rng.randint(0, 3))
        if rng.random() < 0.1 and shape:
            shape[rng.randrange(len(shape))] = 0
        dst_offset, dst_strides, dst_cells = distinct_layout(rng, shape)
        layout = any_layout if rng.random() < 0.5 else distinct_layout
        src_offset, src_strides, src_cells = layout(rng, shape)
        dst_dtype, src_dtype = rng.choice(DTYPES), rng.choice(DTYPES)
        dst = (dc.values(rng, dst_cells, dst_dtype), dst_dtype, dst_offset, dst_strides)
        src = (dc.values(rng, src_cells, src_dtype), src_dtype, src_offset, src_strides)
        check_copy(dd, dst, src, shape)
        value = rng.choice([0, 1, -3, 2.7, -0.5, True, False])
        check_fill(dd, dst[0], dst_dtype, dst_offset, shape, dst_strides, value)


@case("is_contiguous, contiguous, and clone on seeded random views of every shape")
def random_views(ctx):
    dd = ctx.solution
    rng = random.Random(ctx.seed)
    for _ in range(150):
        shape = rng.choice(SHAPES)
        pair = dc.strided_pair if rng.random() < 0.3 else dc.random_pair
        d, t = pair(dd, rng, shape, rng.choice(DTYPES))
        d, t, name = random_view(rng, d, t, f"x (shape {shape})")
        check_copies(dd, d, t, name)
    flat = dc.values(rng, 40, "float32")
    for _ in range(150):
        shape = [rng.choice([1, 1, 2, 3, 4]) for _ in range(rng.randint(0, 4))]
        strides = nearly_contiguous(rng, shape)
        offset = rng.randint(0, 3)
        reach = offset + sum((n - 1) * s for n, s in zip(shape, strides, strict=True))
        if reach >= len(flat):
            continue
        raw_d, raw_t = dc.raw_pair(dd, flat, shape, strides, offset)
        check_copies(dd, raw_d, raw_t, f"a tensor with {record(offset, shape, strides)}")


@case("on a device that counts calls: one kernel call per copy or fill, no single-element reads")
def kernel_calls(ctx):
    dd = ctx.solution
    device = dc.counting_device(dd)
    d, t = dc.pair(dd, dc.nest([float(p) for p in range(24)], (2, 3, 4)), "float32", device)
    view = d.permute(2, 0, 1)
    for what, call, expected in [
        ("x.permute(2, 0, 1).clone()", lambda: view.clone(), {"copy": 1}),
        ("x.clone()", lambda: d.clone(), {"copy": 1}),
        ("x.permute(2, 0, 1).contiguous()", lambda: view.contiguous(), {"copy": 1}),
        ("x.contiguous()", lambda: d.contiguous(), {}),
        ("x[1:].contiguous()", lambda: d[1:].contiguous(), {}),
        ("x.permute(2, 0, 1).is_contiguous()", lambda: view.is_contiguous(), {}),
        ("zeros(2, 3, device=device)", lambda: dd.zeros(2, 3, device=device), {}),
        ("full((2, 3), 1.5, device=device)", lambda: dd.full((2, 3), 1.5, device=device), {"fill": 1}),
        ("ones(4, device=device)", lambda: dd.ones(4, device=device), {"fill": 1}),
    ]:
        device.reset()
        result = call()
        dc.check_calls(device, expected, what, KERNEL)
        if isinstance(result, dd.Tensor):
            check.that(
                result._storage.device is device,
                f"{what}: the result must be on the device of the tensor or of device=",
            )
    dc.check(view.clone(), t.permute(2, 0, 1), "x.permute(2, 0, 1).clone() on the counting device", exact=True, rule=CLONE)
    made = dd.arange(1, 7, 2, device=device)
    check.that(made._storage.device is device, "arange(1, 7, 2, device=device): wrong device")
    dc.check(made, torch.arange(1, 7, 2), "arange(1, 7, 2, device=device)", dd=dd)


@case("on a device with opaque buffers: only the kernels look inside a buffer")
def opaque_buffers(ctx):
    dd = ctx.solution
    device = dc.opaque_device(dd)
    rng = random.Random(ctx.seed)
    for _ in range(40):
        shape = rng.choice(SHAPES)
        d, t = dc.random_pair(dd, rng, shape, rng.choice(DTYPES), device)
        d, t, name = random_view(rng, d, t, f"x (shape {shape})")
        check_copies(dd, d, t, name)
    for what, make in [
        ("zeros(2, 3, device=device)", lambda m, **k: m.zeros(2, 3, **k)),
        ("ones((3, 1), device=device)", lambda m, **k: m.ones((3, 1), **k)),
        ("full((2, 2), 7, device=device)", lambda m, **k: m.full((2, 2), 7, **k)),
        ("full((), 0.5, device=device)", lambda m, **k: m.full((), 0.5, **k)),
        ("arange(1, 2.5, 0.5, device=device)", lambda m, **k: m.arange(1, 2.5, 0.5, **k)),
        ("arange(6, device=device)", lambda m, **k: m.arange(6, **k)),
    ]:
        made = make(dd, device=device)
        dc.check(made, make(torch), what, dd=dd, rule=DTYPE)
        dc.check_fresh(made, what, FACTORY)
        check.that(made._storage.device is device, f"{what}: the tensor must be on that device")

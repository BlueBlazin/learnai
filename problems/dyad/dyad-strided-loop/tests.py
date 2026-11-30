"""Tests for dyad-strided-loop, a lesson of the chain `dyad`.

`strided_positions` is compared with the address formula, position by position. The
kernel `fill` is called directly with a `View` over a buffer of the python device and
compared with PyTorch's `fill_` on the same layout: the whole storage is compared, so a
write outside the view shows.

The factories and `Tensor._operand` come with the next lesson, so every input here is a
`View` built by hand, over `None` (positions) or over an uploaded buffer (`fill`).

Which case is written for which mutant:
    carry_resets_wrong_axis, reset_one_step_short               worked_example, positions
    stride_zero_breaks_range, zero_size_axis_yields_offset      positions
    zero_d_yields_nothing                                       positions
    fill_ignores_strides                                        worked_example, fill_kernel
    fill_skips_cast                                             fill_kernel
"""

import itertools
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
FILL = (
    "fill(dst, value) writes the value, cast to the dtype of dst the way write casts, to "
    "the cells that dst covers and to no other cell; dst is walked by its offset and strides"
)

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


def check_fill(dd, flat, dtype, offset, shape, strides, value, rule=FILL):
    device = dd.PythonDevice()
    out = device.upload(list(flat), dc.dyad_dtype(dd, dtype))
    what = f"fill(dst, {value!r}) with dst ({dtype}, {record(offset, shape, strides)})"
    try:
        result = device.fill(dd.View(out, offset, tuple(shape), tuple(strides)), value)
    except NotImplementedError:
        raise
    except Exception as error:  # noqa: BLE001
        check.that(False, f"{what}: raised {type(error).__name__}: {error}; {rule}")
    check.that(result is None, f"{what}: a kernel returns None, got {result!r}; {rule}")
    t_out = torch.tensor(list(flat), dtype=dc.torch_dtype(dtype))
    t_out.as_strided(tuple(shape), tuple(strides), offset).fill_(value)
    got, want = device.download(out), t_out.tolist()
    check.that(
        got == want and repr(got) == repr(want),
        f"buffer of dst after {what}: expected {want}, got {got}; {rule}",
        f"buffer of dst before  {list(flat)}\n",
    )


def any_layout(rng, shape):
    """Any strides (0 included) and offset. Returns `(offset, strides, cells)`."""
    strides = [rng.randint(0, 5) for _ in shape]
    offset = rng.randint(0, 5)
    reach = offset + sum((max(n, 1) - 1) * s for n, s in zip(shape, strides, strict=True))
    return offset, strides, reach + rng.randint(1, 3)


@case("the statement's example: the positions of v, and fill through the View of v", public=True)
def worked_example(ctx):
    dd = ctx.solution
    check_positions(dd, 1, (2, 3), (2, 4), CARRY)
    d, t = dc.pair(dd, dc.nest(list(range(12)), (3, 4)), "int64")
    v_d, v_t = d[:, 1::2].permute(1, 0), t[:, 1::2].permute(1, 0)
    view = dd.View(d._storage.buffer, v_d.storage_offset(), tuple(v_d.shape), tuple(v_d.stride()))
    what = "fill(View of v, -1) with v = x[:, 1::2].permute(1, 0)"
    result = d._storage.device.fill(view, -1)
    check.that(result is None, f"{what}: a kernel returns None, got {result!r}; {FILL}")
    v_t.fill_(-1)
    got, want = d._storage.tolist(), t.flatten().tolist()
    check.that(
        got == want,
        f"storage of x after {what}: expected {want}, got {got}; {FILL}",
        f"v: {record(1, (2, 3), (2, 4))}\n",
    )
    dc.check(d, t, f"x after {what}", exact=True, rule=FILL)
    for offset, shape, strides in [(4, (2, 3), (0, 1)), (2, (3, 1, 2), (4, 9, 1))]:
        check_positions(dd, offset, shape, strides, ORDER)
    check_positions(dd, 7, (), (), ZERO_D)
    check_positions(dd, 3, (2, 0), (4, 1), NO_ELEMENTS)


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


@case("the kernel fill: views with strides and offsets, the cast, cells outside dst", public=True)
def fill_kernel(ctx):
    dd = ctx.solution
    cells = list(range(12))
    blank = [-1.0] * 12
    check_fill(dd, blank, "float32", 1, (2, 3), (2, 4), 2.5)
    check_fill(dd, cells, "int64", 2, (3, 2), (1, 4), 2.7)
    check_fill(dd, cells, "int64", 0, (2, 2), (6, 5), -2.7)
    check_fill(dd, [False] * 5, "bool", 1, (2,), (2,), 0.1)
    check_fill(dd, [True] * 5, "bool", 0, (2,), (3,), 0)
    check_fill(dd, [False] * 5, "bool", 2, (3,), (1,), -1)
    check_fill(dd, blank, "float64", 4, (), (), True)
    check_fill(dd, [0.0] * 3, "float32", 0, (3,), (1,), 0.1)
    check_fill(dd, cells, "int64", 3, (4,), (2,), True)
    # A view whose indices share cells: each cell is written, some more than once.
    check_fill(dd, cells, "int64", 4, (2, 3), (0, 1), 7)
    check_fill(dd, blank, "float32", 9, (3, 2), (0, 0), 0.5)
    # No elements: nothing changes, not even the cell at the offset.
    none = "a view with a size of 0 has no elements, so fill changes no cell; " + FILL
    check_fill(dd, blank, "float32", 4, (0, 2), (3, 1), 9.0, none)
    check_fill(dd, cells, "int64", 5, (2, 0), (1, 4), 9, none)
    check_fill(dd, cells, "int64", 5, (0,), (1,), 9, none)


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


@case("fill on seeded random views of buffers of every dtype")
def random_fill(ctx):
    dd = ctx.solution
    rng = random.Random(ctx.seed)
    for _ in range(150):
        shape = rng.sample([1, 2, 3, 4], rng.randint(0, 3))
        if rng.random() < 0.1 and shape:
            shape[rng.randrange(len(shape))] = 0
        offset, strides, cells = any_layout(rng, shape)
        dtype = rng.choice(DTYPES)
        value = rng.choice([0, 1, -3, 2.7, -0.5, True, False])
        check_fill(dd, dc.values(rng, cells, dtype), dtype, offset, shape, strides, value)

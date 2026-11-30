"""Tests for dyad-masks, a lesson of the chain `dyad` (the computing group).

`dd.where`, `masked_fill`, and `nonzero` are run on the same operands in dyad and in
PyTorch and compared on shape, dtype, and values, exactly: all three select or count
elements and compute nothing. A result must own a contiguous storage of exactly its
elements on the device of its operands. Strides are not compared with PyTorch's: dyad
lays every new tensor out in row-major order, and PyTorch's `nonzero` result has the
strides `(1, count)` (the statement says so).

The kernel `where` is also called directly with `View` records over buffers of the
python device, and the whole destination buffer is compared.

`condition` and `mask` are tensors. `input` and `other` are tensors or Python bools,
ints, and floats, and `None` once, for the `TypeError` the statement defines. A fill
value is a Python number or a 0-d tensor that the dtype of the tensor can hold, and a
value tensor with axes for the `RuntimeError`.

Which case is written for which mutant:
    where_typed_as_input, where_by_arithmetic              worked_example, where_operands
    where_kernel_reads_row_major                           where_kernel, worked_example
    where_casts_condition                                  where_operands
    masked_fill_promotes, masked_fill_inverted             worked_example, masked_fill
    masked_fill_in_place                                   masked_fill
    nonzero_reads_storage_order, nonzero_transposed        worked_example, nonzero
    nonzero_only_positive                                  worked_example, nonzero
    nonzero_reads_elements, nonzero_default_device         kernel_calls
    nonzero_downloads_per_element                          kernel_calls
    masked_fill_broadcasts_value                           masked_fill
    where_device_of_condition                              devices
"""

import itertools
import random

import torch

from learnai.judge import case, check
from learnai.kit import dyadcheck as dc

NAMES = ("float32", "float64", "int64", "bool")

WHERE = (
    "where(condition, input, other) casts input and other to result_type(input, other), "
    "broadcasts all three, and takes each element from input where condition is True and "
    "from other elsewhere"
)
SELECT = "where selects: an element it does not take plays no part in the result, also when it is inf or nan"
CONDITION = "condition (and a mask) must be a bool tensor: any other dtype raises RuntimeError"
KERNEL = (
    "the where kernel walks dst, condition, a, and b each by its own offset and strides, "
    "writes only the cells that dst covers, and returns None"
)
FILL = (
    "masked_fill(mask, value) returns a new tensor with the dtype of the tensor: value, "
    "cast to that dtype, where mask is True, and the tensor's own elements elsewhere"
)
UNCHANGED = "masked_fill returns a new tensor and leaves the tensor it was called on as it was"
NONZERO = (
    "nonzero() returns an int64 tensor of shape (count, ndim): row r is the index of the "
    "r-th nonzero element in the row-major order of the tensor (a view's own indices, not "
    "storage positions); nan is nonzero and -0.0 is zero"
)
FRESH = (
    "the result is a new contiguous tensor that owns a storage of exactly its elements, on "
    "the device of its operands"
)
COST = (
    "where is one where kernel call plus one copy for each of input and other that is "
    "cast; masked_fill is one where call; nonzero reads no single element with `read`"
)
ZERO_D = (
    "the value of masked_fill is a Python number or a 0-d tensor: a tensor with one or "
    "more axes raises RuntimeError, also when it has one element"
)
ONE_DEVICE = (
    "condition, input, and other must be on one device (the given _common_device): "
    "tensors on two devices raise RuntimeError before any kernel runs"
)

# Every axis has its own size, and a size of 1 appears in every position.
SHAPES = [(), (4,), (1,), (3, 5), (1, 5), (3, 1), (2, 3, 4), (1, 3, 4), (2, 1, 4), (2, 3, 1)]


def text(x):
    """An operand as a message names it."""
    if isinstance(x, torch.Tensor):
        name = str(x.dtype).removeprefix("torch.")
        if x.dim() == 0:
            return f"a 0-d {name} tensor"
        return f"({name}, shape {tuple(x.shape)}, strides {tuple(x.stride())}, offset {x.storage_offset()})"
    return f"the Python {type(x).__name__} {x!r}"


def check_result(dd, got, want, what, rule, sources=()):
    """Shape, dtype, and exact values against PyTorch, and a storage of its own."""
    dc.check(got, want, what, dd=dd, exact=True, rule=rule)
    dc.check_fresh(got, what, FRESH)
    for source in sources:
        if isinstance(source, dd.Tensor):
            check.that(
                got is not source and got._storage is not source._storage,
                f"shared storage after {what}: expected a new storage, got the storage of an operand; {FRESH}",
            )
            home = source._storage.device
            check.that(
                got._storage.device is home,
                f"device after {what}: expected the device of the operands ({home.name}), got "
                f"{got._storage.device.name}; {FRESH}",
            )


def where(dd, c, a, b, rule=WHERE, what=None):
    """`dd.where(c, a, b)` against `torch.where`. Each operand is a (dyad, torch) pair."""
    what = what or f"dd.where(c, a, b) with c = {text(c[1])}, a = {text(a[1])}, b = {text(b[1])}"
    result = dc.both(lambda: dd.where(c[0], a[0], b[0]), lambda: torch.where(c[1], a[1], b[1]), what, rule)
    if result is not None:
        check_result(dd, *result, what, rule, sources=(c[0], a[0], b[0]))
    return result


def fill(dd, x, mask, value, rule=FILL, what=None):
    """`x.masked_fill(mask, value)` against PyTorch, and `x` must stay as it was."""
    shown = text(value[1]) if isinstance(value[1], torch.Tensor) else repr(value[1])
    what = what or f"x.masked_fill(mask, {shown}) with x = {text(x[1])} and mask = {text(mask[1])}"
    before = x[0].tolist()
    result = dc.both(lambda: x[0].masked_fill(mask[0], value[0]), lambda: x[1].masked_fill(mask[1], value[1]), what, rule)
    after = x[0].tolist()
    check.that(
        repr(after) == repr(before),
        f"x after {what}: expected x unchanged, got other values; {UNCHANGED}",
        f"x before\n  {before}\nx after\n  {after}\n",
    )
    if result is not None:
        check.that(result[0] is not x[0], f"the result of {what}: expected a new tensor, got x itself; {UNCHANGED}")
        check_result(dd, *result, what, rule, sources=(x[0], mask[0]))
    return result


def nonzero(dd, x, what=None, rule=NONZERO):
    what = what or f"x.nonzero() with x = {text(x[1])}"
    got = x[0].nonzero()
    check_result(dd, got, x[1].nonzero(), what, rule, sources=(x[0],))
    return got


def expect(error, call, what, rule):
    """`call` raises `error` (a class). A stub's NotImplementedError is passed on."""
    try:
        got = call()
    except NotImplementedError:
        raise
    except error:
        return
    except Exception as other:  # noqa: BLE001
        check.that(False, f"{what}: expected {error.__name__}, got {type(other).__name__}: {other}; {rule}")
    shown = got.tolist() if hasattr(got, "tolist") else got
    check.that(False, f"{what}: expected {error.__name__}, got {shown!r}; {rule}")


def operands(dd, rng, device=None):
    """One operand of every kind: each dtype with axes and 0-d, and the three Python scalars."""
    out = []
    for name in NAMES:
        out.append(dc.random_pair(dd, rng, (3,), name, device))
        out.append(dc.random_pair(dd, rng, (), name, device))
    return out + [(True, True), (2, 2), (1.5, 1.5)]


def record(view):
    return f"(offset {view.offset}, strides {tuple(view.strides)})"


def check_kernel(dd, shape, dtype, dst, condition, a, b):
    """`where(dst, condition, a, b)` on raw views: the whole buffer of dst against PyTorch.

    Each operand is (flat values, offset, strides) over `shape`.
    """
    device = dd.PythonDevice()
    shape = tuple(shape)
    kinds = [dtype, "bool", dtype, dtype]
    buffers, views, torch_views, flats = [], [], [], []
    for (flat, offset, strides), kind in zip([dst, condition, a, b], kinds, strict=True):
        buffers.append(device.upload(list(flat), dc.dyad_dtype(dd, kind)))
        views.append(dd.View(buffers[-1], offset, shape, tuple(strides)))
        t = torch.tensor(list(flat), dtype=dc.torch_dtype(kind))
        flats.append(t)
        torch_views.append(t.as_strided(shape, tuple(strides), offset))
    names = ["dst", "condition", "a", "b"]
    parts = ", ".join(f"{n} {record(v)}" for n, v in zip(names, views, strict=True))
    what = f"where(dst, condition, a, b) on {dtype} views of shape {shape}: {parts}"
    try:
        returned = device.where(*views)
    except NotImplementedError:
        raise
    except Exception as error:  # noqa: BLE001
        check.that(False, f"{what}: raised {type(error).__name__}: {error}; {KERNEL}")
    check.that(returned is None, f"{what}: a kernel returns None, got {returned!r}; {KERNEL}")
    torch_views[0].copy_(torch.where(torch_views[1], torch_views[2], torch_views[3]))
    got, want = device.download(buffers[0]), flats[0].tolist()
    check.that(
        repr(got) == repr(want),
        f"storage of dst after {what}: expected {want}, got {got}; {KERNEL}",
        f"storage of dst before  {list(dst[0])}\n",
    )
    for position in (1, 2, 3):
        check.that(
            repr(device.download(buffers[position])) == repr(flats[position].tolist()),
            f"storage of {names[position]} after {what}: a kernel changes only dst; {KERNEL}",
        )


@case("the statement's example: where with promotion and broadcasting, masked_fill, nonzero", public=True)
def worked_example(ctx):
    dd = ctx.solution
    c = dc.pair(dd, [[True, False, True], [False, False, True]], "bool")
    x = dc.pair(dd, [[1, 2, 3], [4, 5, 6]], "int64")
    y = dc.pair(dd, [0.5, 1.5, 2.5], "float32")
    # The kernel call of the example: a is x cast to float32, b is y with strides (0, 1).
    check_kernel(
        dd, (2, 3), "float32", ([0.0] * 6, 0, (3, 1)), ([True, False, True, False, False, True], 0, (3, 1)),
        ([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 0, (3, 1)), ([0.5, 1.5, 2.5], 0, (0, 1)),
    )  # fmt: skip
    names = "with c = [[True, False, True], [False, False, True]], x = [[1, 2, 3], [4, 5, 6]], y = [0.5, 1.5, 2.5]"
    where(dd, c, x, y, what=f"dd.where(c, x, y) {names}")
    where(dd, c, x, (2.5, 2.5), what=f"dd.where(c, x, 2.5) {names}")
    where(dd, c, (float("inf"), float("inf")), (0.0, 0.0), SELECT, f"dd.where(c, inf, 0.0) {names}")
    fill(dd, x, c, (-1.5, -1.5), what=f"x.masked_fill(c, -1.5) {names}")
    fill(dd, y, c, (9, 9), what=f"y.masked_fill(c, 9) {names}")
    z = dc.pair(dd, [[0.0, -0.0, float("nan")], [1.5, 0.0, -2.0]], "float32")
    nonzero(dd, z, "z.nonzero() with z = [[0.0, -0.0, nan], [1.5, 0.0, -2.0]]")
    nonzero(dd, (z[0].mT, z[1].mT), "z.mT.nonzero() with z = [[0.0, -0.0, nan], [1.5, 0.0, -2.0]]")
    nonzero(dd, c, "c.nonzero() with c = [[True, False, True], [False, False, True]]")


@case("the kernel where on views with strides, offsets, and stride 0", public=True)
def where_kernel(ctx):
    dd = ctx.solution
    cells = [float(p) for p in range(12)]
    other = [-(p + 0.5) for p in range(12)]
    blank = [99.0] * 12
    flags = [True, False, False, True, True, False, True, True, False, False, True, False]
    # Four different records over one shape.
    check_kernel(dd, (2, 3), "float32", (blank, 1, (2, 4)), (flags, 0, (6, 1)), (cells, 2, (1, 3)), (other, 0, (3, 1)))
    check_kernel(dd, (3, 2), "float64", (blank, 2, (1, 4)), (flags, 1, (4, 2)), (cells, 0, (4, 1)), (other, 1, (2, 5)))
    # Stride 0 on any operand.
    check_kernel(dd, (2, 3), "int64", ([7] * 6, 0, (3, 1)), ([True, False, True], 0, (0, 1)), ([1, 2], 0, (1, 0)), ([-5], 0, (0, 0)))
    check_kernel(dd, (3, 2), "float32", (blank, 0, (2, 1)), ([False, True], 1, (0, 0)), (cells, 0, (1, 3)), ([10.0, 100.0], 0, (0, 1)))
    check_kernel(dd, (4,), "bool", ([False] * 12, 3, (2,)), (flags, 8, (1,)), ([True], 0, (0,)), (flags, 0, (3,)))
    # The element that is not taken plays no part.
    odd = [float("inf"), float("nan"), -float("inf"), 1.0]
    check_kernel(dd, (4,), "float32", (blank, 4, (1,)), ([True, False, False, True], 0, (1,)), (odd, 0, (1,)), ([0.0, 2.0, 3.0, float("nan")], 0, (1,)))
    # One element, and none.
    check_kernel(dd, (), "float32", (blank, 7, ()), (flags, 3, ()), (cells, 5, ()), (other, 6, ()))
    check_kernel(dd, (), "float32", (blank, 7, ()), (flags, 2, ()), (cells, 5, ()), (other, 6, ()))
    check_kernel(dd, (2, 0), "float32", (blank, 3, (4, 1)), (flags, 0, (1, 1)), (cells, 1, (1, 4)), (other, 0, (0, 0)))


@case("where: tensors and Python numbers of every dtype, broadcast shapes, and what it refuses", public=True)
def where_operands(ctx):
    dd = ctx.solution
    rng = random.Random(ctx.seed)
    ops = operands(dd, rng)
    ops += [dc.strided_pair(dd, rng, (2, 1, 3), "float32"), dc.strided_pair(dd, rng, (4, 1), "int64")]
    c = dc.strided_pair(dd, rng, (4, 3), "bool")
    for a, b in itertools.product(ops, repeat=2):
        where(dd, c, a, b)
    # A 0-d condition, an empty one, and one that is broadcast against larger operands.
    x, y = dc.random_pair(dd, rng, (2, 3), "float32"), dc.random_pair(dd, rng, (2, 3), "int64")
    for flag in (True, False):
        where(dd, dc.pair(dd, flag, "bool"), x, y)
    where(dd, dc.pair(dd, [True, False, True], "bool"), x, y)
    where(dd, dc.pair(dd, [[True], [False]], "bool"), x, (0, 0))
    where(dd, dc.pair(dd, [[], []], "bool"), dc.pair(dd, [[], []], "float32"), (1, 1))
    # Selection, not arithmetic.
    edge = dc.pair(dd, [float("inf"), float("nan"), -float("inf"), 1.0], "float32")
    zero = dc.pair(dd, [0.0, 2.0, float("nan"), float("inf")], "float32")
    for flags in ([True, False, False, True], [False, True, True, False]):
        where(dd, dc.pair(dd, flags, "bool"), edge, zero, SELECT)
        where(dd, dc.pair(dd, flags, "bool"), edge, (0.0, 0.0), SELECT)
    # What it refuses.
    for dtype in ("int64", "float32"):
        bad = dc.random_pair(dd, rng, (2, 3), dtype)
        result = where(dd, bad, x, y, CONDITION, f"dd.where(c, a, b) with a condition c of dtype {dtype}")
        check.that(result is None, "the test is wrong: PyTorch accepts this condition")
    fits_not = "shapes that do not broadcast raise RuntimeError"
    where(dd, dc.random_pair(dd, rng, (5,), "bool"), x, y, fits_not)
    where(dd, dc.random_pair(dd, rng, (2, 3), "bool"), x, dc.random_pair(dd, rng, (3, 2)), fits_not)
    other_type = "an input or other that is not a tensor, a bool, an int, or a float raises TypeError, as in result_type"
    where(dd, c, x, (None, None), other_type, "dd.where(c, a, None)")


@case("masked_fill: every dtype and layout, the cast of the value, broadcast masks, x unchanged", public=True)
def masked_fill(ctx):
    dd = ctx.solution
    rng = random.Random(ctx.seed)
    for shape in SHAPES:
        for dtype in NAMES:
            x = dc.strided_pair(dd, rng, shape, dtype)
            mask = dc.strided_pair(dd, rng, shape, "bool")
            for value in (-1.0, 2.7, 3, True, 0):
                fill(dd, x, mask, (value, value))
    x = dc.random_pair(dd, rng, (2, 3), "float32")
    i = dc.random_pair(dd, rng, (2, 3), "int64")
    # A 0-d tensor as the value, of any dtype: it is cast to the dtype of x.
    mask = dc.pair(dd, [[True, False, True], [False, True, False]], "bool")
    for value in (dc.pair(dd, 9.9, "float32"), dc.pair(dd, 7, "int64"), dc.pair(dd, True, "bool"), dc.pair(dd, 0.1, "float64")):
        fill(dd, x, mask, value)
        fill(dd, i, mask, value)
    # A mask with fewer axes, with an axis of size 1, with more axes than x, 0-d, all False, all True.
    for flags in ([True, False, True], [[True], [False]], [[[True, False, False]], [[False, False, True]]], True, False):
        fill(dd, x, dc.pair(dd, flags, "bool"), (9, 9))
        fill(dd, i, dc.pair(dd, flags, "bool"), (-4.9, -4.9))
    none = dc.pair(dd, [[False, False, False], [False, False, False]], "bool")
    fill(dd, x, none, (5.0, 5.0), UNCHANGED)
    empty = (dd.zeros(0, 3), torch.zeros(0, 3))
    fill(dd, empty, (dd.zeros(0, 3, dtype=dd.bool), torch.zeros(0, 3, dtype=torch.bool)), (1, 1))
    # What it refuses.
    for dtype in ("int64", "float32"):
        bad = dc.random_pair(dd, rng, (2, 3), dtype)
        result = fill(dd, x, bad, (1.0, 1.0), CONDITION, f"x.masked_fill(mask, 1.0) with a mask of dtype {dtype}")
        check.that(result is None, "the test is wrong: PyTorch accepts this mask")
    fill(dd, x, dc.random_pair(dd, rng, (2,), "bool"), (1, 1), "a mask that does not broadcast with the tensor raises RuntimeError")
    # A value tensor with axes is refused, whatever it holds: the value is never broadcast.
    for data in ([5.0], [[5.0]], [5.0, 6.0, 7.0], [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]):
        value = dc.pair(dd, data, "float32")
        for target in (x, i):
            result = fill(dd, target, mask, value, ZERO_D)
            check.that(result is None, "the test is wrong: PyTorch accepts this value tensor")


@case("nonzero: every dtype and layout, 0-d tensors, no nonzero element, no element at all", public=True)
def nonzero_indices(ctx):
    dd = ctx.solution
    rng = random.Random(ctx.seed)
    for shape in SHAPES:
        for dtype in NAMES:
            nonzero(dd, dc.strided_pair(dd, rng, shape, dtype))
            nonzero(dd, dc.random_pair(dd, rng, shape, dtype))
    # A view with an offset whose storage holds nonzero cells that the view does not cover.
    root = dc.pair(dd, dc.nest([5, 0, 6, 0, 0, 7, 8, 0, 0, 0, 9, 1], (3, 4)), "int64")
    for what, d, t in [
        ("x[1:, 1:].nonzero()", root[0][1:, 1:], root[1][1:, 1:]),
        ("x[:, ::2].nonzero()", root[0][:, ::2], root[1][:, ::2]),
        ("x.mT.nonzero()", root[0].mT, root[1].mT),
        ("x.expand(2, 3, 4).nonzero()", root[0].expand(2, 3, 4), root[1].expand(2, 3, 4)),
    ]:
        nonzero(dd, (d, t), f"{what} with x = [[5, 0, 6, 0], [0, 7, 8, 0], [0, 0, 9, 1]]")
    for dtype in ("float32", "float64"):
        odd = [0.0, -0.0, float("nan"), float("inf"), -float("inf"), -1e-30, 1e-45, -3.5]
        nonzero(dd, dc.pair(dd, odd, dtype), f"x.nonzero() with the {dtype} tensor [0.0, -0.0, nan, inf, -inf, -1e-30, 1e-45, -3.5]")
    for value in (5, 0, -2.5, 0.0, True, False):
        nonzero(dd, dc.pair(dd, value, {bool: "bool", int: "int64", float: "float32"}[type(value)]), f"dd.tensor({value!r}).nonzero(), a 0-d tensor")
    nonzero(dd, (dd.zeros(2, 3), torch.zeros(2, 3)), "dd.zeros(2, 3).nonzero()")
    nonzero(dd, (dd.zeros(0, 3), torch.zeros(0, 3)), "dd.zeros(0, 3).nonzero()")
    nonzero(dd, (dd.zeros(2, 0, 4), torch.zeros(2, 0, 4)), "dd.zeros(2, 0, 4).nonzero()")


@case("on a device that counts calls: one where call, and nonzero reads no single element")
def kernel_calls(ctx):
    dd = ctx.solution
    device = dc.counting_device(dd)
    c = dc.pair(dd, [[True, False, True], [False, False, True]], "bool", device)
    p = dc.pair(dd, [[1.0, 0.0, 3.0], [0.0, 5.0, 6.0]], "float32", device)
    q = dc.pair(dd, [[1, 2, 3], [4, 5, 6]], "int64", device)
    row = dc.pair(dd, [0.5, 1.5, 2.5], "float32", device)
    for what, call, torch_call, expected in [
        ("dd.where(c, p, row) (both float32)", lambda: dd.where(c[0], p[0], row[0]), lambda: torch.where(c[1], p[1], row[1]), {"where": 1}),
        ("dd.where(c, q, row) (int64 with float32)", lambda: dd.where(c[0], q[0], row[0]), lambda: torch.where(c[1], q[1], row[1]), {"copy": 1, "where": 1}),
        ("dd.where(c, p, 0.0)", lambda: dd.where(c[0], p[0], 0.0), lambda: torch.where(c[1], p[1], 0.0), {"where": 1}),
        ("dd.where(c, 1, 0)", lambda: dd.where(c[0], 1, 0), lambda: torch.where(c[1], 1, 0), {"where": 1}),
        ("p.masked_fill(c, 9)", lambda: p[0].masked_fill(c[0], 9), lambda: p[1].masked_fill(c[1], 9), {"where": 1}),
        ("q.mT.masked_fill(c.mT, 2.7)", lambda: q[0].mT.masked_fill(c[0].mT, 2.7), lambda: q[1].mT.masked_fill(c[1].mT, 2.7), {"where": 1}),
    ]:
        device.reset()
        got = call()
        dc.check_calls(device, expected, what, COST)
        check.that(
            isinstance(got, dd.Tensor) and got._storage.device is device,
            f"device after {what}: expected the device of the operands (counting); {FRESH}",
        )
        dc.check(got, torch_call(), f"{what} on the counting device", exact=True, rule=WHERE)
    for what, d, t in [
        ("p.nonzero()", p[0], p[1]),
        ("p.mT[1:].nonzero()", p[0].mT[1:], p[1].mT[1:]),
        ("c.nonzero()", c[0], c[1]),
        ("q.nonzero()", q[0], q[1]),
    ]:
        device.reset()
        got = d.nonzero()
        reads = device.calls["read"]
        downloads = device.calls["download"]
        check.that(
            reads == 0 and downloads == 1,
            f"device calls during {what}: expected no single-element read and exactly one download, "
            f"got {reads} reads and {downloads} downloads; {COST}; the elements reach the host in one download",
            f"{what}\n  all calls  {dict(device.calls)}\n",
        )
        check.that(
            isinstance(got, dd.Tensor) and got._storage.device is device,
            f"device after {what}: expected the device of the tensor (counting), got another device; {FRESH}",
        )
        dc.check(got, t.nonzero(), f"{what} on the counting device", exact=True, rule=NONZERO)


@case("where, masked_fill, and nonzero on a device with opaque buffers")
def devices(ctx):
    dd = ctx.solution
    device = dc.opaque_device(dd)
    rng = random.Random(ctx.seed)
    for left, right in [("float32", "int64"), ("int64", "bool"), ("float64", "float32"), ("bool", "bool")]:
        c = dc.strided_pair(dd, rng, (2, 3, 4), "bool", device)
        a = dc.strided_pair(dd, rng, (3, 1), left, device)
        b = dc.strided_pair(dd, rng, (2, 1, 4), right, device)
        where(dd, c, a, b)
        where(dd, c, a, (2, 2))
        where(dd, c, (0.5, 0.5), b)
        fill(dd, a, c, (3, 3))
        fill(dd, b, dc.strided_pair(dd, rng, (4,), "bool", device), (-1.5, -1.5))
        for x in (a, b, c):
            got = nonzero(dd, x)
            check.that(
                got._storage.device is device,
                f"device after x.nonzero() on the opaque device: expected the device of x, got another device; {FRESH}",
            )
    # Tensors on two devices: each of the three operands in turn is on the other one.
    here = {name: dd.tensor(data) for name, data in [("c", [True, False]), ("a", [1.0, 2.0]), ("b", [3.0, 4.0])]}
    there = {name: dd.tensor(t.tolist(), device=device) for name, t in here.items()}
    for odd in ("c", "a", "b"):
        for home, away in ((here, there), (there, here)):
            c, a, b = ((away if name == odd else home)[name] for name in ("c", "a", "b"))
            where_name = "the opaque device" if away is there else "the python device"
            what = f"dd.where(c, a, b) with {odd} on {where_name} and the other two on the other device"
            expect(RuntimeError, lambda: dd.where(c, a, b), what, ONE_DEVICE)  # noqa: B023
    expect(
        RuntimeError, lambda: here["a"].masked_fill(there["c"], 0.0),
        "x.masked_fill(mask, 0.0) with x on the python device and mask on the opaque device", ONE_DEVICE,
    )  # fmt: skip


@case("seeded random where, masked_fill, and nonzero on strided and expanded operands")
def random_cases(ctx):
    dd = ctx.solution
    rng = random.Random(ctx.seed)
    shapes = [((3, 4), (3, 4), (4,)), ((2, 3, 4), (4,), (3, 1)), ((3, 1), (1, 4), ()), ((1,), (2, 3, 1), (3, 1)), ((), (3,), (2, 1))]
    for _ in range(80):
        trio = list(rng.choice(shapes))
        rng.shuffle(trio)
        c = dc.strided_pair(dd, rng, trio[0], "bool")
        a = dc.strided_pair(dd, rng, trio[1], rng.choice(NAMES))
        b = dc.strided_pair(dd, rng, trio[2], rng.choice(NAMES))
        where(dd, c, a, b)
    for _ in range(60):
        shape = rng.choice(SHAPES)
        x = dc.strided_pair(dd, rng, shape, rng.choice(NAMES))
        mask = dc.strided_pair(dd, rng, shape, "bool")
        if shape and rng.random() < 0.3:
            x = (x[0].expand(2, *shape), x[1].expand(2, *shape))
        fill(dd, x, mask, (rng.choice([-1.0, 2.7, 3, True, 0]),) * 2)
        nonzero(dd, x)


REFUSED = (
    "masked_fill calls the given _check_number(value, self.dtype), and where calls it for a "
    "Python number with the result type: a nan, an infinity, or a float out of range into "
    "int64 and a finite float beyond float32 into float32 raise RuntimeError"
)


@case("masked_fill and where with a number that PyTorch refuses to store")
def refused_numbers(ctx):
    dd = ctx.solution
    nan, inf = float("nan"), float("inf")
    for dtype, values in [("int64", [nan, inf, -inf, 1e30]), ("float32", [1e40, -1e39]), ("bool", ["a"])]:
        x = dc.pair(dd, [[1, 0, 1], [0, 1, 1]], dtype)
        mask = dc.pair(dd, [True, False, True], "bool")
        for value in values:
            what = f"x.masked_fill(mask, {value!r}) with x of dtype {dtype}"
            dc.check_raises(lambda: x[0].masked_fill(mask[0], value), lambda: x[1].masked_fill(mask[1], value), what, REFUSED)  # noqa: B023
    for dtype, values in [("int64", [2.7, True]), ("float32", [nan, inf, 3.0e38]), ("bool", [nan, 0.0])]:
        x = dc.pair(dd, [[1, 0, 1], [0, 1, 1]], dtype)
        mask = dc.pair(dd, [True, False, True], "bool")
        for value in values:
            what = f"x.masked_fill(mask, {value!r}) with x of dtype {dtype}"
            dc.check(x[0].masked_fill(mask[0], value), x[1].masked_fill(mask[1], value), what, dd=dd, exact=True, rule=REFUSED)
    c = dc.pair(dd, [True, False, True], "bool")
    single = dc.pair(dd, [1.0, 2.0, 3.0], "float32")
    whole = dc.pair(dd, [1, 2, 3], "int64")
    for label, d_call, t_call in [
        ("dd.where(c, x, 1e40) with a float32 x", lambda: dd.where(c[0], single[0], 1e40), lambda: torch.where(c[1], single[1], 1e40)),
        ("dd.where(c, -1e39, x) with a float32 x", lambda: dd.where(c[0], -1e39, single[0]), lambda: torch.where(c[1], -1e39, single[1])),
        ("dd.where(c, 1e40, 2.0)", lambda: dd.where(c[0], 1e40, 2.0), lambda: torch.where(c[1], 1e40, 2.0)),
    ]:
        dc.check_raises(d_call, t_call, label, REFUSED)
    # The result type decides: an int64 tensor beside a nan computes in float32, which holds it.
    got, want = dd.where(c[0], whole[0], nan), torch.where(c[1], whole[1], nan)
    dc.check(got, want, "dd.where(c, x, nan) with an int64 x", dd=dd, exact=True, rule=REFUSED)

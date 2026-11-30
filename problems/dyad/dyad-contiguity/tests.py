"""Tests for dyad-contiguity, a lesson of the chain `dyad`.

`is_contiguous()` is compared with PyTorch on views and on tensors laid directly over a
storage. The kernel `copy` is called directly with `View` records over buffers of the
python device and compared with PyTorch's `copy_` on the same layout: the whole
destination buffer is compared, so a write outside the destination view shows.

A clone is laid out contiguously in dyad, where PyTorch keeps the strides of a dense
source (the statement says so). Clones are therefore compared with PyTorch on shape,
dtype, and values, and with dyad's own rule for the layout (`dc.check_fresh`).

Which case is written for which mutant:
    copy_reads_row_major, clone_keeps_layout                    worked_example
    size_one_axes_not_skipped, empty_not_contiguous             contiguity
    contiguous_needs_offset_zero                                contiguity
    copy_writes_row_major, copy_skips_cast                      copy_kernel
    contiguous_always_copies, clone_shares_storage              copies
    clone_reads_elements                                        kernel_calls
"""

import math
import random

import torch

from learnai.judge import case, check
from learnai.kit import dyadcheck as dc

COPY = (
    "copy(dst, src) walks each view by its own offset and strides, casts to the dtype of "
    "dst, and changes only the cells that dst covers"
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
KERNEL = (
    "clone is one call of the copy kernel, a contiguous() that returns the tensor itself "
    "runs no kernel, and the front end reads and writes no single element"
)

# Every axis has its own size, and a size of 1 appears in every position.
SHAPES = [(), (4,), (1,), (3, 5), (1, 5), (3, 1), (2, 3, 4), (1, 3, 4), (2, 1, 4), (2, 3, 1)]
SHAPES += [(2, 3, 4, 5)]
DTYPES = ("float32", "float64", "int64", "bool")


def record(offset, shape, strides):
    return f"offset {offset}, shape {tuple(shape)}, strides {tuple(strides)}"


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
    """A view of `d` made by indexing, `permute`, `squeeze`, and `unsqueeze`, and the same view of `t`."""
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


@case("the statement's example: is v contiguous, v.clone(), and contiguous()", public=True)
def worked_example(ctx):
    dd = ctx.solution
    d, t = counting(dd)
    v_d, v_t = d[:, 1::2].permute(1, 0), t[:, 1::2].permute(1, 0)
    name = "v = x[:, 1::2].permute(1, 0)"
    check_contiguity(v_d, v_t, name)
    # The copy that v.clone() asks for: v into six new cells.
    check_copy(dd, ([0] * 6, "int64", 0, (3, 1)), (list(range(12)), "int64", 1, (2, 4)), (2, 3))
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


@case("the kernel copy: views with strides and offsets, casts, cells outside dst", public=True)
def copy_kernel(ctx):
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


@case("copy on seeded random pairs of views and every pair of dtypes")
def random_copy(ctx):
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


@case("on a device that counts calls: clone is one copy call, no single-element reads")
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
    ]:
        device.reset()
        result = call()
        if isinstance(result, dd.Tensor):
            check.that(
                result._storage.device is device,
                f"{what}: a clone is on the device of the tensor it copies, and this one is "
                f"on another device; {CLONE}",
            )
        dc.check_calls(device, expected, what, KERNEL)
    dc.check(view.clone(), t.permute(2, 0, 1), "x.permute(2, 0, 1).clone() on the counting device", exact=True, rule=CLONE)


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

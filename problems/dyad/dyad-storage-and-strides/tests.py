"""Tests for dyad-storage-and-strides, a lesson of the chain `dyad`.

Tensors are compared with PyTorch through `dyadcheck`. Every case lays a tensor directly
over a flat storage with strides and an offset that no constructor would choose
(`dc.raw_pair`), so only the address formula reads the right cells. Indexing belongs to
a later lesson: elements are read with `tolist()` and `item()` only.

Which case is written for which mutant:
    strides_ignored, offset_ignored, tolist_assumes_contiguous   worked_example
    zero_size_stride_zero                                        contiguous_strides
    item_reads_first_cell                                        item_and_bool
    tensor_copies_cells                                          record
    uses_numpy                                                   every case (forbidden_source)
"""

# ruff: noqa: B023
# The lambdas below close over loop variables on purpose: `dc.check_raises` calls each
# at once, before the loop moves on.

import random

import torch

from learnai.judge import case, check
from learnai.kit import dyadcheck as dc

FORMULA = "element (i0, ..., ik) is the storage cell at offset + sum(i_d * strides[d])"
DEVICE_ONLY = (
    "only the device looks inside a buffer: the tensor reads through device.read and "
    "device.download"
)
KINDS = "item() and tolist() give a Python bool for bool, an int for int64, a float for floats"

# The storage of the statement's example: cell p holds the number p.
CELLS = [float(p) for p in range(12)]
# (shape, strides, offset) of the four tensors the statement lays over it.
EXAMPLE = [((2, 3), (3, 1), 0), ((3, 2), (1, 3), 0), ((2, 3), (6, 2), 1), ((2, 2), (6, 1), 4)]

DTYPES = ("float32", "float64", "int64", "bool")


def laid(shape, strides, offset):
    return f"a tensor with shape {tuple(shape)}, strides {tuple(strides)}, offset {offset}"


def same(got, want, what, rule):
    """Exact equality of plain Python values, bools and ints kept apart."""
    ok = got == want and repr(got) == repr(want)
    check.that(ok, f"{what}: expected {want!r}, got {got!r}; {rule}")


def random_layout(rng):
    """A random shape with distinct sizes, random strides (0 included), and an offset."""
    shape = rng.sample([1, 2, 3, 4], rng.randint(0, 3))
    strides = [rng.randint(0, 5) for _ in shape]
    offset = rng.randint(0, 5)
    reach = offset + sum((n - 1) * s for n, s in zip(shape, strides, strict=True))
    return shape, strides, offset, reach + rng.randint(1, 3)


@case("the statement's example: four tensors over one storage of 12 cells", public=True)
def worked_example(ctx):
    dd = ctx.solution
    for shape, strides, offset in EXAMPLE:
        d, t = dc.raw_pair(dd, CELLS, shape, strides, offset)
        dc.check_view(d, t, f"tolist() of {laid(shape, strides, offset)}", dd=dd, rule=FORMULA)
        same(d.numel(), t.numel(), f"numel() of {laid(shape, strides, offset)}", "numel")
        same(d._storage.tolist(), CELLS, "Storage.tolist()", "the storage keeps all 12 cells")


@case("Tensor(storage, shape, strides, offset) stores the record it is given", public=True)
def record(ctx):
    dd = ctx.solution
    device = dd._find_device("python")
    storage = dd.Storage(device, dd.float32, values=[0.5, 2.0, 1.0])
    d = dd.Tensor(storage, (3,))
    same(
        (d.stride(), d.storage_offset()),
        ((1,), 0),
        "(stride(), storage_offset()) of Tensor(storage, (3,))",
        "without strides a tensor gets the contiguous strides of its shape, and the offset "
        "defaults to 0",
    )
    check.that(
        d._storage is storage and d._base is None,
        "Tensor(storage, (3,)): `_storage` must be the storage it was given and `_base` None",
    )
    same(
        d.dtype,
        dd.float32,
        "dtype of Tensor(storage, (3,))",
        "a tensor has the dtype of its storage",
    )
    d = dd.Tensor(storage, [1, 3], [5, 1], 0)
    same(
        (d.shape, d.stride(), d._strides),
        ((1, 3), (5, 1), (5, 1)),
        "(shape, stride(), _strides) of Tensor(storage, [1, 3], [5, 1], 0)",
        "shape and strides are stored as tuples",
    )
    big = dd.Storage(device, dd.int64, values=list(range(30)))
    d = dd.Tensor(big, (2, 3, 4))
    same(
        d.stride(),
        (12, 4, 1),
        "stride() of Tensor(storage, (2, 3, 4))",
        "without strides a tensor gets the contiguous strides of its shape",
    )
    d = dd.Tensor(big, (2, 2), (7, 3), 4)
    same(
        (d._offset, d.storage_offset(), d._storage.size),
        (4, 4, 30),
        "(_offset, storage_offset(), _storage.size) of Tensor(storage of 30, (2, 2), (7, 3), 4)",
        "the constructor stores what it is given: a tensor may cover a few cells of a longer storage",
    )
    same(
        d.tolist(),
        [[4, 7], [11, 14]],
        "tolist() of Tensor(storage of 30, (2, 2), (7, 3), 4)",
        FORMULA,
    )
    # Nothing writes through a tensor in this lesson, so the cell is written on the device.
    live = (
        "a tensor holds no elements of its own: item() and tolist() read the storage each "
        "time they are called"
    )
    one = dd.Tensor(big, (), (), 14)
    device.write(big.buffer, 14, -3)
    same(
        d.tolist(),
        [[4, 7], [11, -3]],
        "tolist() of Tensor(storage of 30, (2, 2), (7, 3), 4), made before storage cell 14 "
        "was set to -3",
        live,
    )
    same(one.item(), -3, "item() of a 0-d tensor at offset 14, made before that write", live)


@case("_contiguous_strides: each stride is the product of the sizes to its right", public=True)
def contiguous_strides(ctx):
    dd = ctx.solution
    rule = "a contiguous stride is the product of the sizes to its right, a size of 0 counting as 1"
    for shape in [
        (),
        (5,),
        (2, 3),
        (2, 3, 4),
        (4, 1, 3),
        (1, 1),
        (2, 0, 3),
        (0,),
        (3, 0),
        (0, 0, 2),
    ]:
        want = tuple(torch.empty(shape).stride())
        same(dd._contiguous_strides(shape), want, f"_contiguous_strides({shape})", rule)
    same(
        dd._contiguous_strides([2, 3]),
        (3, 1),
        "_contiguous_strides([2, 3])",
        "the result is a tuple",
    )


@case("shape, size(dim), stride(dim), storage_offset(), numel(), dim(), len()", public=True)
def accessors(ctx):
    dd = ctx.solution
    shape, strides, offset = (4, 1, 3), (2, 7, 5), 3
    d, t = dc.raw_pair(dd, range(40), shape, strides, offset, "int64")
    what = laid(shape, strides, offset)
    stored = "the accessors report what the tensor was built with"
    same(d.shape, shape, f"shape of {what}", stored)
    same(d.size(), tuple(t.size()), f"size() of {what}", stored)
    same(d.stride(), tuple(t.stride()), f"stride() of {what}", stored)
    same(d.storage_offset(), t.storage_offset(), f"storage_offset() of {what}", stored)
    same(d.numel(), t.numel(), f"numel() of {what}", "numel is the product of the sizes")
    same((d.dim(), d.ndim), (t.dim(), t.ndim), f"(dim(), ndim) of {what}", "the number of axes")
    same(len(d), len(t), f"len() of {what}", "len is the size of axis 0")
    same(d.dtype, dd.int64, f"dtype of {what}", "a tensor has the dtype of its storage")
    negative = "a negative dim counts from the end"
    for dim in range(-3, 3):
        same(d.size(dim), t.size(dim), f"size({dim}) of {what}", negative)
        same(d.stride(dim), t.stride(dim), f"stride({dim}) of {what}", negative)
    out = "a dim outside [-ndim, ndim - 1] raises IndexError"
    for dim in (3, -4):
        dc.check_raises(lambda: d.size(dim), lambda: t.size(dim), f"size({dim}) of {what}", out)
        dc.check_raises(
            lambda: d.stride(dim), lambda: t.stride(dim), f"stride({dim}) of {what}", out
        )
    zero_d, zero_t = dc.raw_pair(dd, range(6), (), (), 4, "int64")
    same(
        (zero_d.numel(), zero_d.ndim, zero_d.shape),
        (1, 0, ()),
        "(numel(), ndim, shape) of a 0-d tensor",
        "a 0-d tensor has no axes and one element",
    )
    dc.check_raises(
        lambda: len(zero_d),
        lambda: len(zero_t),
        "len() of a 0-d tensor",
        "a 0-d tensor has no axis 0, so len raises TypeError",
    )
    none = "a 0-d tensor has no axis: size(dim) and stride(dim) raise IndexError for every dim"
    for dim in (0, -1, 1):
        dc.check_raises(
            lambda: zero_d.size(dim), lambda: zero_t.size(dim), f"size({dim}) of a 0-d tensor", none
        )
        dc.check_raises(
            lambda: zero_d.stride(dim),
            lambda: zero_t.stride(dim),
            f"stride({dim}) of a 0-d tensor",
            none,
        )
    same((zero_d.size(), zero_d.stride()), ((), ()), "(size(), stride()) of a 0-d tensor", stored)


@case("item() and bool() read the one element at the offset", public=True)
def item_and_bool(ctx):
    dd = ctx.solution
    at_offset = "the one element of a one-element tensor is the storage cell at `offset`"
    for shape, strides, offset in [
        ((), (), 5),
        ((1,), (9,), 3),
        ((1, 1), (3, 7), 2),
        ((1, 1, 1), (0, 0, 0), 7),
    ]:
        for name, flat in (("float32", [0.5 * p for p in range(8)]), ("int64", range(20, 28))):
            d, t = dc.raw_pair(dd, flat, shape, strides, offset, name)
            same(d.item(), t.item(), f"item() of {laid(shape, strides, offset)}", at_offset)
            same(bool(d), bool(t), f"bool() of {laid(shape, strides, offset)}", at_offset)
    d, t = dc.raw_pair(dd, [True, False, True], (1,), (1,), 1, "bool")
    same(d.item(), False, "item() of a bool tensor with offset 1", at_offset)
    same(bool(d), False, "bool() of a bool tensor with offset 1", at_offset)
    d, t = dc.raw_pair(dd, [0.0, 0.1, 3.0], (1, 1), (1, 1), 1)
    same(d.item(), t.item(), "item() of a float32 tensor over the cell that holds 0.1", KINDS)
    d, t = dc.raw_pair(dd, [5, 0, 7], (), (), 1, "int64")
    same((d.item(), bool(d)), (0, False), "(item(), bool()) of a 0-d int64 tensor over a 0", KINDS)
    one = "item() and bool() need exactly one element and raise RuntimeError otherwise"
    for shape, strides in [
        ((2,), (1,)),
        ((3, 1), (1, 1)),
        ((0,), (1,)),
        ((2, 2), (0, 0)),
        ((1, 2, 1), (1, 1, 1)),
        ((2, 1, 1, 1), (1, 0, 0, 0)),
        ((1, 0, 1), (1, 1, 1)),
    ]:
        d, t = dc.raw_pair(dd, [1.0, 1.0, 1.0], shape, strides)
        dc.check_raises(
            lambda: d.item(), lambda: t.item(), f"item() of a tensor of shape {shape}", one
        )
        dc.check_raises(
            lambda: bool(d), lambda: bool(t), f"bool() of a tensor of shape {shape}", one
        )


@case("random shapes, strides, and offsets in every dtype read through the formula")
def random_layouts(ctx):
    dd = ctx.solution
    rng = random.Random(ctx.seed)
    for trial in range(120):
        shape, strides, offset, size = random_layout(rng)
        name = DTYPES[trial % 4]
        d, t = dc.raw_pair(dd, dc.values(rng, size, name), shape, strides, offset, name)
        what = laid(shape, strides, offset)
        dc.check_view(d, t, f"tolist() of {what}", dd=dd, rule=FORMULA)
        same(d.numel(), t.numel(), f"numel() of {what}", "numel is the product of the sizes")
        if d.numel() == 1:
            same(d.item(), t.item(), f"item() of {what}", FORMULA)


@case("stride 0 and overlapping strides: one cell read at several indices")
def repeated_cells(ctx):
    dd = ctx.solution
    rule = "a stride of 0 reads the same cell at every index of that axis; " + FORMULA
    flat = [1.5, -2.0, 3.25, 4.0, -5.5, 6.0, 7.75]
    for shape, strides, offset in [
        ((3, 2), (0, 1), 4),
        ((2, 3), (1, 0), 2),
        ((3, 2), (1, 1), 1),
        ((2, 3, 2), (0, 1, 2), 0),
    ]:
        d, t = dc.raw_pair(dd, flat, shape, strides, offset)
        dc.check_view(d, t, f"tolist() of {laid(shape, strides, offset)}", dd=dd, rule=rule)


@case("tensors with no elements: an axis of size 0 gives an empty list at its depth")
def empty_tensors(ctx):
    dd = ctx.solution
    empty = "an axis of size 0 gives an empty list at its depth, and nothing is read"
    for shape, strides, offset in [
        ((0,), (1,), 2),
        ((2, 0, 3), (4, 1, 1), 0),
        ((0, 2), (0, 0), 3),
        ((2, 0), (1, 1), 0),
        ((1, 0, 1), (9, 9, 9), 50),
    ]:
        d, t = dc.raw_pair(dd, [1.0, 2.0, 3.0, 4.0], shape, strides, offset)
        dc.check_view(d, t, f"tolist() of {laid(shape, strides, offset)}", dd=dd, rule=empty)
        same(
            d.numel(),
            0,
            f"numel() of {laid(shape, strides, offset)}",
            "numel is the product of the sizes",
        )
    storage = dd.Storage(dd._find_device("python"), dd.float32, size=0)
    d = dd.Tensor(storage, (2, 0, 3))
    same(
        (d.stride(), d.tolist()),
        ((3, 3, 1), [[], []]),
        "(stride(), tolist()) of Tensor(empty storage, (2, 0, 3))",
        "contiguous strides count a size of 0 as 1",
    )


@case("on a device with opaque buffers: every read goes through the device")
def opaque_buffers(ctx):
    dd = ctx.solution
    device = dc.opaque_device(dd)
    rng = random.Random(ctx.seed)
    for trial in range(30):
        shape, strides, offset, size = random_layout(rng)
        name = DTYPES[trial % 4]
        d, t = dc.raw_pair(dd, dc.values(rng, size, name), shape, strides, offset, name, device)
        what = laid(shape, strides, offset)
        check.that(
            d._storage.device is device,
            f"{what} on the opaque device: the tensor must keep the storage it was given",
        )
        dc.check_view(d, t, f"tolist() of {what} on the opaque device", dd=dd, rule=DEVICE_ONLY)
        if d.numel() == 1:
            same(d.item(), t.item(), f"item() of {what} on the opaque device", DEVICE_ONLY)
            same(bool(d), bool(t), f"bool() of {what} on the opaque device", DEVICE_ONLY)

"""Tests for dyad-storage-and-strides, lesson 1 of the chain `dyad`.

Tensors are compared with PyTorch through `dyadcheck`. Most cases lay a tensor directly
over a flat storage with strides and an offset that no constructor would choose
(`dc.raw_pair`), so only the address formula reads the right cells. Indexing belongs
to the next lesson: elements are read with `tolist()` and `item()` only.

Which case is written for which mutant:
    strides_ignored, offset_ignored, tolist_assumes_contiguous   worked_example
    item_reads_first_cell                                        item_and_bool
    byte_strides                                                 from_nesting
    float_default_float64, bool_read_as_int, dtype_from_last_value   dtypes
    version_not_from_storage                                     storage_fields
    ragged_accepted                                              ragged_nesting
    uses_numpy                                                   every case (forbidden_source)
"""

# ruff: noqa: B023
# The lambdas below close over loop variables on purpose: `dc.check_raises` calls each
# at once, before the loop moves on.

import array
import math
import random

import torch

from learnai.judge import case, check
from learnai.kit import dyadcheck as dc

FORMULA = "element (i0, ..., ik) is the storage cell at offset + sum(i_d * strides[d])"
ELEMENTS = (
    "strides are counted in elements, not bytes: a contiguous (2, 3) tensor has strides (3, 1)"
)
ROUNDED = "a float32 element is rounded to float32 when it is stored, so the buffer must be typed"
DEVICE_ONLY = (
    "only the device looks inside a buffer: the tensor reads through device.read and "
    "device.download"
)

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


def raises(kind, call, what, rule):
    try:
        got = call()
    except NotImplementedError:
        raise
    except kind:
        return
    except Exception as error:  # noqa: BLE001
        check.that(
            False,
            f"{what}: expected {kind.__name__}, got {type(error).__name__}; {rule}",
            f"{type(error).__name__}: {error}",
        )
    check.that(False, f"{what}: expected {kind.__name__}, got the result {got!r}; {rule}")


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


@case("dd.tensor: shape from the nesting, row-major storage, contiguous strides", public=True)
def from_nesting(ctx):
    dd = ctx.solution
    row_major = "dd.tensor stores the elements in row-major order: the last index moves fastest"
    for shape in [(2, 3), (4,), (), (3, 1, 2), (1, 4, 3), (2, 3, 1)]:
        flat = [float(v) for v in range(10, 10 + math.prod(shape))]
        data = dc.nest(flat, shape)
        d, t = dc.pair(dd, data)
        what = f"dd.tensor({data})"
        dc.check_view(d, t, what, dd=dd, rule=ELEMENTS)
        same(d._storage.tolist(), flat, f"storage of {what}", row_major)
        same(d._storage.size, len(flat), f"storage size of {what}", "one cell per element")
        check.that(
            d._base is None, f"`_base` of {what}: expected None; a new tensor owns its storage"
        )
        same(d._version, 0, f"`_version` of {what}", "a new storage starts at version 0")
        check.that(
            type(d.shape) is tuple and type(d.stride()) is tuple,
            f"{what}: `shape` and `stride()` must be tuples, got {type(d.shape).__name__} and "
            f"{type(d.stride()).__name__}",
        )
    d, t = dc.pair(dd, ((1.0, 2.0), (3.0, 4.0)))
    dc.check_view(d, t, "dd.tensor of nested tuples", dd=dd, rule=ELEMENTS)


@case(
    "dtype: inferred from the values, or given and cast; float32 is rounded on store", public=True
)
def dtypes(ctx):
    dd = ctx.solution
    kinds = "item() and tolist() give a Python bool for bool, an int for int64, a float for floats"
    same(
        dd.tensor([True, False]).tolist(), [True, False], "dd.tensor([True, False]).tolist()", kinds
    )
    same(dd.tensor([[3]]).item(), 3, "dd.tensor([[3]]).item()", kinds)
    same(dd.tensor(2, dtype=dd.float32).item(), 2.0, "dd.tensor(2, dtype=dd.float32).item()", kinds)
    infer = "without dtype: all bools give bool, bools and ints give int64, any float gives float32"
    for data in [
        [True, False], [True, 2], [2, True], [1, 2, 3], [1, 2.5, True], [2.5, 1, True],
        [[2, True], [False, 3]], [True, 0.5], 3, 2.5, True, [[1.5], [2]],
    ]:  # fmt: skip
        d, t = dd.tensor(data), torch.tensor(data)
        dc.check_view(d, t, f"dd.tensor({data})", dd=dd, rule=infer)
    cast = "with dtype, each value is cast: to int64 by truncating toward zero, to bool by `!= 0`"
    data = [[1.7, -1.7, 0.0], [2, True, 0.1]]
    for name in DTYPES:
        d, t = dc.pair(dd, data, name)
        dc.check_view(d, t, f"dd.tensor({data}, dtype=dd.{name})", dd=dd, rule=cast)
    same(dd.tensor([0.1]).item(), torch.tensor([0.1]).item(), "dd.tensor([0.1]).item()", ROUNDED)
    same(
        dd.tensor([0.1], dtype=dd.float64).item(),
        0.1,
        "float64 dd.tensor([0.1]).item()",
        "a float64 element is stored as it is",
    )
    same(dd.tensor([]).dtype, dd.float32, "dtype of dd.tensor([])", "an empty list gives float32")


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
        (zero_d.numel(), zero_d.dim(), zero_d.shape),
        (1, 0, ()),
        "(numel, dim, shape) of a 0-d tensor",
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
    one = "item() and bool() need exactly one element and raise RuntimeError otherwise"
    for shape in [(2,), (3, 1), (0,)]:
        d, t = dc.pair(dd, dc.nest([1.0] * math.prod(shape), shape))
        dc.check_raises(
            lambda: d.item(), lambda: t.item(), f"item() of a tensor of shape {shape}", one
        )
        dc.check_raises(
            lambda: bool(d), lambda: bool(t), f"bool() of a tensor of shape {shape}", one
        )


@case("ragged nesting is refused", public=True)
def ragged_nesting(ctx):
    dd = ctx.solution
    rule = (
        "lists at one depth must have one length (ValueError), and a number cannot stand "
        "beside a list (TypeError)"
    )
    for data in [
        [[1, 2], [3]],
        [[1, 2], [3, 4, 5]],
        [[1, 2], 3],
        [3, [1, 2]],
        [[[1], [2]], [3, 4]],
    ]:
        dc.check_raises(
            lambda: dd.tensor(data), lambda: torch.tensor(data), f"dd.tensor({data})", rule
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


@case("tensors with no elements, and deep or one-element nesting")
def empty_and_edges(ctx):
    dd = ctx.solution
    empty = (
        "an axis of size 0 gives an empty list at its depth, and contiguous strides count it as 1"
    )
    for data in [[], [[], []], [[[]]], [[[1, 2, 3]]], [[[[5]]]], [7]]:
        dc.check_view(dd.tensor(data), torch.tensor(data), f"dd.tensor({data})", dd=dd, rule=empty)
    for shape, strides, offset in [((0,), (1,), 2), ((2, 0, 3), (4, 1, 1), 0), ((0, 2), (0, 0), 3)]:
        d, t = dc.raw_pair(dd, [1.0, 2.0, 3.0, 4.0], shape, strides, offset)
        dc.check_view(d, t, f"tolist() of {laid(shape, strides, offset)}", dd=dd, rule=empty)
        same(
            d.numel(),
            0,
            f"numel() of {laid(shape, strides, offset)}",
            "numel is the product of the sizes",
        )


@case("the python device: allocate, upload, download, read, write on typed buffers")
def device_memory(ctx):
    dd = ctx.solution
    device = dd.PythonDevice()
    typed = "a buffer of the python device is an array.array with the typecode of its dtype"
    cast = "upload and write cast with dtype.python_type, and the typed buffer rounds float32"
    python_values = "download and read return Python values of the dtype's kind (bool, int, float)"
    zero = {"float32": 0.0, "float64": 0.0, "int64": 0, "bool": False}
    for name in DTYPES:
        dtype = getattr(dd, name)
        buffer = device.allocate(5, dtype)
        check.that(
            isinstance(buffer, array.array) and buffer.typecode == dtype.typecode,
            f"allocate(5, dd.{name}): expected an array.array('{dtype.typecode}'), got "
            f"{type(buffer).__name__}; {typed}",
        )
        same(
            device.download(buffer),
            [zero[name]] * 5,
            f"download(allocate(5, dd.{name}))",
            "allocate returns n zeros; " + python_values,
        )
        same(len(device.allocate(0, dtype)), 0, f"len(allocate(0, dd.{name}))", "n may be 0")
        source = [1.7, -1.7, 0.0, 2, True, 0.1]
        want = torch.tensor(source, dtype=dc.torch_dtype(name)).tolist()
        buffer = device.upload(source, dtype)
        check.that(
            isinstance(buffer, array.array) and buffer.typecode == dtype.typecode,
            f"upload(values, dd.{name}): expected an array.array('{dtype.typecode}'), got "
            f"{type(buffer).__name__}; {typed}",
        )
        same(device.download(buffer), want, f"download(upload({source}, dd.{name}))", cast)
        same(
            [device.read(buffer, p) for p in range(6)],
            want,
            f"read at positions 0 to 5 after upload({source}, dd.{name})",
            python_values,
        )
        target = device.allocate(6, dtype)
        for position, value in enumerate(source):
            device.write(target, 5 - position, value)
        same(
            device.download(target),
            want[::-1],
            f"download after write of {source} at positions 5 down to 0 (dd.{name})",
            cast,
        )
    check.that(
        dd._find_device(None) is dd._find_device("python")
        and isinstance(dd._find_device(None), dd.PythonDevice),
        "the default device: expected the PythonDevice registered as 'python'",
    )


@case("Storage: device, dtype, size, buffer, and _version, from a size or from values")
def storage_fields(ctx):
    dd = ctx.solution
    device = dd._find_device("python")
    fields = "a Storage has the attributes device, dtype, size, buffer, and _version (0 when new)"
    zeros = dd.Storage(device, dd.int64, size=4)
    same(
        zeros.tolist(),
        [0, 0, 0, 0],
        "Storage(device, dd.int64, size=4).tolist()",
        "a storage made from a size holds zeros",
    )
    same(
        (zeros.size, zeros._version),
        (4, 0),
        "(size, _version) of Storage(device, dd.int64, size=4)",
        fields,
    )
    check.that(
        zeros.device is device and zeros.dtype is dd.int64,
        f"Storage(device, dd.int64, size=4): wrong device or dtype; {fields}",
    )
    filled = dd.Storage(device, dd.float32, values=[0.1, 2, True])
    want = torch.tensor([0.1, 2, True], dtype=torch.float32).tolist()
    same(
        filled.tolist(),
        want,
        "Storage(device, dd.float32, values=[0.1, 2, True]).tolist()",
        ROUNDED,
    )
    same(
        filled.size,
        3,
        "size of Storage(device, dd.float32, values=[0.1, 2, True])",
        "with values, size is len(values)",
    )
    same(
        device.download(filled.buffer),
        want,
        "device.download(storage.buffer)",
        "`buffer` is the buffer the device returned",
    )
    same(
        dd.Storage(device, dd.bool).size,
        0,
        "size of Storage(device, dd.bool)",
        "size defaults to 0",
    )
    both = dd.Storage(device, dd.int64, size=7, values=[1, 2, 3])
    same(
        (both.size, both.tolist()),
        (3, [1, 2, 3]),
        "(size, tolist()) of Storage(device, dd.int64, size=7, values=[1, 2, 3])",
        "with values, size is len(values), whatever `size` was passed",
    )
    d = dd.Tensor(filled, (3,))
    same(
        (d.stride(), d.storage_offset()),
        ((1,), 0),
        "(stride(), storage_offset()) of Tensor(storage, (3,))",
        "without strides a tensor is contiguous, and the offset defaults to 0",
    )
    check.that(
        d._storage is filled and d._base is None,
        "Tensor(storage, (3,)): `_storage` must be the storage it was given and `_base` None",
    )
    d = dd.Tensor(filled, [1, 3], [5, 1], 0)
    same(
        (d.shape, d.stride()),
        ((1, 3), (5, 1)),
        "(shape, stride()) of Tensor(storage, [1, 3], [5, 1], 0)",
        "shape and strides are stored as tuples",
    )
    # Nothing writes in this lesson, so the counter is moved by hand to see who reads it.
    other = dd.Tensor(filled, (2,), (1,), 1)
    filled._version = 5
    same(
        (d._version, other._version),
        (5, 5),
        "`_version` of two tensors over a storage whose `_version` is 5",
        "a tensor's `_version` is read from its storage, so every tensor over it reports the same",
    )


@case("_contiguous_strides and _scalar_dtype, which later lessons call by name")
def helpers(ctx):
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
    kinds = "a Python bool gives bool, an int gives int64, a float gives float32"
    for value, name in [
        (True, "bool"),
        (False, "bool"),
        (3, "int64"),
        (0, "int64"),
        (2.5, "float32"),
    ]:
        check.that(
            dd._scalar_dtype(value) is getattr(dd, name),
            f"_scalar_dtype({value!r}): expected dd.{name}, got {dd._scalar_dtype(value)!r}; {kinds}",
        )
    raises(
        TypeError,
        lambda: dd._scalar_dtype("3"),
        "_scalar_dtype('3')",
        "a value that is not a bool, an int, or a float raises TypeError",
    )


@case("on a device with opaque buffers: every read goes through the device")
def opaque_buffers(ctx):
    dd = ctx.solution
    device = dc.opaque_device(dd)
    rng = random.Random(ctx.seed)
    data = [[1.5, 2.0, -3.0], [4.0, 5.5, 6.0]]
    d, t = dc.pair(dd, data, device=device)
    dc.check_view(d, t, f"dd.tensor({data}, device=opaque)", dd=dd, rule=DEVICE_ONLY)
    check.that(
        d._storage.device is device,
        "dd.tensor(data, device=opaque): the storage must be on the device that was passed",
    )
    same(
        d._storage.tolist(),
        [1.5, 2.0, -3.0, 4.0, 5.5, 6.0],
        "Storage.tolist() on the opaque device",
        DEVICE_ONLY,
    )
    for trial in range(30):
        shape, strides, offset, size = random_layout(rng)
        name = DTYPES[trial % 4]
        d, t = dc.raw_pair(dd, dc.values(rng, size, name), shape, strides, offset, name, device)
        what = laid(shape, strides, offset)
        dc.check_view(d, t, f"tolist() of {what} on the opaque device", dd=dd, rule=DEVICE_ONLY)
        if d.numel() == 1:
            same(d.item(), t.item(), f"item() of {what} on the opaque device", DEVICE_ONLY)

"""Tests for dyad-from-nested-lists, a lesson of the chain `dyad`.

`dd.tensor(data)` is compared with `torch.tensor(data)` through `dyadcheck`: shape,
dtype, strides, offset, and every value with its Python type. The storage is read
directly as well, so that a wrong order of the cells cannot hide behind the strides.

Which case is written for which mutant:
    byte_strides                                    from_nesting
    float_default_float64, dtype_from_last_value    dtypes
    ragged_accepted                                 ragged_nesting
    device_ignored                                  opaque_buffers
"""

# ruff: noqa: B023
# The lambdas below close over loop variables on purpose: `dc.check_raises` calls each
# at once, before the loop moves on.

import math
import random

import torch

from learnai.judge import case, check
from learnai.kit import dyadcheck as dc

ELEMENTS = (
    "strides are counted in elements, not bytes: a contiguous (2, 3) tensor has strides (3, 1)"
)
ROW_MAJOR = "dd.tensor stores the elements in row-major order: the last index moves fastest"
ROUNDED = "a float32 element is rounded to float32 when it is stored"
INFER = "without dtype: all bools give bool, bools and ints give int64, any float gives float32"
CAST = "with dtype, each value is cast: to int64 by truncating toward zero, to bool by `!= 0`"
DEVICE_ONLY = (
    "only the device looks inside a buffer: dd.tensor hands the flat values to a Storage on "
    "the device that was passed"
)

DTYPES = ("float32", "float64", "int64", "bool")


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


def owns(dd, d, flat, what):
    """`d` is a new tensor over a storage of exactly `flat`, in that order."""
    same(d._storage.tolist(), flat, f"storage of {what}", ROW_MAJOR)
    same(d._storage.size, len(flat), f"storage size of {what}", "one cell per element")
    check.that(d._base is None, f"`_base` of {what}: expected None; a new tensor owns its storage")
    check.that(
        type(d.shape) is tuple and type(d.stride()) is tuple,
        f"{what}: `shape` and `stride()` must be tuples, got {type(d.shape).__name__} and "
        f"{type(d.stride()).__name__}",
    )


@case("dd.tensor: shape from the nesting, row-major storage, contiguous strides", public=True)
def from_nesting(ctx):
    dd = ctx.solution
    for shape in [(2, 3), (4,), (), (3, 1, 2), (1, 4, 3), (2, 3, 1)]:
        flat = [float(v) for v in range(10, 10 + math.prod(shape))]
        data = dc.nest(flat, shape)
        d, t = dc.pair(dd, data)
        what = f"dd.tensor({data})"
        dc.check_view(d, t, what, dd=dd, rule=ELEMENTS)
        owns(dd, d, flat, what)
        same(
            d._storage._version,
            0,
            f"`_version` of the storage of {what}",
            "a new storage starts at version 0",
        )
    d, t = dc.pair(dd, ((1.0, 2.0), (3.0, 4.0)))
    dc.check_view(d, t, "dd.tensor of nested tuples", dd=dd, rule=ELEMENTS)
    d, t = dc.pair(dd, [(1.0, 2.0), [3.0, 4.0]])
    dc.check_view(d, t, "dd.tensor of a list that holds a tuple and a list", dd=dd, rule=ELEMENTS)
    first, second = dd.tensor([1.0, 2.0]), dd.tensor([1.0, 2.0])
    check.that(
        first._storage is not second._storage,
        "two calls of dd.tensor([1.0, 2.0]): expected two storages; every call makes a new one",
    )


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
    for data in [
        [True, False], [True, 2], [2, True], [1, 2, 3], [1, 2.5, True], [2.5, 1, True],
        [[2, True], [False, 3]], [True, 0.5], 3, 2.5, True, [[1.5], [2]],
    ]:  # fmt: skip
        d, t = dd.tensor(data), torch.tensor(data)
        dc.check_view(d, t, f"dd.tensor({data})", dd=dd, rule=INFER)
    data = [[1.7, -1.7, 0.0], [2, True, 0.1]]
    for name in DTYPES:
        d, t = dc.pair(dd, data, name)
        dc.check_view(d, t, f"dd.tensor({data}, dtype=dd.{name})", dd=dd, rule=CAST)
    same(dd.tensor([0.1]).item(), torch.tensor([0.1]).item(), "dd.tensor([0.1]).item()", ROUNDED)
    same(
        dd.tensor([0.1], dtype=dd.float64).item(),
        0.1,
        "float64 dd.tensor([0.1]).item()",
        "a float64 element is stored as it is",
    )
    same(dd.tensor([]).dtype, dd.float32, "dtype of dd.tensor([])", "an empty list gives float32")
    same(
        dd.tensor([[], []]).dtype,
        dd.float32,
        "dtype of dd.tensor([[], []])",
        "no values at all give float32",
    )
    same(
        dd.tensor([], dtype=dd.int64).dtype,
        dd.int64,
        "dtype of dd.tensor([], dtype=dd.int64)",
        "a given dtype is used, also when there are no values",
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
        [[1, 2], []],
        [[[1, 2]], [[3], [4]]],
    ]:
        dc.check_raises(
            lambda: dd.tensor(data), lambda: torch.tensor(data), f"dd.tensor({data})", rule
        )


@case("_scalar_dtype, which later lessons call by name", public=True)
def scalar_dtype(ctx):
    dd = ctx.solution
    kinds = "a Python bool gives bool, an int gives int64, a float gives float32"
    for value, name in [
        (True, "bool"),
        (False, "bool"),
        (3, "int64"),
        (0, "int64"),
        (2.5, "float32"),
        (0.0, "float32"),
    ]:
        check.that(
            dd._scalar_dtype(value) is getattr(dd, name),
            f"_scalar_dtype({value!r}): expected dd.{name}, got {dd._scalar_dtype(value)!r}; {kinds}",
        )
    for value in ("3", None, [1]):
        raises(
            TypeError,
            lambda: dd._scalar_dtype(value),
            f"_scalar_dtype({value!r})",
            "a value that is not a bool, an int, or a float raises TypeError",
        )


@case("empty lists, deep nesting, and one-element nesting")
def empty_and_edges(ctx):
    dd = ctx.solution
    empty = "an empty list is an axis of size 0, and the contiguous strides count that size as 1"
    for data in [[], [[], []], [[[]]], [[], [], []], [[[1, 2, 3]]], [[[[5]]]], [7]]:
        d, t = dd.tensor(data), torch.tensor(data)
        dc.check_view(d, t, f"dd.tensor({data})", dd=dd, rule=empty)
        same(
            d._storage.size, t.numel(), f"storage size of dd.tensor({data})", "one cell per element"
        )


@case("random nesting in every dtype matches PyTorch, with and without dtype")
def random_nesting(ctx):
    dd = ctx.solution
    rng = random.Random(ctx.seed)
    for trial in range(60):
        shape = rng.sample([1, 2, 3, 4], rng.randint(0, 3))
        if trial % 10 == 9:
            shape[rng.randrange(len(shape) + 1) :] = [0]
        flat = [
            value
            for n in range(math.prod(shape))
            for value in dc.values(rng, 1, DTYPES[rng.randrange(4)])
        ]
        data = dc.nest(flat, shape) if shape else flat[0]
        what = f"dd.tensor({data})"
        d, t = dd.tensor(data), torch.tensor(data)
        dc.check_view(d, t, what, dd=dd, rule=INFER)
        owns(dd, d, t.flatten().tolist(), what)
        name = DTYPES[trial % 4]
        d, t = dc.pair(dd, data, name)
        dc.check_view(d, t, f"dd.tensor({data}, dtype=dd.{name})", dd=dd, rule=CAST)


@case("on a named device and on a device with opaque buffers")
def opaque_buffers(ctx):
    dd = ctx.solution
    device = dc.opaque_device(dd)
    data = [[1.5, 2.0, -3.0], [4.0, 5.5, 6.0]]
    d, t = dc.pair(dd, data, device=device)
    check.that(
        d._storage.device is device,
        "dd.tensor(data, device=opaque): the storage must be on the device that was passed; "
        "`device` goes through _find_device",
    )
    dc.check_view(d, t, f"dd.tensor({data}, device=opaque)", dd=dd, rule=DEVICE_ONLY)
    same(
        d._storage.tolist(),
        [1.5, 2.0, -3.0, 4.0, 5.5, 6.0],
        "Storage.tolist() on the opaque device",
        DEVICE_ONLY,
    )
    for name in DTYPES:
        d, t = dc.pair(dd, [[1.7, 0.0], [True, -2]], name, device)
        dc.check_view(
            d, t, f"dd.tensor(..., dtype=dd.{name}, device=opaque)", dd=dd, rule=DEVICE_ONLY
        )
    python = dd._find_device("python")
    for spec in ("python", None, python):
        d = dd.tensor([1, 2], device=spec)
        check.that(
            d._storage.device is python,
            f"dd.tensor([1, 2], device={spec!r}): expected the storage on the device registered "
            "as 'python'; `device` goes through _find_device",
        )

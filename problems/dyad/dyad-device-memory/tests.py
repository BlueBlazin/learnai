"""Tests for dyad-device-memory, a lesson of the chain `dyad`.

The python device is called directly on small flat lists and compared with what PyTorch
stores for the same values in the same dtype. `Storage` is checked on its five
attributes, and once on a device whose buffers cannot be indexed.

Which case is written for which mutant:
    float32_in_double_buffer     typed_buffers
    int_cast_rounds              casts
    write_without_cast           casts
    bool_read_as_int             python_values
    storage_size_from_argument   storage_fields
    empty_values_ignored         storage_fields
    storage_indexes_buffer       opaque_storage
"""

import array
import random

import torch

from learnai.judge import case, check
from learnai.kit import dyadcheck as dc

TYPED = "a buffer of the python device is an array.array with the typecode of its dtype"
CAST = (
    "upload and write cast each value with dtype.python_type: to int64 by truncating toward "
    "zero, to bool by `!= 0`"
)
ROUNDED = "a float32 element is rounded to float32 when it is stored, so the buffer must be typed"
PYTHON_VALUES = (
    "download and read return a Python bool from a bool buffer, an int from an int64 buffer, "
    "and a float from a float buffer"
)
FIELDS = "a Storage has the attributes device, dtype, size, buffer, and _version (0 when new)"
DEVICE_ONLY = "only the device looks inside a buffer: Storage.tolist asks device.download"

DTYPES = dc.DTYPES
ZERO = {"float32": 0.0, "float64": 0.0, "int64": 0, "bool": False}
SOURCE = [1.7, -1.7, 0.0, 2, True, 0.1]


def same(got, want, what, rule):
    """Exact equality of plain Python values, bools and ints kept apart."""
    ok = got == want and repr(got) == repr(want)
    check.that(ok, f"{what}: expected {want!r}, got {got!r}; {rule}")


def ran(call, what, rule):
    """The result of `call()`. An error other than a stub's is reported with the rule."""
    try:
        return call()
    except NotImplementedError:
        raise
    except Exception as error:  # noqa: BLE001
        check.that(
            False,
            f"{what}: raised {type(error).__name__}; {rule}",
            f"{type(error).__name__}: {error}",
        )


def stored(values, name):
    """What PyTorch holds after storing `values` in dtype `name`, as Python values."""
    return torch.tensor(values, dtype=dc.torch_dtype(name)).tolist()


def is_typed(buffer, dtype):
    return isinstance(buffer, array.array) and buffer.typecode == dtype.typecode


@case("the statement's example: upload, read, write, and download on one device", public=True)
def worked_example(ctx):
    dd = ctx.solution
    device = dd._find_device("python")
    check.that(
        isinstance(device, dd.PythonDevice) and dd._find_device(None) is device,
        "the default device: expected the PythonDevice registered as 'python'",
    )
    values = [0.1, 1.7, -1.7, True]
    what = f"upload({values}, dd.int64)"
    buffer = ran(lambda: device.upload(values, dd.int64), what, CAST)
    same(device.download(buffer), [0, 1, -1, 1], f"download after {what}", CAST)
    what = f"upload({values}, dd.bool)"
    buffer = ran(lambda: device.upload(values, dd.bool), what, CAST)
    same(
        device.download(buffer),
        [True, True, True, True],
        f"download after {what}",
        "a bool buffer stores `value != 0` and reads back as Python bools",
    )
    buffer = device.upload(values, dd.float32)
    same(
        device.read(buffer, 0),
        0.10000000149011612,
        f"read(buffer, 0) after upload({values}, dd.float32)",
        ROUNDED,
    )
    same(device.read(buffer, 3), 1.0, "read(buffer, 3) of that float32 buffer", PYTHON_VALUES)
    storage = dd.Storage(device, dd.float32, size=3)
    ran(
        lambda: device.write(storage.buffer, 1, 2.5),
        "write(storage.buffer, 1, 2.5) on a float32 storage of 3 zeros",
        CAST,
    )
    same(
        storage.tolist(),
        [0.0, 2.5, 0.0],
        "Storage.tolist() after write(storage.buffer, 1, 2.5) on 3 zeros",
        "write stores one element at `position` and leaves the others alone",
    )


@case("allocate and upload return typed buffers; allocate gives n zeros", public=True)
def typed_buffers(ctx):
    dd = ctx.solution
    device = dd.PythonDevice()
    for name in DTYPES:
        dtype = getattr(dd, name)
        buffer = device.allocate(5, dtype)
        check.that(
            is_typed(buffer, dtype),
            f"allocate(5, dd.{name}): expected an array.array('{dtype.typecode}'), got "
            f"{type(buffer).__name__}"
            f"{'(' + repr(buffer.typecode) + ')' if isinstance(buffer, array.array) else ''}; "
            f"{TYPED}",
        )
        same(
            device.download(buffer),
            [ZERO[name]] * 5,
            f"download(allocate(5, dd.{name}))",
            "allocate returns n zeros; " + PYTHON_VALUES,
        )
        empty = device.allocate(0, dtype)
        same(device.download(empty), [], f"download(allocate(0, dd.{name}))", "n may be 0")
        buffer = ran(lambda: device.upload(SOURCE, dtype), f"upload({SOURCE}, dd.{name})", CAST)  # noqa: B023
        check.that(
            is_typed(buffer, dtype),
            f"upload(values, dd.{name}): expected an array.array('{dtype.typecode}'), got "
            f"{type(buffer).__name__}"
            f"{'(' + repr(buffer.typecode) + ')' if isinstance(buffer, array.array) else ''}; "
            f"{TYPED}",
        )
        same(
            device.download(device.upload([], dtype)), [], f"download(upload([], dd.{name}))", TYPED
        )
    first, second = device.allocate(2, dd.int64), device.allocate(2, dd.int64)
    device.write(first, 0, 7)
    same(
        device.download(second),
        [0, 0],
        "download of a second allocate(2, dd.int64) after a write to the first",
        "every allocate returns a new buffer",
    )


@case(
    "upload and write cast: truncation to int64, nonzero to bool, rounding to float32", public=True
)
def casts(ctx):
    dd = ctx.solution
    device = dd.PythonDevice()
    for name in DTYPES:
        dtype = getattr(dd, name)
        rule = ROUNDED if name == "float32" else CAST
        want = stored(SOURCE, name)
        what = f"upload({SOURCE}, dd.{name})"
        buffer = ran(lambda: device.upload(SOURCE, dtype), what, rule)  # noqa: B023
        same(device.download(buffer), want, f"download after {what}", rule)
        target = device.allocate(6, dtype)
        for position, value in enumerate(SOURCE):
            ran(
                lambda: device.write(target, 5 - position, value),  # noqa: B023
                f"write(buffer, {5 - position}, {value!r}) on a dd.{name} buffer",
                "write casts the value the way upload does; " + rule,
            )
        same(
            device.download(target),
            want[::-1],
            f"download after write of {SOURCE} at positions 5 down to 0 (dd.{name})",
            "write casts the value the way upload does; " + rule,
        )
    same(
        device.download(device.upload([0.1], dd.float64)),
        [0.1],
        "download(upload([0.1], dd.float64))",
        "a float64 element is stored as it is",
    )


@case("download and read return Python bools, ints, and floats", public=True)
def python_values(ctx):
    dd = ctx.solution
    device = dd.PythonDevice()
    for name in DTYPES:
        dtype = getattr(dd, name)
        want = stored(SOURCE, name)
        buffer = device.upload(SOURCE, dtype)
        same(
            [device.read(buffer, p) for p in range(6)],
            want,
            f"read at positions 0 to 5 after upload({SOURCE}, dd.{name})",
            PYTHON_VALUES,
        )
        same(
            device.download(buffer),
            want,
            f"download after upload({SOURCE}, dd.{name})",
            PYTHON_VALUES,
        )
    flags = device.allocate(2, dd.bool)
    device.write(flags, 1, 3)
    same(
        (device.read(flags, 0), device.read(flags, 1)),
        (False, True),
        "read at positions 0 and 1 of a bool buffer after write(buffer, 1, 3)",
        PYTHON_VALUES,
    )


@case("Storage: device, dtype, size, buffer, and _version, from a size or from values", public=True)
def storage_fields(ctx):
    dd = ctx.solution
    device = dd._find_device("python")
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
        FIELDS,
    )
    check.that(
        zeros.device is device and zeros.dtype is dd.int64,
        f"Storage(device, dd.int64, size=4): wrong device or dtype; {FIELDS}",
    )
    filled = dd.Storage(device, dd.float32, values=[0.1, 2, True])
    want = stored([0.1, 2, True], "float32")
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
        dd.Storage(device, dd.float64).size,
        0,
        "size of Storage(device, dd.float64)",
        "size defaults to 0",
    )
    both = dd.Storage(device, dd.int64, size=7, values=[1, 2, 3])
    same(
        (both.size, both.tolist()),
        (3, [1, 2, 3]),
        "(size, tolist()) of Storage(device, dd.int64, size=7, values=[1, 2, 3])",
        "with values, size is len(values), whatever `size` was passed",
    )
    none = dd.Storage(device, dd.int64, values=[])
    same(
        (none.size, none.tolist()),
        (0, []),
        "(size, tolist()) of Storage(device, dd.int64, values=[])",
        "an empty list of values is still values: the storage has 0 cells",
    )
    none = dd.Storage(device, dd.int64, size=3, values=[])
    same(
        (none.size, none.tolist()),
        (0, []),
        "(size, tolist()) of Storage(device, dd.int64, size=3, values=[])",
        "an empty list of values is still values: the storage has 0 cells, whatever `size` "
        "was passed (test `values is None`, not the truth of `values`)",
    )


@case("random values in every dtype survive upload, write, read, and download as in PyTorch")
def random_round_trips(ctx):
    dd = ctx.solution
    device = dd.PythonDevice()
    rng = random.Random(ctx.seed)
    for trial in range(40):
        name = DTYPES[trial % 4]
        dtype = getattr(dd, name)
        n = rng.randint(1, 9)
        # Values of another kind than the dtype, so that the cast has work to do.
        values = dc.values(rng, n, DTYPES[rng.randrange(4)])
        want = stored(values, name)
        what = f"upload({values}, dd.{name})"
        buffer = ran(lambda: device.upload(values, dtype), what, CAST)  # noqa: B023
        same(device.download(buffer), want, f"download after {what}", CAST)
        position, value = rng.randrange(n), dc.values(rng, 1, "float32")[0]
        want[position] = stored([value], name)[0]
        what = f"write(buffer, {position}, {value!r}) on a dd.{name} buffer"
        ran(lambda: device.write(buffer, position, value), what, CAST)  # noqa: B023
        same(device.read(buffer, position), want[position], f"read after {what}", CAST)
        same(device.download(buffer), want, f"download after {what}", CAST)


@case("Storage on a device with opaque buffers: every read goes through the device")
def opaque_storage(ctx):
    dd = ctx.solution
    device = dc.opaque_device(dd)
    for name in DTYPES:
        dtype = getattr(dd, name)
        what = f"Storage(opaque, dd.{name}, values={SOURCE})"
        storage = ran(lambda: dd.Storage(device, dtype, values=SOURCE), what, DEVICE_ONLY)  # noqa: B023
        got = ran(storage.tolist, f"{what}.tolist()", DEVICE_ONLY)
        same(got, stored(SOURCE, name), f"{what}.tolist()", DEVICE_ONLY)
        same(storage.size, 6, f"size of {what}", "with values, size is len(values)")
        check.that(storage.device is device, f"{what}: `device` must be the device that was passed")
        what = f"Storage(opaque, dd.{name}, size=3)"
        zeros = ran(lambda: dd.Storage(device, dtype, size=3), what, DEVICE_ONLY)  # noqa: B023
        same(
            ran(zeros.tolist, f"{what}.tolist()", DEVICE_ONLY),
            [ZERO[name]] * 3,
            f"{what}.tolist()",
            DEVICE_ONLY,
        )

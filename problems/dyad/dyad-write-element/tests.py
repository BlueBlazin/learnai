"""Tests for dyad-write-element, a lesson of the chain `dyad`.

A write of one element is made in both libraries, through the base or through a view,
and the base and every view are then compared with PyTorch, with the version counter.
Indices hold integers and slices only: `None` and `...` belong to the next lesson.

Which case is written for which mutant:
    write_ignores_own_offset                 worked_example, shared_cells
    version_not_raised, version_per_tensor   worked_example, version_counter
    writes_first_cell_of_view                later_paths
    write_indexes_buffer                     casts (the cast), opaque_buffers (the device)
"""

# ruff: noqa: B023
# The lambdas below close over loop variables on purpose: `dc.check_raises` calls each
# at once, before the loop moves on.

import random

import torch

from learnai.judge import case, check
from learnai.kit import dyadcheck as dc

WRITE = (
    "x[index] = number writes the storage cell at the offset of the 0-d view x[index], "
    "through the device"
)
SHARED = (
    "a write through any tensor changes the one storage, so the base and every other view "
    "of it read the new value"
)
COUNTED = (
    "every write raises the storage's `_version` by 1, and every tensor over that storage "
    "reports the storage's count"
)
CAST = "the device casts the value to the dtype of the tensor: 2.7 written to int64 is 2"
REFUSED = (
    "an index that x[index] refuses raises the same error in x[index] = value, with nothing "
    "written and `_version` unchanged"
)
LATER = (
    "a write that a later lesson handles raises NotImplementedError with nothing written "
    "until that lesson is done, and then gives the result PyTorch gives"
)


def text(index):
    """An index as a learner writes it: `1, ::2, -1`."""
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


def versions(what, expected, *tensors):
    got = tuple(x._version for x in tensors)
    want = (expected,) * len(tensors)
    check.that(got == want, f"`_version` of {what}: expected {want}, got {got}; {COUNTED}")


def put(d, t, index, value, what, rule):
    """`x[index] = value` in both libraries. An error from dyad is reported with the rule."""
    try:
        d[index] = value
    except NotImplementedError:
        raise
    except Exception as error:  # noqa: BLE001
        check.that(
            False,
            f"{what}: raised {type(error).__name__}; {rule}",
            f"{type(error).__name__}: {error}",
        )
    t[index] = value


def later_write(d, t, index, value, what, lesson, index_t=None, value_t=None):
    """`x[index] = value` on a path that `lesson` writes.

    Earlier lessons are rerun on the files of later ones, so two outcomes are right:
    NotImplementedError with nothing written, or the result PyTorch gives.
    """
    before = (d.tolist(), d._storage._version)
    try:
        d[index] = value
    except NotImplementedError:
        after = (d.tolist(), d._storage._version)
        check.that(
            after == before,
            f"{what}: raised NotImplementedError after it had written; {LATER}",
            f"values and `_version` before\n  {before}\nafter\n  {after}\n",
        )
        return
    except Exception as error:  # noqa: BLE001
        check.that(
            False,
            f"{what}: expected NotImplementedError until lesson {lesson} is written, got "
            f"{type(error).__name__}; {LATER}",
            f"{type(error).__name__}: {error}",
        )
    t[index if index_t is None else index_t] = value if value_t is None else value_t
    dc.check_view(d, t, what, rule=LATER)


def counting(dd):
    """`x` of the statement: shape (2, 3, 4), int64, element = its storage position."""
    return dc.pair(dd, dc.nest(list(range(24)), (2, 3, 4)), "int64")


@case("the statement's example: v[1, -1] = 99 is seen through x and through w", public=True)
def worked_example(ctx):
    dd = ctx.solution
    d, t = counting(dd)
    versions("x = dd.tensor(...) before any write", 0, d)
    v_d, v_t = d[1, ::2, 1:], t[1, ::2, 1:]
    w_d, w_t = d[:, 2], t[:, 2]
    v_d[1, -1] = 99
    v_t[1, -1] = 99
    got = d._storage.tolist()
    want = [*range(23), 99]
    check.that(
        got == want,
        "the storage after v = x[1, ::2, 1:]; v[1, -1] = 99: expected cell 23 to hold 99 and "
        f"no other cell to change, got {got}; element (1, 2) of v is the cell at "
        "13 + 1 * 8 + 2 * 1 = 23",
    )
    dc.check_view(d, t, "x after v = x[1, ::2, 1:]; v[1, -1] = 99", rule=SHARED)
    got = d[1, 2, 3].item()
    check.that(got == 99, f"x[1, 2, 3].item() after v[1, -1] = 99: expected 99, got {got}; {SHARED}")
    dc.check_view(w_d, w_t, "w = x[:, 2], made before v[1, -1] = 99", root=(d, t), rule=SHARED)
    versions("x, v, and w after one write through v", 1, d, v_d, w_d)
    put(d, t, (0, 0, 0), 2.7, "x[0, 0, 0] = 2.7 on an int64 tensor", CAST)
    dc.check_view(d, t, "x after x[0, 0, 0] = 2.7 on an int64 tensor", rule=CAST)
    versions("x, v, and w after a second write, through x", 2, d, v_d, w_d)


@case("a write through one view is seen through the base and through other views", public=True)
def shared_cells(ctx):
    dd = ctx.solution
    d, t = dc.pair(dd, [[1, 2, 3], [4, 5, 6]], "int64")
    row_d, row_t = d[1], t[1]
    col_d, col_t = d[:, 2], t[:, 2]
    row_d[2] = 0
    row_t[2] = 0
    dc.check_view(d, t, "x after row = x[1]; row[2] = 0", rule=SHARED)
    dc.check_view(col_d, col_t, "col = x[:, 2], made before row[2] = 0", root=(d, t), rule=SHARED)
    dc.check_view(row_d, row_t, "row = x[1] after row[2] = 0", root=(d, t), rule=WRITE)
    dc.check_view(d[:, 1:], t[:, 1:], "x[:, 1:], made after row[2] = 0", root=(d, t), rule=SHARED)
    versions("x, row, and col after row[2] = 0", 1, d, row_d, col_d)
    # A view of a view writes at its own offset, and the write is seen from every level.
    big_d, big_t = dc.pair(dd, dc.nest([float(p) for p in range(24)], (2, 3, 4)))
    mid_d, mid_t = big_d[1, ::2], big_t[1, ::2]
    low_d, low_t = mid_d[1, 1:], mid_t[1, 1:]
    low_d[-1] = 7.5
    low_t[-1] = 7.5
    mid_d[0, 0] = -7.5
    mid_t[0, 0] = -7.5
    big_d[0, 2, 1] = 0.5
    big_t[0, 2, 1] = 0.5
    after = "after low[-1] = 7.5, mid[0, 0] = -7.5, x[0, 2, 1] = 0.5"
    dc.check_view(big_d, big_t, f"x {after}", rule=SHARED)
    dc.check_view(mid_d, mid_t, f"mid = x[1, ::2] {after}", root=(big_d, big_t), rule=SHARED)
    dc.check_view(low_d, low_t, f"low = mid[1, 1:] {after}", root=(big_d, big_t), rule=SHARED)
    versions(f"x, mid, low, and x[0] {after}", 3, big_d, mid_d, low_d, big_d[0])


@case("`_version` is the storage's count: every tensor over the storage reports it", public=True)
def version_counter(ctx):
    dd = ctx.solution
    d, t = dc.pair(dd, [10.0, 20.0, 30.0, 40.0])
    view = d[1:]
    versions("a new tensor and a view of it", 0, d, view)
    for step, (target, index, value) in enumerate([(d, 0, 1.5), (view, 0, 2.5), (view, -1, 3.5)]):
        target[index] = value
        (t if target is d else t[1:])[index] = value
        versions(f"x, v = x[1:], and x[::2] after {step + 1} of 3 writes", step + 1, d, view, d[::2])
    check.that(
        d._storage._version == 3,
        f"`_version` of the storage after 3 writes: expected 3, got {d._storage._version}; "
        "the count is kept on the storage, where every view finds it",
    )
    check.that(
        d._version == t._version,
        f"`_version` after 3 writes: PyTorch reports {t._version}, got {d._version}; {COUNTED}",
    )
    dc.check_view(d, t, "x after three writes through x and v = x[1:]", rule=SHARED)
    other, _ = dc.pair(dd, [1.0, 2.0])
    versions("another tensor with a storage of its own", 0, other)
    # The count is read, not kept: moved by hand on the storage, every tensor follows.
    raw = dd.Storage(dd._find_device("python"), dd.int64, values=list(range(30)))
    first, second = dd.Tensor(raw, (2, 3, 4)), dd.Tensor(raw, (2,), (1,), 1)
    raw._version = 5
    versions("two tensors over a storage whose `_version` was set to 5", 5, first, second)


@case("the value is cast by the device: floats into int64, numbers into bool", public=True)
def casts(ctx):
    dd = ctx.solution
    ints_d, ints_t = dc.pair(dd, [10, 20, 30], "int64")
    for index, value in [(0, 2.7), (-1, -2.7), (1, True)]:
        put(ints_d, ints_t, index, value, f"x[{index}] = {value!r} on an int64 tensor", CAST)
    dc.check_view(ints_d, ints_t, "x after x[0] = 2.7, x[-1] = -2.7, x[1] = True (int64)", rule=CAST)
    flags_d, flags_t = dc.pair(dd, [False, False, True], "bool")
    for index, value in [(0, 0.1), (2, 0), (1, 5)]:
        put(flags_d, flags_t, index, value, f"x[{index}] = {value!r} on a bool tensor", CAST)
    dc.check_view(flags_d, flags_t, "x after x[0] = 0.1, x[2] = 0, x[1] = 5 (bool)", rule=CAST)
    small_d, small_t = dc.pair(dd, [[0.0, 0.0]])
    small_d[0, 1] = 0.1
    small_t[0, 1] = 0.1
    small_d[0, 0] = 3
    small_t[0, 0] = 3
    rounded = "a float32 cell holds the nearest float32, and an int is stored as a float"
    dc.check_view(small_d, small_t, "x after x[0, 1] = 0.1 and x[0, 0] = 3 (float32)", rule=rounded)
    zero_d, zero_t = dc.pair(dd, 5.0)
    zero_d[()] = 6.5
    zero_t[()] = 6.5
    dc.check_view(zero_d, zero_t, "x after x[()] = 6.5 on a 0-d tensor", rule=WRITE)
    versions("a 0-d tensor after x[()] = 6.5", 1, zero_d)


@case("a refused write changes nothing: IndexError, same values, same `_version`", public=True)
def refused_writes(ctx):
    dd = ctx.solution
    d, t = dc.pair(dd, dc.nest([float(p) for p in range(6)], (2, 3)))
    d[1, 1], t[1, 1] = 9.0, 9.0
    for index in [(2, 0), (0, 3), (-3, 0), (0, -4), (0, 0, 0), (1.5, 0)]:
        dc.check_raises(
            lambda: d.__setitem__(index, 1.0),
            lambda: t.__setitem__(index, 1.0),
            f"x[{text(index)}] = 1.0 on shape (2, 3)",
            REFUSED,
        )
    check.that(
        d._version == 1,
        f"`_version` of x after one write and six refused ones: expected 1, got {d._version}; "
        f"{REFUSED}",
    )
    dc.check_view(d, t, "x after the refused writes", rule=REFUSED)


@case("writes of later lessons: NotImplementedError with nothing written, or PyTorch's result")
def later_paths(ctx):
    dd = ctx.solution
    d, t = dc.pair(dd, dc.nest([float(p) for p in range(6)], (2, 3)))
    fill, copy, put, axes = "dyad-inplace", "dyad-inplace", "dyad-index-put", "dyad-index-newaxis"
    for index, what in [
        (0, "x[0] = 7.5 on shape (2, 3)"),
        ((slice(None), 1), "x[:, 1] = 7.5 on shape (2, 3)"),
        ((0, slice(1, None)), "x[0, 1:] = 7.5 on shape (2, 3)"),
        ((), "x[()] = 7.5 on shape (2, 3)"),
    ]:
        later_write(d, t, index, 7.5, what, fill)
    one_d, one_t = dc.pair(dd, [4.0])
    later_write(one_d, one_t, slice(None, 1), 1.0, "x[:1] = 1.0 on a vector of length 1", fill)
    later_write(
        d, t, (0, 0), dd.tensor(1.5), "x[0, 0] = dd.tensor(1.5)", copy, value_t=torch.tensor(1.5)
    )
    later_write(
        d,
        t,
        0,
        dd.tensor([1.0, 2.0, 3.0]),
        "x[0] = dd.tensor([1.0, 2.0, 3.0])",
        copy,
        value_t=torch.tensor([1.0, 2.0, 3.0]),
    )
    later_write(d, t, [0], 2.5, "x[[0]] = 2.5", put)
    later_write(
        d,
        t,
        (0, dd.tensor([0, 1])),
        3.5,
        "x[0, dd.tensor([0, 1])] = 3.5",
        put,
        index_t=(0, torch.tensor([0, 1])),
    )
    later_write(d, t, (1, Ellipsis, -1), 4.5, "x[1, ..., -1] = 4.5 on shape (2, 3)", axes)
    later_write(d, t, Ellipsis, 5.5, "x[...] = 5.5 on shape (2, 3)", axes)
    later_write(d, t, (None, 1), 6.5, "x[None, 1] = 6.5 on shape (2, 3)", axes)
    # The one path of this lesson still writes.
    d[1, -1], t[1, -1] = 9.5, 9.5
    dc.check_view(d, t, "x after x[1, -1] = 9.5", rule=WRITE)


@case("writes into tensors that were built with unusual strides and offsets")
def strided_bases(ctx):
    dd = ctx.solution
    rng = random.Random(ctx.seed)
    rule = "the cell written is offset + sum(i_d * strides[d]), with the tensor's own record"
    for trial in range(80):
        shape = rng.sample([1, 2, 3, 4], rng.randint(0, 3))
        strides = [rng.randint(0, 5) for _ in shape]
        offset = rng.randint(0, 5)
        reach = offset + sum((n - 1) * s for n, s in zip(shape, strides, strict=True))
        name = dc.DTYPES[trial % 4]
        flat = dc.values(rng, reach + rng.randint(1, 3), name)
        d, t = dc.raw_pair(dd, flat, shape, strides, offset, name)
        what = f"x (shape {tuple(shape)}, strides {tuple(strides)}, offset {offset})"
        for step in range(2):
            where = tuple(rng.randint(-n, n - 1) for n in shape)
            value = dc.values(rng, 1, "float32")[0]
            put(d, t, where, value, f"x[{text(where)}] = {value!r} on {what}", CAST)
            dc.check_view(d, t, f"{what} after x[{text(where)}] = {value!r}", rule=rule)
            versions(f"{what} after {step + 1} writes", step + 1, d)
        whole = torch.tensor(d._storage.tolist(), dtype=t.dtype)
        cells = t.as_strided((len(flat),), (1,), 0)
        check.that(
            torch.equal(whole, cells),
            f"the storage of {what} after two writes: a cell changed that the writes did not "
            f"name; {rule}",
            f"storage  {d._storage.tolist()}\nexpected {cells.tolist()}\n",
        )


@case("on a device with opaque buffers: the write goes through device.write")
def opaque_buffers(ctx):
    dd = ctx.solution
    device = dc.opaque_device(dd)
    rng = random.Random(ctx.seed)
    wrote = "only the device looks inside a buffer: a write of one element is device.write"
    for name in dc.DTYPES:
        d, t = dc.random_pair(dd, rng, (2, 3, 4), name, device)
        view_d, view_t = d[1, ::2], t[1, ::2]
        value = dc.values(rng, 1, "float32")[0]
        what = f"x[1, ::2][1, -1] = {value!r} on the opaque device ({name})"
        put(view_d, view_t, (1, -1), value, what, wrote)
        dc.check_view(d, t, f"x after x[1, ::2][1, -1] = {value!r} on the opaque device", rule=wrote)
        versions("x and the view after one write on the opaque device", 1, d, view_d)


REFUSED = (
    "x[index] = value calls the given _check_number(value, self.dtype, unpack=True) before it "
    "writes: a nan, an infinity, or a float out of range into int64 and a finite float "
    "beyond float32 into float32 raise RuntimeError, an int outside int64 raises ValueError, "
    "and a value that is not a number raises TypeError; nothing is written"
)


@case("numbers that PyTorch refuses to store: nan into int64, 1e40 into float32, a string")
def refused_numbers(ctx):
    dd = ctx.solution
    nan, inf = float("nan"), float("inf")
    table = [
        ("int64", [nan, inf, -inf, 1e30, -1e19, 2**63, -(2**63) - 1, "a", None]),
        ("float32", [1e40, -1e39, 2**64, "a"]),
        ("float64", [2**63, None]),
        ("bool", [2**63, "a"]),
    ]
    for dtype, values in table:
        for value in values:
            d, t = dc.pair(dd, [[1, 0, 1], [0, 1, 1]], dtype)
            before = d.tolist()
            what = f"x[1, 2] = {value!r} on a tensor of dtype {dtype}"

            def assign(x, value=value):
                x[1, 2] = value

            dc.check_raises(lambda: assign(d), lambda: assign(t), what, REFUSED)
            check.that(
                d.tolist() == before and d._storage._version == 0,
                f"x after the refused {what}: expected the same values and `_version` 0; {REFUSED}",
            )
    # What is stored: the cast of the device decides, as before.
    for dtype, values in [("int64", [2.7, -2.7, True, 2**63 - 1]), ("float32", [nan, inf, -inf, 3.0e38, 2**62]), ("bool", [nan, 0.0, -3])]:
        for value in values:
            d, t = dc.pair(dd, [[1, 0, 1], [0, 1, 1]], dtype)
            d[0, 1] = value
            t[0, 1] = value
            dc.check(d, t, f"x after x[0, 1] = {value!r} on a tensor of dtype {dtype}", dd=dd, exact=True, rule=REFUSED)

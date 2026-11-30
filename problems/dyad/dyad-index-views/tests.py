"""Tests for dyad-index-views, a lesson of the chain `dyad`.

Every indexing result is compared with PyTorch on its record (shape, strides, offset),
its values, whether it shares the storage of the tensor it came from, and `_base`.
The check that the result is a view comes first, so that a copy is reported as a copy
and not as a wrong offset. Indices here hold integers and slices only: `None`, `...`,
and writing belong to the next lesson.

Which case is written for which mutant:
    slice_start_unscaled, step_not_in_stride, integer_keeps_axis   worked_example
    returns_copy                                                   worked_example
    list_index_is_one_item                                         list_read_as_tuple
    negative_index_not_wrapped, integer_by_isinstance              integers
    negative_step_accepted, stop_not_clamped                       slices
    base_is_parent                                                 base_is_root
    unchanged_view_is_self                                         whole_tensor
"""

# ruff: noqa: B023
# The lambdas below close over loop variables on purpose: `dc.both` calls each at once,
# before the loop moves on.

import random
import warnings

import torch

from learnai.judge import case, check
from learnai.kit import dyadcheck as dc

VIEW = "basic indexing returns a view: a new offset, shape, and strides over the same storage"
INTEGER = "an integer i on an axis adds i * stride to the offset and removes the axis"
SLICE = (
    "a slice start:stop:step on an axis adds start * stride to the offset, multiplies the "
    "stride by step, and sets the size to len(range(start, stop, step))"
)
ROOT = "`_base` is the tensor that owns the storage (the root), not the view that was indexed"
SHARED = "a view reads the storage of its base: a cell written there shows in both"
NEW = (
    "indexing always returns a new tensor object whose `_base` is the root, also when the "
    "record does not change (x[()], x[:])"
)
LATER = (
    "an index that a later lesson handles raises NotImplementedError until that lesson is "
    "written, and then gives the result PyTorch gives"
)

SHAPES = [(4,), (1,), (3, 5), (1, 5), (3, 1), (2, 3, 4), (1, 3, 4), (2, 1, 4), (2, 3, 1)]
SHAPES += [(2, 3, 4, 5), ()]


class Index:
    """An object that is not an int and stands for one: it defines `__index__`."""

    def __init__(self, value):
        self.value = value

    def __index__(self):
        return self.value

    def __repr__(self):
        return f"Index({self.value})"


def text(index):
    """An index as a learner writes it: `1, ::2, 1:`."""
    if index == ():
        return "()"
    items = index if isinstance(index, tuple) else (index,)

    def one(item):
        if isinstance(item, slice):
            start, stop = ("" if v is None else str(v) for v in (item.start, item.stop))
            return f"{start}:{stop}" + ("" if item.step is None else f":{item.step}")
        return repr(item)

    return ", ".join(one(item) for item in items)


def state(x):
    return dc.describe(x)


def compare(d, t, what, root, rule):
    """`d` is a view of the root's storage with PyTorch's record, values, and `_base`."""
    root_d = root[0]
    check.that(
        isinstance(d, type(root_d)) and d._storage is root_d._storage,
        f"shared storage after {what}: expected a view of the same storage, got a tensor "
        f"with a storage of its own; {VIEW}",
        f"{what}\n  torch  {state(t)}\n",
    )
    owner = root_d if root_d._base is None else root_d._base
    if d is not root_d:
        got = "None" if d._base is None else "another tensor"
        check.that(
            d._base is owner,
            f"`_base` after {what}: expected the tensor that owns the storage, got {got}; {ROOT}",
        )
    dc.check_view(d, t, what, root=root, rule=rule)


def index_both(d, t, index, root, rule, name="x"):
    """Apply one index to both. Returns the pair, or None when both refuse it."""
    what = f"{name}[{text(index)}]"
    result = dc.both(lambda: d[index], lambda: t[index], what, rule)
    if result is not None:
        if result[1] is not t:  # PyTorch never returns the indexed tensor itself
            dc.check_new_view(result[0], d, what)
        compare(*result, what, root, rule)
    return result


def later(dyad_call, torch_call, what, lesson, root):
    """An index that `lesson` handles: NotImplementedError, or PyTorch's result.

    Earlier lessons are rerun on the files of later ones, so both are right answers.
    """
    try:
        got = dyad_call()
    except NotImplementedError:
        return
    except Exception as error:  # noqa: BLE001
        check.that(
            False,
            f"{what}: expected NotImplementedError until lesson {lesson} is written, got "
            f"{type(error).__name__}; {LATER}",
            f"{type(error).__name__}: {error}",
        )
    want = torch_call()
    if dc.same_storage(want, root[1]):
        dc.check_view(got, want, what, root=root, rule=LATER)
    else:
        dc.check(got, want, what, exact=True, rule=LATER)


def random_index(rng, shape):
    """A random index of integers and slices with steps, for some or all of the axes."""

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
    if rng.random() < 0.3:
        items = items[: rng.randint(0, len(items))]
    if len(items) == 1 and rng.random() < 0.5:
        return items[0]
    return tuple(items)


def counting(dd):
    """`x` of the statement: shape (2, 3, 4), int64, element = its storage position."""
    return dc.pair(dd, dc.nest(list(range(24)), (2, 3, 4)), "int64")


@case("the statement's example: x[1], x[1, 2], x[:, 1:3], x[:, ::2], x[1, ::2, 1:]", public=True)
def worked_example(ctx):
    dd = ctx.solution
    d, t = counting(dd)
    s = slice
    for index, rule in [
        (1, INTEGER),
        ((1, 2), INTEGER),
        ((1, 2, 3), INTEGER),
        ((s(None), s(1, 3)), SLICE),
        ((s(None), s(None, None, 2)), SLICE),
        ((s(None), s(1, None), s(None, None, 2)), SLICE),
        ((1, s(None, None, 2), s(1, None)), SLICE),
    ]:
        index_both(d, t, index, (d, t), rule)
    same = d[1, ::2, 1:]
    check.that(
        same.tolist() == [[13, 14, 15], [21, 22, 23]],
        f"x[1, ::2, 1:].tolist(): expected [[13, 14, 15], [21, 22, 23]], got {same.tolist()}; {SLICE}",
    )


@case("integers: negative indices wrap, out of range and too many indices raise", public=True)
def integers(ctx):
    dd = ctx.solution
    d, t = dc.raw_pair(dd, [0.5 * p for p in range(60)], (4, 2, 3), (2, 20, 7), 3)
    wrap = "a negative integer i means i + size; " + INTEGER
    for index in [(-1,), (-4, -1), (3, -2, -3), (-1, -1, -1), (0, 1, 2), (2,), (1, 0)]:
        index_both(d, t, index, (d, t), wrap)
    bounds = "an integer outside [-size, size - 1] raises IndexError"
    for index in [(4,), (-5,), (0, 2), (0, -3), (3, 1, 3), (0, 0, -4)]:
        dc.check_raises(lambda: d[index], lambda: t[index], f"x[{text(index)}]", bounds)
    many = "more integers and slices than the tensor has axes raise IndexError"
    for index in [(0, 0, 0, 0), (slice(None),) * 4, (0, slice(None), 0, 0)]:
        dc.check_raises(lambda: d[index], lambda: t[index], f"x[{text(index)}]", many)
    zero_d, zero_t = d[1, 1, 1], t[1, 1, 1]
    dc.check_raises(lambda: zero_d[0], lambda: zero_t[0], "x[1, 1, 1][0]", many)
    stands = (
        "an item is turned into an integer with operator.index, so an object that defines "
        "`__index__` is an integer index, as in PyTorch (Index(k) is such an object: its "
        "`__index__` returns k)"
    )
    for index in [Index(1), (0, Index(1)), (Index(-1), slice(None), Index(2)), (Index(3), 1, 0)]:
        index_both(d, t, index, (d, t), stands)
    for index in [Index(4), (0, Index(-3))]:
        dc.check_raises(lambda: d[index], lambda: t[index], f"x[{text(index)}]", bounds)
    floats = "an index item that is not an integer or a slice raises IndexError"
    dc.check_raises(lambda: d[1.0], lambda: t[1.0], "x[1.0]", floats)
    dc.check_raises(lambda: d[0, 1.5], lambda: t[0, 1.5], "x[0, 1.5]", floats)


@case("slices: clamped starts and stops, steps, empty results, no negative steps", public=True)
def slices(ctx):
    dd = ctx.solution
    d, t = dc.raw_pair(dd, [0.25 * p for p in range(90)], (5, 3, 2), (3, 25, 11), 4)
    s = slice
    clamp = "start and stop are clamped the way Python clamps them (slice.indices); " + SLICE
    for index in [
        s(1, 4), s(None, 2), s(3, None), s(-2, None), s(None, -1), s(-100, 100), s(4, 1),
        s(7, None), s(None, None, 2), s(1, None, 3), s(None, None, 9), s(-4, -1, 2),
        (s(None), s(1, None)), (s(None), s(None), s(1, None)), (s(1, None, 2), s(None, None, 2)),
        (s(2, 2), s(1, 3)), (s(None), s(5, None), s(1, None)),
    ]:  # fmt: skip
        index_both(d, t, index, (d, t), clamp)
    negative = "a step below 1 raises ValueError: strides are never negative in PyTorch"
    for index in [s(None, None, -1), s(4, 0, -2), s(None, None, 0), (s(None), s(None, None, -1))]:
        dc.check_raises(lambda: d[index], lambda: t[index], f"x[{text(index)}]", negative)


@case(
    "`_base` is the root: a view of a view points at the tensor that owns the storage", public=True
)
def base_is_root(ctx):
    dd = ctx.solution
    d, t = counting(dd)
    check.that(d._base is None, f"`_base` of dd.tensor(...): expected None; {ROOT}")
    first = d[1]
    check.that(first._base is d, f"`_base` after x[1]: expected x; {ROOT}")
    second = first[::2]
    got = "x[1], the parent view" if second._base is first else "something else"
    check.that(second._base is d, f"`_base` after x[1][::2]: expected x, got {got}; {ROOT}")
    third = second[:, 1:]
    got = "a view" if third._base is not None else "None"
    check.that(third._base is d, f"`_base` after x[1][::2][:, 1:]: expected x, got {got}; {ROOT}")
    compare(third, t[1][::2][:, 1:], "x[1][::2][:, 1:]", (d, t), VIEW)
    chained, direct = third, d[1, ::2, 1:]
    same = (chained.shape, chained.stride(), chained.storage_offset())
    check.that(
        same == (direct.shape, direct.stride(), direct.storage_offset()),
        "x[1][::2][:, 1:] and x[1, ::2, 1:] must have the same offset, shape, and strides",
        f"chained  {state(chained)}\ndirect   {state(direct)}\n",
    )
    made = d._make_view((2, 2), (1, 12), 5)
    made_t = t.as_strided((2, 2), (1, 12), 5)
    compare(made, made_t, "x._make_view((2, 2), (1, 12), 5)", (d, t), VIEW)
    again = made._make_view((2,), (12,), 5)
    check.that(again._base is d, f"`_base` after view._make_view(...): expected x; {ROOT}")


@case("an index that changes nothing still returns a new view: x[()], x[:]", public=True)
def whole_tensor(ctx):
    dd = ctx.solution
    d, t = counting(dd)
    s = slice
    everything = [(), s(None), (s(None), s(None)), (s(None), s(None), s(None)), s(0, 2), s(-9, 9)]
    for index in everything:
        what = f"x[{text(index)}]"
        check.that(d[index] is not d, f"{what}: expected a new tensor object, got x itself; {NEW}")
        dc.check_new_view(d[index], d, what)
        index_both(d, t, index, (d, t), NEW)
    view_d, view_t = d[1, ::2], t[1, ::2]
    for index in [(), s(None), (s(None), s(None))]:
        what = f"v[{text(index)}] with v = x[1, ::2]"
        got = view_d[index]
        check.that(got is not view_d, f"{what}: expected a new tensor object, got v itself; {NEW}")
        check.that(got._base is d, f"`_base` after {what}: expected x, the root; {ROOT}")
        index_both(view_d, view_t, index, (d, t), NEW, name="x[1, ::2]")
    zero_d, zero_t = dc.pair(dd, 5.0)
    dc.check_new_view(zero_d[()], zero_d, "x[()] on a 0-d tensor")
    index_both(zero_d, zero_t, (), (zero_d, zero_t), NEW)


@case("a view reads the cells of its base: a cell written in the storage shows in both")
def shared_cells(ctx):
    dd = ctx.solution
    d, t = dc.pair(dd, dc.nest([float(p) for p in range(24)], (2, 3, 4)))
    view_d, view_t = d[1, ::2, 1:], t[1, ::2, 1:]
    # Nothing writes through a tensor in this lesson, so the cell is written on the device.
    storage = d._storage
    storage.device.write(storage.buffer, 23, 99.0)
    t[1, 2, 3] = 99.0
    dc.check_view(d, t, "x after storage cell 23 is set to 99.0", rule=SHARED)
    dc.check_view(
        view_d,
        view_t,
        "v = x[1, ::2, 1:], made before storage cell 23 was set to 99.0",
        root=(d, t),
        rule=SHARED,
    )


@case("indices of later lessons: NotImplementedError for now, PyTorch's result afterward")
def later_paths(ctx):
    dd = ctx.solution
    d, t = dc.pair(dd, dc.nest([float(p) for p in range(6)], (2, 3)))
    root = (d, t)
    tensors, new_axes = "dyad-index-tensors", "dyad-index-newaxis"
    later(lambda: d[[0, 1]], lambda: t[[0, 1]], "x[[0, 1]]", tensors, root)
    later(lambda: d[0, [0, 2]], lambda: t[0, [0, 2]], "x[0, [0, 2]]", tensors, root)
    later(
        lambda: d[dd.tensor([1, 0])],
        lambda: t[torch.tensor([1, 0])],
        "x[dd.tensor([1, 0])]",
        tensors,
        root,
    )
    later(lambda: d[None], lambda: t[None], "x[None]", new_axes, root)
    later(lambda: d[...], lambda: t[...], "x[...]", new_axes, root)
    later(lambda: d[..., 0], lambda: t[..., 0], "x[..., 0]", new_axes, root)
    later(lambda: d[1, None, 1:], lambda: t[1, None, 1:], "x[1, None, 1:]", new_axes, root)
    dc.check_view(d, t, "x after indices that a later lesson handles", rule=LATER)


@case("random chains of indices on random shapes match PyTorch at every step")
def random_chains(ctx):
    dd = ctx.solution
    rng = random.Random(ctx.seed)
    for _ in range(150):
        shape = rng.choice(SHAPES)
        d, t = dc.random_pair(dd, rng, shape, rng.choice(["float32", "int64"]))
        root, name = (d, t), "x"
        for _ in range(4):
            index = random_index(rng, d.shape)
            result = index_both(d, t, index, root, VIEW, name=name)
            if result is not None:
                d, t = result
                name = f"{name}[{text(index)}]"


@case("indexing tensors that were built with unusual strides and offsets")
def strided_bases(ctx):
    dd = ctx.solution
    rng = random.Random(ctx.seed)
    rule = "indexing edits the record it is given: it uses the tensor's own strides and offset"
    for trial in range(100):
        shape = rng.sample([1, 2, 3, 4], rng.randint(0, 3))
        strides = [rng.randint(0, 5) for _ in shape]
        offset = rng.randint(0, 5)
        reach = offset + sum((n - 1) * s for n, s in zip(shape, strides, strict=True))
        flat = dc.values(rng, reach + rng.randint(1, 3), "float32")
        d, t = dc.raw_pair(dd, flat, shape, strides, offset)
        name = f"x (shape {tuple(shape)}, strides {tuple(strides)}, offset {offset})"
        for _ in range(3):
            index = tuple(rng.randint(-n, n - 1) for n in shape)
            got, want = d[index].item(), t[index].item()
            check.that(
                got == want, f"{name}[{text(index)}].item(): expected {want}, got {got}; {rule}"
            )
        index_both(d, t, random_index(rng, shape), (d, t), rule, name=name)
        if shape and trial % 3 == 0:
            axis = rng.randrange(len(shape))
            bad = list(index)
            bad[axis] = rng.choice([shape[axis], -shape[axis] - 1])
            bad = tuple(bad)
            dc.check_raises(lambda: d[bad], lambda: t[bad], f"{name}[{text(bad)}]",
                            "an integer outside [-size, size - 1] raises IndexError")  # fmt: skip


@case("on a device with opaque buffers: indexing touches no buffer")
def opaque_buffers(ctx):
    dd = ctx.solution
    device = dc.opaque_device(dd)
    rng = random.Random(ctx.seed)
    rule = "indexing is arithmetic on offset, shape, and strides and never looks inside a buffer"
    for _ in range(30):
        shape = rng.choice(SHAPES)
        d, t = dc.random_pair(dd, rng, shape, "float32", device)
        root = (d, t)
        for _ in range(3):
            result = index_both(d, t, random_index(rng, d.shape), root, rule)
            if result is not None:
                d, t = result


@case("a list as the whole index that holds a slice is a tuple of items, by the given _index_tuple")
def list_read_as_tuple(ctx):
    dd = ctx.solution
    d, t = dc.pair(dd, dc.nest([float(p) for p in range(24)], (2, 3, 4)))
    rule = (
        "__getitem__ reads its index with the given _index_tuple(index): PyTorch reads a "
        "short list that holds a slice as the tuple of its items, so x[[0, slice(None)]] is x[0, :]"
    )
    table = [
        ("[0, slice(None)]", [0, slice(None)]),
        ("[slice(1, None), 2]", [slice(1, None), 2]),
        ("[1, slice(None, None, 2), 3]", [1, slice(None, None, 2), 3]),
        ("[slice(None)]", [slice(None)]),
    ]
    for shown, index in table:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # PyTorch 2.15 calls this reading deprecated
            want = t[index]
        try:
            got = d[index]
        except NotImplementedError:
            d[tuple(index)]  # a stub in __getitem__ raises here too, and is reported as a stub
            check.that(False, f"x[{shown}]: expected the view x[{shown[1:-1]}], got NotImplementedError; {rule}")
        dc.check_view(got, want, f"x[{shown}]", root=(d, t), rule=rule)

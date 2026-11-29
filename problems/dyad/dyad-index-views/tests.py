"""Tests for dyad-index-views, lesson 2 of the chain `dyad`.

Every indexing result is compared with PyTorch on its record (shape, strides, offset),
its values, whether it shares the storage of the tensor it came from, and `_base`.
The check that the result is a view comes first, so that a copy is reported as a copy
and not as a wrong offset.

Which case is written for which mutant:
    slice_start_unscaled, step_not_in_stride, integer_keeps_axis   worked_example
    returns_copy                                                   worked_example
    negative_index_not_wrapped                                     integers
    negative_step_accepted                                         slices
    none_stride_one, ellipsis_counts_none                          none_and_ellipsis
    base_is_parent                                                 base_is_root
    version_not_raised                                             write_one_element
    unchanged_view_is_self                                         whole_tensor
    writes_first_cell_of_view                                      later_paths
"""

# ruff: noqa: B023
# The lambdas below close over loop variables on purpose: `dc.both` calls each at once,
# before the loop moves on.

import random

import torch

from learnai.judge import case, check
from learnai.kit import dyadcheck as dc

VIEW = "basic indexing returns a view: a new offset, shape, and strides over the same storage"
INTEGER = "an integer i on an axis adds i * stride to the offset and removes the axis"
SLICE = (
    "a slice start:stop:step on an axis adds start * stride to the offset, multiplies the "
    "stride by step, and sets the size to len(range(start, stop, step))"
)
NONE = (
    "None adds an axis of size 1 whose stride is size * stride of the axis that follows it, "
    "or 1 at the end"
)
ELLIPSIS = "`...` stands for every axis that no integer or slice names; None names no axis"
ROOT = "`_base` is the tensor that owns the storage (the root), not the view that was indexed"
WRITE = "a write through a view changes the one storage that the base and every view share"
NEW = (
    "indexing always returns a new tensor object whose `_base` is the root, also when the "
    "record does not change (x[...], x[()], x[:])"
)
LATER = (
    "a path that a later lesson writes raises NotImplementedError for now, writes nothing, "
    "and leaves `_version` alone"
)

SHAPES = [(4,), (1,), (3, 5), (1, 5), (3, 1), (2, 3, 4), (1, 3, 4), (2, 1, 4), (2, 3, 1)]
SHAPES += [(2, 3, 4, 5), ()]


def text(index):
    """An index as a learner writes it: `1, ::2, None, ...`."""
    if index == ():
        return "()"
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


def later(call, what, lesson):
    """`call` takes a path that `lesson` writes: it must raise NotImplementedError."""
    try:
        call()
    except NotImplementedError:
        return
    except Exception as error:  # noqa: BLE001
        check.that(
            False,
            f"{what}: expected NotImplementedError until lesson {lesson}, got "
            f"{type(error).__name__}; {LATER}",
            f"{type(error).__name__}: {error}",
        )
    check.that(
        False, f"{what}: expected NotImplementedError until lesson {lesson}, got no error; {LATER}"
    )


def random_index(rng, shape):
    """A random basic index: integers, slices with steps, None, and `...`."""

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
        if rng.random() < 0.15:
            items.append(None)
    if rng.random() < 0.3:
        items = items[: rng.randint(0, len(items))]
    if rng.random() < 0.3:
        i = rng.randint(0, len(items))
        j = rng.randint(i, len(items))
        items[i:j] = [Ellipsis]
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
    for index in [(0, 0, 0, 0), (slice(None),) * 4, (0, Ellipsis, 0, 0, 0)]:
        dc.check_raises(lambda: d[index], lambda: t[index], f"x[{text(index)}]", many)
    zero_d, zero_t = d[1, 1, 1], t[1, 1, 1]
    dc.check_raises(lambda: zero_d[0], lambda: zero_t[0], "x[1, 1, 1][0]", many)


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


@case("None adds an axis, `...` fills in the axes nobody names", public=True)
def none_and_ellipsis(ctx):
    dd = ctx.solution
    d, t = counting(dd)
    s = slice
    for index in [
        None, (s(None), None), (s(None), s(None), None), (0, None),
        (None, 1, None), (s(None), None, None, 1), (1, s(None, None, 2), None, s(1, 4, 2)),
    ]:  # fmt: skip
        index_both(d, t, index, (d, t), NONE)
    for index in [
        Ellipsis, (Ellipsis, None), (Ellipsis, 0), (1, Ellipsis), (0, Ellipsis, -1), (Ellipsis, s(1, 3)),
        (None, Ellipsis), (Ellipsis, None, 0), (None, Ellipsis, None), (1, Ellipsis, None, s(None, None, 2)),
        (None, 0, Ellipsis, None, 1), (Ellipsis, 1, Ellipsis), (0, 1, 2, Ellipsis), (),
    ]:  # fmt: skip
        index_both(d, t, index, (d, t), ELLIPSIS)
    strided_d, strided_t = d[:, ::2, 1::2], t[:, ::2, 1::2]
    for index in [(s(None), None), (None, Ellipsis, None), (s(None), s(None), None)]:
        index_both(strided_d, strided_t, index, (d, t), NONE, name="x[:, ::2, 1::2]")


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


@case("writing one element through a view changes the base", public=True)
def write_one_element(ctx):
    dd = ctx.solution
    d, t = dc.pair(dd, dc.nest([float(p) for p in range(24)], (2, 3, 4)))
    view_d, view_t = d[1, ::2], t[1, ::2]
    view_d[1, -1] = 7.5
    view_t[1, -1] = 7.5
    dc.check_view(d, t, "x after v = x[1, ::2]; v[1, -1] = 7.5", rule=WRITE)
    dc.check_view(view_d, view_t, "v after v = x[1, ::2]; v[1, -1] = 7.5", root=(d, t), rule=WRITE)
    counted = "every write raises the storage's `_version` by 1, and all its views report it"
    got = (d._version, view_d._version, d[0]._version)
    check.that(
        got == (1, 1, 1),
        f"`_version` of x, v, and x[0] after one write: expected (1, 1, 1), got {got}; {counted}",
    )
    d[0, 0, 0] = -1.25
    t[0, 0, 0] = -1.25
    d[-1, -1, -1] = True
    t[-1, -1, -1] = True
    dc.check_view(d, t, "x after x[0, 0, 0] = -1.25 and x[-1, -1, -1] = True", rule=WRITE)
    check.that(
        d._version == 3, f"`_version` after three writes: expected 3, got {d._version}; {counted}"
    )
    cast = "the value is cast to the dtype of the tensor: 2.7 written to int64 is 2"
    ints_d, ints_t = dc.pair(dd, [10, 20, 30], "int64")
    ints_d[0], ints_t[0] = 2.7, 2.7
    ints_d[-1], ints_t[-1] = -2.7, -2.7
    dc.check_view(
        ints_d, ints_t, "x after x[0] = 2.7 and x[-1] = -2.7 on an int64 tensor", rule=cast
    )
    dc.check_raises(lambda: ints_d.__setitem__(3, 1), lambda: ints_t.__setitem__(3, 1),
                    "x[3] = 1 on a tensor of 3 elements", "an integer out of range raises IndexError")  # fmt: skip
    check.that(
        ints_d._version == 2,
        f"`_version` after a refused write: expected 2, got {ints_d._version}; {counted}",
    )


@case("an index that changes nothing still returns a new view: x[...], x[()], x[:]", public=True)
def whole_tensor(ctx):
    dd = ctx.solution
    d, t = counting(dd)
    s = slice
    everything = [Ellipsis, (), s(None), (s(None), s(None), s(None)), (Ellipsis, s(None))]
    for index in everything:
        what = f"x[{text(index)}]"
        check.that(d[index] is not d, f"{what}: expected a new tensor object, got x itself; {NEW}")
        dc.check_new_view(d[index], d, what)
        index_both(d, t, index, (d, t), NEW)
    view_d, view_t = d[1, ::2], t[1, ::2]
    for index in [Ellipsis, (), s(None), (s(None), s(None))]:
        what = f"v[{text(index)}] with v = x[1, ::2]"
        got = view_d[index]
        check.that(got is not view_d, f"{what}: expected a new tensor object, got v itself; {NEW}")
        check.that(got._base is d, f"`_base` after {what}: expected x, the root; {ROOT}")
        index_both(view_d, view_t, index, (d, t), NEW, name="x[1, ::2]")
    zero_d, zero_t = dc.pair(dd, 5.0)
    for index in [Ellipsis, ()]:
        dc.check_new_view(zero_d[index], zero_d, f"x[{text(index)}] on a 0-d tensor")
        index_both(zero_d, zero_t, index, (zero_d, zero_t), NEW)


@case("a 0-d int64 tensor works as an integer index", public=True)
def tensor_as_integer(ctx):
    dd = ctx.solution
    d, t = counting(dd)
    rule = "a 0-d int64 tensor stands in for a Python int (`__index__`)"
    one_d, one_t = dd.tensor(1), torch.tensor(1)
    compare(d[one_d], t[one_t], "x[dd.tensor(1)]", (d, t), rule)
    compare(
        d[d[0, 0, 1], dd.tensor(-1)],
        t[t[0, 0, 1], torch.tensor(-1)],
        "x[x[0, 0, 1], dd.tensor(-1)]",
        (d, t),
        rule,
    )
    got = [10, 20, 30][dd.tensor(2)]
    check.that(got == 30, f"[10, 20, 30][dd.tensor(2)]: expected 30, got {got!r}; {rule}")
    refuse = (
        "a float tensor, or a tensor with two or more elements, cannot be used as an "
        "integer: `__index__` raises TypeError"
    )
    for bad, name in [
        (dd.tensor(1.0), "dd.tensor(1.0)"),
        (dd.tensor([1.0]), "dd.tensor([1.0])"),
        (dd.tensor(2.5), "dd.tensor(2.5)"),
        (dd.tensor([1, 2]), "dd.tensor([1, 2])"),
        (dd.tensor([[0, 1], [2, 0]]), "dd.tensor([[0, 1], [2, 0]])"),
    ]:
        try:
            [10, 20, 30][bad]
        except NotImplementedError:
            raise
        except TypeError:
            continue
        except Exception as error:  # noqa: BLE001
            check.that(
                False,
                f"[10, 20, 30][{name}]: expected TypeError, got {type(error).__name__}; {refuse}",
            )
        check.that(False, f"[10, 20, 30][{name}]: expected TypeError, got a result; {refuse}")
    floats = "an index item that is not an integer, a slice, None, or `...` raises IndexError"
    dc.check_raises(lambda: d[1.0], lambda: t[1.0], "x[1.0]", floats)
    dc.check_raises(lambda: d[0, 1.5], lambda: t[0, 1.5], "x[0, 1.5]", floats)


@case("paths of later lessons raise NotImplementedError and write nothing")
def later_paths(ctx):
    dd = ctx.solution
    d, t = dc.pair(dd, dc.nest([float(p) for p in range(6)], (2, 3)))
    fill, copy, tensors = "10 (dyad-inplace)", "10 (dyad-inplace)", "13 (dyad-index-tensors)"
    for index, what in [
        (0, "x[0] = 1.0 on shape (2, 3)"),
        ((slice(None), 1), "x[:, 1] = 1.0 on shape (2, 3)"),
        (Ellipsis, "x[...] = 1.0 on shape (2, 3)"),
        ((0, slice(1, None)), "x[0, 1:] = 1.0 on shape (2, 3)"),
    ]:
        later(lambda: d.__setitem__(index, 1.0), what, fill)
    later(lambda: d.__setitem__((0, 0), dd.tensor(1.0)), "x[0, 0] = dd.tensor(1.0)", copy)
    later(lambda: d.__setitem__(0, dd.tensor([1.0, 2.0, 3.0])), "x[0] = dd.tensor([...])", copy)
    later(lambda: d[[0, 1]], "x[[0, 1]]", tensors)
    later(lambda: d[0, [0, 2]], "x[0, [0, 2]]", tensors)
    later(lambda: d[dd.tensor([1, 0])], "x[dd.tensor([1, 0])]", tensors)
    later(lambda: d.__setitem__([0], 1.0), "x[[0]] = 1.0", tensors)
    later(lambda: d.__setitem__((0, dd.tensor([0, 1])), 1.0), "x[0, dd.tensor([0, 1])] = 1.0", tensors)
    dc.check_view(d, t, "x after writes that this lesson refuses", rule=LATER)
    check.that(
        d._version == 0,
        f"`_version` after writes that this lesson refuses: expected 0, got {d._version}; {LATER}",
    )
    # The one path of this lesson still writes.
    d[1, -1], t[1, -1] = 9.5, 9.5
    dc.check_view(d, t, "x after x[1, -1] = 9.5", rule=WRITE)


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


@case("on a device with opaque buffers: indexing touches no buffer, writes go through the device")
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
    d, t = dc.random_pair(dd, rng, (2, 3, 4), "float32", device)
    d[1, ::2][1, -1] = 7.5
    t[1, ::2][1, -1] = 7.5
    wrote = "a write of one element goes through device.write at the view's offset"
    dc.check_view(d, t, "x after x[1, ::2][1, -1] = 7.5 on the opaque device", rule=wrote)
    check.that(
        d._version == 1, f"`_version` after one write: expected 1, got {d._version}; {wrote}"
    )

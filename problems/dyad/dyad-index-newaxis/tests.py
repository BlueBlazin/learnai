"""Tests for dyad-index-newaxis, a lesson of the chain `dyad`.

Indices with `None` and `...` are compared with PyTorch on the record (shape, strides,
offset), the values, whether the result shares the storage of the tensor it came from,
and `_base`. `__index__` is called the way Python calls it: by `operator.index`, by a
list, and by the bounds of a slice.

Which case is written for which mutant:
    none_stride_one, ellipsis_counts_none          worked_example, none_and_ellipsis
    index_accepts_floats, index_only_0d_int64      tensor_as_integer
"""

# ruff: noqa: B023
# The lambdas below close over loop variables on purpose: `dc.both` calls each at once,
# before the loop moves on.

import operator
import random

import torch

from learnai.judge import case, check
from learnai.kit import dyadcheck as dc

VIEW = "basic indexing returns a view: a new offset, shape, and strides over the same storage"
NONE = (
    "None adds an axis of size 1 whose stride is size * stride of the axis that follows it, "
    "or 1 at the end"
)
ELLIPSIS = "`...` stands for every axis that no integer or slice names; None names no axis"
ROOT = "`_base` is the tensor that owns the storage (the root), not the view that was indexed"
WRITE = (
    "`__setitem__` builds its view with self[index], so an index with None or `...` that "
    "selects one element now writes it"
)
INDEX = (
    "`__index__` returns the element of a one-element int64 or bool tensor as an int, "
    "whatever its number of axes"
)
NEW = (
    "indexing always returns a new tensor object whose `_base` is the root, also when the "
    "record does not change (x[...])"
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


@case(
    "the statement's example: x[None], x[:, None], x[..., 0], x[None, ..., None]", public=True
)
def worked_example(ctx):
    dd = ctx.solution
    d, t = counting(dd)
    s = slice
    for index, rule in [
        (None, NONE),
        ((s(None), None), NONE),
        ((Ellipsis, 0), ELLIPSIS),
        ((None, Ellipsis, None), ELLIPSIS),
        ((1, None, s(None, None, 2)), NONE),
        ((1, Ellipsis, None, s(1, None)), ELLIPSIS),
        ((Ellipsis, None, 0), ELLIPSIS),
    ]:
        index_both(d, t, index, (d, t), rule)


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
        (None, 0, Ellipsis, None, 1), (Ellipsis, 1, Ellipsis), (0, 1, 2, Ellipsis),
        (Ellipsis, Ellipsis), (0, Ellipsis, 1, 2, Ellipsis), (None, Ellipsis, 0, Ellipsis),
    ]:  # fmt: skip
        index_both(d, t, index, (d, t), ELLIPSIS)
    many = "more integers and slices than the tensor has axes raise IndexError; None and `...` do not count"
    for index in [
        (0, Ellipsis, 0, 0, 0),
        (None, 0, 0, 0, 0),
        (0, 0, 0, None, 0),
        (Ellipsis, s(None), 0, 0, 0),
    ]:
        dc.check_raises(lambda: d[index], lambda: t[index], f"x[{text(index)}]", many)
    bounds = "beside None and `...`, an integer outside [-size, size - 1] still raises IndexError"
    for index in [(None, 2), (Ellipsis, 4), (None, Ellipsis, -5), (0, None, 3)]:
        dc.check_raises(lambda: d[index], lambda: t[index], f"x[{text(index)}]", bounds)
    negative = "beside None and `...`, a step below 1 still raises ValueError"
    for index in [(None, s(None, None, -1)), (Ellipsis, s(None, None, 0))]:
        dc.check_raises(lambda: d[index], lambda: t[index], f"x[{text(index)}]", negative)
    strided_d, strided_t = d[:, ::2, 1::2], t[:, ::2, 1::2]
    for index in [(s(None), None), (None, Ellipsis, None), (s(None), s(None), None)]:
        index_both(strided_d, strided_t, index, (d, t), NONE, name="x[:, ::2, 1::2]")


@case("x[...] changes nothing and still returns a new view", public=True)
def whole_tensor(ctx):
    dd = ctx.solution
    d, t = counting(dd)
    s = slice
    for index in [Ellipsis, (Ellipsis, s(None)), (s(None), Ellipsis), (Ellipsis, Ellipsis)]:
        what = f"x[{text(index)}]"
        check.that(d[index] is not d, f"{what}: expected a new tensor object, got x itself; {NEW}")
        dc.check_new_view(d[index], d, what)
        index_both(d, t, index, (d, t), NEW)
    view_d, view_t = d[1, ::2], t[1, ::2]
    for index in [Ellipsis, (Ellipsis, s(None))]:
        what = f"v[{text(index)}] with v = x[1, ::2]"
        got = view_d[index]
        check.that(got is not view_d, f"{what}: expected a new tensor object, got v itself; {NEW}")
        check.that(got._base is d, f"`_base` after {what}: expected x, the root; {ROOT}")
        index_both(view_d, view_t, index, (d, t), NEW, name="x[1, ::2]")
    zero_d, zero_t = dc.pair(dd, 5.0)
    dc.check_new_view(zero_d[...], zero_d, "x[...] on a 0-d tensor")
    index_both(zero_d, zero_t, Ellipsis, (zero_d, zero_t), NEW)
    index_both(zero_d, zero_t, None, (zero_d, zero_t), NONE)
    index_both(zero_d, zero_t, (Ellipsis, None), (zero_d, zero_t), NONE)


@case("`__index__`: a one-element int64 or bool tensor works where Python wants an int", public=True)
def tensor_as_integer(ctx):
    dd = ctx.solution
    d, t = counting(dd)
    rule = "a 0-d int64 tensor stands in for a Python int (`__index__`)"
    for data in [1, -2, [1], [[2]], [[[0]]], True, False, [True], [[False]]]:
        what = f"operator.index(dd.tensor({data}))"
        want = operator.index(torch.tensor(data))
        try:
            got = operator.index(dd.tensor(data))
        except NotImplementedError:
            raise
        except Exception as error:  # noqa: BLE001
            check.that(
                False,
                f"{what}: expected {want}, got {type(error).__name__}; {INDEX}",
                f"{type(error).__name__}: {error}",
            )
        check.that(
            got == want and type(got) is int,
            f"{what}: expected the int {want}, got {got!r}; {INDEX}",
        )
    bound = "Python calls `__index__` on the bounds of a slice; " + INDEX
    for data in [1, [1], [[2]], True]:
        where_d, where_t = dd.tensor(data), torch.tensor(data)
        compare(d[where_d:], t[where_t:], f"x[dd.tensor({data}):]", (d, t), bound)
        compare(d[:, :where_d], t[:, :where_t], f"x[:, :dd.tensor({data})]", (d, t), bound)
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
        (dd.tensor([True, False]), "dd.tensor([True, False])"),
        (dd.tensor([], dtype=dd.int64), "dd.tensor([], dtype=dd.int64)"),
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
    compare(
        d[None, dd.tensor(1), ...],
        t[None, torch.tensor(1), ...],
        "x[None, dd.tensor(1), ...]",
        (d, t),
        rule,
    )
    floats = "an index item that is not an integer, a slice, None, or `...` raises IndexError"
    dc.check_raises(lambda: d[None, 1.0], lambda: t[None, 1.0], "x[None, 1.0]", floats)
    dc.check_raises(lambda: d[..., 1.5], lambda: t[..., 1.5], "x[..., 1.5]", floats)


@case("an index with None or `...` that selects one element can now be written", public=True)
def writes_with_new_axes(ctx):
    dd = ctx.solution
    d, t = dc.pair(dd, dc.nest([float(p) for p in range(6)], (2, 3)))
    for index, value in [((1, Ellipsis, -1), 4.5), ((Ellipsis, 0, 0), -4.5), ((0, 1, Ellipsis), 2.5)]:
        what = f"x[{text(index)}] = {value} on shape (2, 3)"
        try:
            d[index] = value
        except NotImplementedError:
            raise
        except Exception as error:  # noqa: BLE001
            check.that(
                False,
                f"{what}: raised {type(error).__name__}; {WRITE}",
                f"{type(error).__name__}: {error}",
            )
        t[index] = value
        dc.check_view(d, t, f"x after {what}", rule=WRITE)
    check.that(
        d._version == 3,
        f"`_version` after three writes of one element: expected 3, got {d._version}; {WRITE}",
    )


@case("random chains of indices with None and `...` match PyTorch at every step")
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


@case("None and `...` on tensors that were built with unusual strides and offsets")
def strided_bases(ctx):
    dd = ctx.solution
    rng = random.Random(ctx.seed)
    rule = "indexing edits the record it is given: it uses the tensor's own strides and offset"
    for _ in range(80):
        shape = rng.sample([1, 2, 3, 4], rng.randint(0, 3))
        strides = [rng.randint(0, 5) for _ in shape]
        offset = rng.randint(0, 5)
        reach = offset + sum((n - 1) * s for n, s in zip(shape, strides, strict=True))
        flat = dc.values(rng, reach + rng.randint(1, 3), "float32")
        d, t = dc.raw_pair(dd, flat, shape, strides, offset)
        name = f"x (shape {tuple(shape)}, strides {tuple(strides)}, offset {offset})"
        index_both(d, t, random_index(rng, shape), (d, t), rule, name=name)
        index_both(d, t, (None, Ellipsis, None), (d, t), NONE, name=name)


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

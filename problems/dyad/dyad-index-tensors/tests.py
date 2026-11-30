"""Tests for dyad-index-tensors, a lesson of the chain `dyad` (the computing group).

`x[index]` with index tensors is run on the same tensor in dyad and in PyTorch and
compared exactly on shape, dtype, and values. The result must be a new contiguous tensor
that owns a storage of exactly its elements, on the device of `x`, and never a view.

The four helpers that later lessons call by name are tested directly on every index
that PyTorch accepts, before the result is compared, so that a failure names the part
that went wrong:

    _split_index     the view must be PyTorch's view for the basic part of the index, and
                     the entries must be the wrapped index tensors on the right axes
    _index_positions the positions must be what PyTorch selects from a tensor that holds
                     its own storage positions: `arange(n).as_strided(...)[index]`
    _checked_index, _axis_positions   called with their own arguments (case `helpers`)

The kernel `take` is called directly with `View` records over buffers of the python
device.

An index item is an integer, a slice with a positive step, `None`, `...` (once), or an
int64 tensor. A bool mask, a Python bool, a list, and a tuple belong to the next lesson,
dyad-index-masks: case `later_paths` accepts `NotImplementedError` with no message for
them, or PyTorch's result, because this file is rerun on the libraries of later lessons.

One outcome is written here and not taken from PyTorch: an index tensor on another
device than `x` raises RuntimeError (PyTorch moves an index tensor from the CPU).

Which case is written for which mutant:
    take_ignores_dst_strides, take_ignores_position_strides    take_kernel
    checked_index_always_wraps, checked_index_keeps_negatives  helpers
    axis_positions_on_axis_zero                                helpers, result_axes
    separated_axes_stay_in_place, adjacent_axes_go_first       worked_example, result_axes
    an_integer_separates, none_does_not_separate               worked_example, result_axes
    positions_ignore_the_view                                  worked_example, strided_sources
    out_of_range_not_refused                                   errors
    index_tensors_must_have_one_shape                          result_axes
    ellipsis_always_separates                                  worked_example, result_axes
    index_on_another_device_accepted                           errors
    masks_and_lists_not_handed_off                             later_paths
    float_index_accepted                                       errors
    one_index_returns_a_view                                   never_a_view
    gathers_on_the_host                                        kernel_calls
"""

import itertools
import random

import torch

from learnai.judge import case, check
from learnai.kit import dyadcheck as dc

NAMES = ("float32", "float64", "int64", "bool")

COPY = (
    "indexing with a tensor never returns a view: the result is a new contiguous tensor "
    "that owns a storage of exactly its elements, with the dtype and device of x"
)
AXES = (
    "the index tensors broadcast to one shape; in the result it stands where the indexed "
    "axes were when they are adjacent in the view left by the basic part, and comes first "
    "when an axis taken whole lies between two of them (an integer removes its axis and "
    "does not separate; a slice or None does, and so does a `...` that covers an axis)"
)
POSITIONS = (
    "the position of a selected element is offset + the sum over the axes of (its index "
    "along the axis) * stride, with the offset and strides of the view left by the basic "
    "part: an indexed axis contributes index * stride, an axis taken whole arange(size) * stride"
)
SPLIT = (
    "_split_index returns the view t[basic] (':' in place of each index tensor) and one "
    "entry per axis of that view: the index tensor with negative elements wrapped, or "
    "None for an axis taken whole"
)
WRAP = "an index i in [-size, 0) stands for i + size; an index outside [-size, size) raises IndexError"
LIST = "a 0-d int64 tensor in an index is an integer: it removes its axis and is not an index tensor"
ERRORS = (
    "indexing raises IndexError for an index tensor that is neither int64 nor bool, for an "
    "element out of range, for index tensors that do not broadcast to one shape, and for "
    "more items than axes"
)
DEVICE = (
    "an index tensor on another device than x raises RuntimeError, as _common_device "
    "does; dyad does not move an index tensor between devices"
)
LATER = (
    "an index with a bool mask, a Python bool, a list, or a tuple belongs to the next "
    "lesson: _split_index tests for it first with the given _is_mask_or_list and raises "
    "NotImplementedError with no message, in one line, until that lesson replaces the line"
)
KERNEL = (
    "the take kernel sets dst[i] = src_buffer[positions[i]] for every index i, walking dst "
    "and positions each by its own offset and strides; an element of positions is a "
    "storage position, used as it is; only cells that dst covers change"
)
COST = (
    "the elements are gathered by one take kernel call; the host reads at most two "
    "elements per index tensor (for its bounds), downloads nothing, and reads no element of x"
)


class Ix:
    """An index tensor to build in both libraries: int64 unless `dtype` says otherwise."""

    def __init__(self, data, dtype="int64"):
        self.data, self.dtype = data, dtype

    def text(self):
        if self.dtype == "bool":
            return f"mask{shape_of(self.data)}"
        return f"tensor({self.data})" if self.dtype == "int64" else f"tensor({self.data}, dtype={self.dtype})"


def shape_of(data):
    shape = []
    while isinstance(data, list):
        shape.append(len(data))
        data = data[0] if data else None
    return tuple(shape)


def item_text(item):
    if isinstance(item, Ix):
        return item.text()
    if isinstance(item, slice):
        start, stop, step = ("" if v is None else str(v) for v in (item.start, item.stop, item.step))
        return f"{start}:{stop}" + (f":{step}" if step else "")
    return "..." if item is Ellipsis else repr(item)


def build(dd, items, device=None):
    """The dyad index, the torch index, and how the index is written."""
    d_items, t_items = [], []
    for item in items:
        if isinstance(item, Ix):
            d_items.append(dd.tensor(item.data, dtype=dc.dyad_dtype(dd, item.dtype), device=device))
            t_items.append(torch.tensor(item.data, dtype=dc.torch_dtype(item.dtype)))
        else:
            d_items.append(item)
            t_items.append(item)
    return tuple(d_items), tuple(t_items), ", ".join(item_text(item) for item in items)


def numbers(rng, n, dtype):
    """Distinct values where the dtype allows it, so that a wrong cell shows."""
    if dtype == "bool":
        return [rng.random() < 0.5 for _ in range(n)]
    start = rng.randint(-20, 20)
    order = list(range(start, start + n))
    rng.shuffle(order)
    return order if dtype == "int64" else [v / 4 for v in order]


def make(dd, rng, shape, dtype="float32", device=None, layout="plain"):
    build_pair = dc.random_pair if layout == "plain" else dc.strided_pair
    return build_pair(dd, rng, tuple(shape), dtype, device, draw=numbers)


def text(x):
    name = str(x.dtype).removeprefix("torch.")
    if x.dim() == 0:
        return f"a 0-d {name} tensor"
    return f"({name}, shape {tuple(x.shape)}, strides {tuple(x.stride())}, offset {x.storage_offset()})"


def as_tensor(item):
    """The torch index tensor an item stands for, or None for a basic item."""
    if isinstance(item, (list, tuple)):
        return torch.tensor(item) if len(item) else torch.tensor([], dtype=torch.int64)
    if isinstance(item, torch.Tensor) and not (item.dim() == 0 and item.dtype == torch.int64):
        return item
    return None


def expected_split(x_t, t_index):
    """PyTorch's view for the basic part, and per axis of it the wrapped index tensor or None."""
    basic, pending = [], []
    for item in t_index:
        tensor = as_tensor(item)
        if tensor is None:
            basic.append(int(item) if isinstance(item, torch.Tensor) else item)
            pending.append(None)
        elif tensor.dtype == torch.bool:
            columns = tensor.nonzero()
            for k in range(tensor.dim()):
                basic.append(slice(None))
                pending.append(columns[:, k])
        else:
            basic.append(slice(None))
            pending.append(tensor)
    source = x_t[tuple(basic)]
    named = sum(1 for item in basic if item is not None and item is not Ellipsis)
    entries, axis = [None] * source.dim(), 0
    for item, entry in zip(basic, pending, strict=True):
        if item is Ellipsis:
            axis += x_t.dim() - named
        elif item is None or isinstance(item, slice):
            if entry is not None:
                size = source.shape[axis]
                entries[axis] = torch.where(entry < 0, entry + size, entry)
            axis += 1
    return source, entries


def check_parts(dd, x, d_index, t_index, what):
    """`_split_index` and `_index_positions` on an index that PyTorch accepts."""
    source_t, entries_t = expected_split(x[1], t_index)
    try:
        split = dd._split_index(x[0], d_index)
    except NotImplementedError:
        raise
    except Exception as error:  # noqa: BLE001
        check.that(False, f"_split_index(x, index) for {what}: raised {type(error).__name__}: {error}; {SPLIT}")
    check.that(
        isinstance(split, tuple) and len(split) == 2 and isinstance(split[1], (list, tuple)),
        f"_split_index(x, index) for {what}: expected a pair (source, indices), got {type(split).__name__}; {SPLIT}",
    )
    source, entries = split
    dc.check_view(source, source_t, f"the view of _split_index(x, index) for {what}", dd=dd, rule=SPLIT)
    check.that(
        source._storage is x[0]._storage,
        f"the view of _split_index(x, index) for {what}: expected a view of the storage of x, got another storage; {SPLIT}",
    )
    split_rule = SPLIT
    kinds = ["None" if e is None else "a tensor" for e in entries_t]
    got_kinds = ["None" if e is None else "a tensor" for e in entries]
    check.that(
        got_kinds == kinds,
        f"the entries of _split_index(x, index) for {what}: expected one per axis of the view, "
        f"[{', '.join(kinds)}], got [{', '.join(got_kinds)}]; {split_rule}",
    )
    for axis, (entry, want) in enumerate(zip(entries, entries_t, strict=True)):
        if want is not None:
            dc.check(entry, want, f"entry {axis} of _split_index(x, index) for {what}", dd=dd, exact=True, rule=split_rule)
    cells = torch.arange(x[0]._storage.size).as_strided(tuple(x[1].shape), tuple(x[1].stride()), x[1].storage_offset())
    want = cells[t_index]
    try:
        positions = dd._index_positions(source, list(entries))
    except NotImplementedError:
        raise
    except Exception as error:  # noqa: BLE001
        check.that(False, f"_index_positions(source, indices) for {what}: raised {type(error).__name__}: {error}; {POSITIONS}")
    label = f"_index_positions(source, indices) for {what}"
    if isinstance(positions, dd.Tensor) and tuple(positions.shape) != tuple(want.shape):
        dc.check(positions, want, label, dd=dd, exact=True, rule=AXES)
    dc.check(positions, want, label, dd=dd, exact=True, rule=POSITIONS)


def pick(dd, x, items, rule=None, name="x", device=None, parts=True):
    """`x[items]` in both libraries. Returns the pair, or None when both raise."""
    d_index, t_index, shown = build(dd, items, device)
    what = f"{name}[{shown}] with {name} = {text(x[1])}"
    rule = rule or AXES
    try:
        want = x[1][t_index]
    except Exception:  # noqa: BLE001
        dc.both(lambda: x[0][d_index], lambda: x[1][t_index], what, ERRORS if rule is AXES else rule)
        return None
    if dc.same_storage(want, x[1]):
        # Every tensor in the index is a 0-d int64 tensor, which is an integer: a view.
        got = x[0][d_index]
        dc.check_view(got, want, what, root=x, dd=dd, rule=LIST)
        return got, want
    if parts:
        check_parts(dd, x, d_index, t_index, what)
    result = dc.both(lambda: x[0][d_index], lambda: x[1][t_index], what, rule)
    got, want = result
    if isinstance(got, dd.Tensor) and tuple(got.shape) != tuple(want.shape):
        dc.check(got, want, what, dd=dd, exact=True, rule=AXES)
    dc.check(got, want, what, dd=dd, exact=True, rule=rule)
    check.that(
        got is not x[0] and got._storage is not x[0]._storage,
        f"shared storage after {what}: expected a new storage, got a view of the storage of {name}; {COPY}",
    )
    dc.check_fresh(got, what, COPY)
    home = x[0]._storage.device
    check.that(
        got._storage.device is home,
        f"device after {what}: expected the device of {name} ({home.name}), got {got._storage.device.name}; {COPY}",
    )
    return result


def record(view):
    return f"(shape {tuple(view.shape)}, offset {view.offset}, strides {tuple(view.strides)})"


def check_take(dd, dtype, source, shape, dst, positions):
    """`take(dst, src_buffer, positions)` on raw views. `dst` and `positions` are (flat, offset, strides)."""
    device = dd.PythonDevice()
    kind = dc.dyad_dtype(dd, dtype)
    src = device.upload(list(source), kind)
    out = device.upload(list(dst[0]), kind)
    where = device.upload(list(positions[0]), dd.int64)
    dst_view = dd.View(out, dst[1], tuple(shape), tuple(dst[2]))
    pos_view = dd.View(where, positions[1], tuple(shape), tuple(positions[2]))
    what = f"take(dst, src_buffer, positions) on {dtype} cells: dst {record(dst_view)}, positions {record(pos_view)}"
    try:
        returned = device.take(dst_view, src, pos_view)
    except NotImplementedError:
        raise
    except Exception as error:  # noqa: BLE001
        check.that(False, f"{what}: raised {type(error).__name__}: {error}; {KERNEL}")
    check.that(returned is None, f"{what}: a kernel returns None, got {returned!r}; {KERNEL}")
    want = list(dst[0])
    for index in itertools.product(*map(range, shape)):
        to = dst[1] + sum(i * s for i, s in zip(index, dst[2], strict=True))
        at = positions[0][positions[1] + sum(i * s for i, s in zip(index, positions[2], strict=True))]
        want[to] = source[at]
    got = device.download(out)
    check.that(
        repr(got) == repr(want),
        f"storage of dst after {what}: expected {want}, got {got}; {KERNEL}",
        f"storage of dst before   {list(dst[0])}\nsrc_buffer              {list(source)}\n"
        f"storage of positions    {list(positions[0])}\n",
    )
    check.that(
        repr(device.download(src)) == repr(list(source)) and device.download(where) == list(positions[0]),
        f"src_buffer and positions after {what}: a kernel changes only dst; {KERNEL}",
    )


S = slice(None)


@case("the kernel take on views with offsets and strides, for every dtype", public=True)
def take_kernel(ctx):
    dd = ctx.solution
    cells = [10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0]
    nines = [9.0] * 12
    where = [7, 0, 3, 3, 5, 1, 6, 2, 4, 0, 7, 7]
    for dtype, src, blank in [
        ("float32", cells, nines), ("float64", [v / 8 for v in cells], nines),
        ("int64", [2**60 + int(v) for v in cells], [9] * 12),
        ("bool", [True, False, False, True, True, False, True, False], [True] * 6 + [False] * 6),
    ]:  # fmt: skip
        check_take(dd, dtype, src, (6,), (blank, 0, (1,)), (where, 0, (1,)))
        check_take(dd, dtype, src, (2, 3), (blank, 0, (3, 1)), (where, 0, (3, 1)))
        # positions walked by their own strides: transposed, stepped with an offset, one cell under every index.
        check_take(dd, dtype, src, (2, 3), (blank, 0, (3, 1)), (where, 0, (1, 2)))
        check_take(dd, dtype, src, (2, 2), (blank, 0, (2, 1)), (where, 3, (5, 2)))
        check_take(dd, dtype, src, (2, 3), (blank, 0, (3, 1)), (where, 4, (0, 0)))
        check_take(dd, dtype, src, (2, 3), (blank, 0, (3, 1)), (where, 1, (0, 4)))
        # dst written through its own record: an offset, a transposed layout, cells left alone.
        check_take(dd, dtype, src, (2, 3), (blank, 2, (1, 3)), (where, 0, (3, 1)))
        check_take(dd, dtype, src, (3, 2), (blank, 1, (4, 2)), (where, 2, (2, 5)))
        check_take(dd, dtype, src, (2, 1, 2), (blank, 5, (4, 9, 2)), (where, 0, (6, 1, 1)))
        # One element, and none.
        check_take(dd, dtype, src, (), (blank, 7, ()), (where, 4, ()))
        check_take(dd, dtype, src, (0, 3), (blank, 0, (3, 1)), (where, 0, (3, 1)))
        check_take(dd, dtype, src, (2, 0), (blank, 0, (1, 1)), (where, 0, (1, 1)))


class Refused(Exception):
    """An exception class of the test's own, to see that `_checked_index` raises what it is given."""


@case("_checked_index and _axis_positions, the two helpers that the lesson on gather also calls", public=True)
def helpers(ctx):
    dd = ctx.solution
    rule = (
        "_checked_index(index, size, dim, error, wrap=False) returns an int64 tensor of the "
        "shape of index with every element in [0, size): with wrap an element i in [-size, 0) "
        "becomes i + size, without it a negative element is out of range; it raises error(...) "
        "for a dtype that is not int64 and for an element out of range"
    )
    for data, size, wrap, ok in [
        ([0, 2, 1], 3, True, True), ([0, 2, 1], 3, False, True), ([-1, 0, -3, 2], 3, True, True),
        ([[-1, 0], [1, -4]], 4, True, True), ([-1, 0], 3, False, False), ([0, 3], 3, True, False),
        ([0, 3], 3, False, False), ([-4, 0], 3, True, False), ([[2], [5]], 5, False, False),
        ([], 3, True, True), ([], 0, False, True), ([0], 0, True, False), ([[4, 4, 4]], 5, False, True),
        ([-5, 4], 5, True, True), ([-1], 1, True, True), ([-6, 4], 5, True, False),
    ]:  # fmt: skip
        index = dd.tensor(data, dtype=dd.int64)
        for error in (IndexError, RuntimeError, Refused):
            what = f"_checked_index(dd.tensor({data}), {size}, 0, {error.__name__}, wrap={wrap})"
            try:
                got = dd._checked_index(index, size, 0, error, wrap=wrap)
            except NotImplementedError:
                raise
            except Exception as raised:  # noqa: BLE001
                check.that(not ok, f"{what}: expected a tensor, got {type(raised).__name__}: {raised}; {rule}")
                check.that(type(raised) is error, f"{what}: expected {error.__name__}, got {type(raised).__name__}; {rule}")
                continue
            check.that(ok, f"{what}: expected {error.__name__}, got a result; {rule}")
            want = torch.tensor(data, dtype=torch.int64)
            dc.check(got, torch.where(want < 0, want + size, want), what, dd=dd, exact=True, rule=rule)
    for dtype, data in [("float32", [0.0, 1.0]), ("bool", [True, False]), ("float64", [1.0])]:
        index = dd.tensor(data, dtype=dc.dyad_dtype(dd, dtype))
        what = f"_checked_index(a {dtype} tensor, 3, 0, Refused)"
        try:
            dd._checked_index(index, 3, 0, Refused)
        except NotImplementedError:
            raise
        except Refused:
            pass
        except Exception as raised:  # noqa: BLE001
            check.that(False, f"{what}: expected Refused, got {type(raised).__name__}; {rule}")
        else:
            check.that(False, f"{what}: expected Refused, got a result; {rule}")
    # A strided index tensor is checked through its own record.
    wide = dd.tensor([[0, 9, 1, 9], [2, 9, -1, 9]], dtype=dd.int64)[:, ::2].mT
    got = dd._checked_index(wide, 3, 1, IndexError, wrap=True)
    dc.check(got, torch.tensor([[0, 2], [1, 2]]), "_checked_index of a strided index tensor [[0, 2], [1, -1]] with size 3, wrap=True", dd=dd, exact=True, rule=rule)
    rule = (
        "_axis_positions(size, stride, axis, ndim, device) is the int64 tensor "
        "arange(size) * stride with ndim axes: size at axis and 1 everywhere else"
    )
    device = dc.opaque_device(dd)
    for size, stride, axis, ndim in [(4, 3, 0, 1), (4, 3, 1, 3), (3, 20, 0, 3), (5, 0, 2, 3), (1, 7, 1, 2), (0, 2, 0, 2), (2, 1, 3, 4)]:
        what = f"_axis_positions({size}, {stride}, {axis}, {ndim}, device)"
        shape = [1] * ndim
        shape[axis] = size
        want = (torch.arange(size) * stride).reshape(shape)
        for target in (dd._find_device(None), device):
            got = dd._axis_positions(size, stride, axis, ndim, target)
            dc.check(got, want, what, dd=dd, exact=True, rule=rule)
            check.that(got._storage.device is target, f"device of {what}: expected the device that was passed; {rule}")


@case("the statement's examples: positions by arithmetic, and where the index axes land", public=True)
def worked_example(ctx):
    dd = ctx.solution
    x = dc.pair(dd, dc.nest(list(range(12)), (3, 4)), "int64")  # dd.arange(12).view(3, 4)
    for items, rule in [
        ((Ix([0, 2]), Ix([1, 3])), POSITIONS), ((S, Ix([3, 0])), POSITIONS), ((Ix([2, 2, 0]),), POSITIONS),
        ((Ix([-1]), S), WRAP), ((Ix([[0], [2]]), Ix([1, 3])), AXES), ((1, Ix([0, 0, 3])), POSITIONS),
        ((Ix(1), Ix([0, 0, 3])), LIST),
    ]:  # fmt: skip
        pick(dd, x, items, rule)
    turned = (x[0].mT, x[1].mT)
    pick(dd, turned, (Ix([0, 2]), Ix([1, 2])), POSITIONS, name="x.mT")
    pick(dd, (x[0][1:, ::2], x[1][1:, ::2]), (S, Ix([1, 0, 1])), POSITIONS, name="x[1:, ::2]")
    # The table of shapes: y has four axes, i has shape (6,) and k shape (6,).
    rng = random.Random(7)
    y = make(dd, rng, (2, 3, 4, 5), "int64")
    i, j, k = Ix([0, 2, 1, 1, 0, 2]), Ix([3, 0, 0, 1, 2, 3]), Ix([4, 0, 0, 1, 2, 3])
    pick(dd, y, (S, i, j), name="y")  # adjacent: (2, 6, 5)
    pick(dd, y, (S, i, S, k), name="y")  # separated: (6, 2, 4)
    pick(dd, y, (S, i, 0, k), name="y")  # an integer does not separate: (2, 6)
    pick(dd, y, (0, S, j), name="y")  # one index tensor: (3, 6, 5)
    pick(dd, y, (S, i, None, j), name="y")  # None separates: (6, 2, 1, 5)
    pick(dd, y, (S, i, Ellipsis, k), name="y")  # `...` covers axis 2 and separates: (6, 2, 4)
    pick(dd, y, (S, i, Ellipsis, j, k), name="y")  # `...` covers no axis: (2, 6)
    pick(dd, y, (Ix([[1], [0]]), Ix([2, 0, 1])), name="y")  # broadcast to (2, 3): (2, 3, 4, 5)


@case("where the index axes land: adjacent, separated by a slice or None, next to an integer or ...", public=True)
def result_axes(ctx):
    dd = ctx.solution
    rng = random.Random(ctx.seed)
    i = Ix([1, 0, 2, 2, 0, 1])  # for an axis of size 3
    j = Ix([3, 3, 0, 1, 2, 0])  # for an axis of size 4
    k = Ix([4, 0, 2, 2, 1, 3])  # for an axis of size 5
    h = Ix([1, 1, 0, 1, 0, 0])  # for an axis of size 2
    column, row = Ix([[1], [0]]), Ix([1, 2, 0])  # broadcast to (2, 3)
    indexes = [
        # one index tensor stays where its axis was
        (h,), (S, i), (S, S, j), (S, S, S, k), (Ellipsis, k), (h, Ellipsis), (S, i, Ellipsis),
        # adjacent
        (h, i), (S, i, j), (S, S, j, k), (h, i, j), (S, i, j, k), (h, i, j, k), (Ellipsis, j, k), (h, i, Ellipsis),
        # `...` between index tensors separates them only when it covers an axis
        (h, Ellipsis, i, j, k), (h, i, Ellipsis, j, k), (h, i, j, Ellipsis, k), (S, i, Ellipsis, j, k), (0, i, Ellipsis, j, k),
        (h, i, Ellipsis, k), (S, i, Ellipsis, k), (0, i, Ellipsis, k), (h, Ellipsis, j, k), (1, Ellipsis, i, j, k),
        # separated by an axis taken whole
        (h, S, j), (h, S, S, k), (S, i, S, k), (h, i, S, k), (h, S, j, k), (h, Ellipsis, k), (h, slice(1, None), j),
        # an integer removes its axis and does not separate
        (h, 1, j), (S, i, 2, k), (h, 0, 3, k), (1, i, j), (1, S, j), (h, S, 2), (0, i, S, k), (S, 2, j, k), (-1, S, S, k),
        # None adds an axis, which separates like any axis taken whole
        (None, h), (h, None), (h, None, i), (S, i, None, j), (None, h, i), (h, i, None), (Ellipsis, None, k), (h, None, S, j),
        # slices with starts and steps beside index tensors
        (slice(1, None), i), (h, slice(None, None, 2)), (S, slice(1, None), j, slice(None, None, 2)), (slice(0, 1), i, slice(1, 3), k),
        # index tensors of several shapes, broadcast against each other
        (column, row), (S, column, row), (column, S, row), (S, S, Ix([[3], [1]]), Ix([4, 0, 2])), (Ix([[0, 1]]), Ix([[2], [0], [1]])),
        (Ix([1]), i), (Ix([[[1]]]), S, j), (Ix([[0], [1]]), Ix([[2, 0, 1]]), Ix([3, 1, 0]), Ix([[4], [2]])),
    ]  # fmt: skip
    for layout in ("plain", "strided"):
        y = make(dd, rng, (2, 3, 4, 5), "float32", layout=layout)
        for items in indexes:
            ran = pick(dd, y, items)
            check.that(ran is not None, f"the test is wrong: PyTorch refuses y[{build(dd, items)[2]}]")


@case("sources that are views: positions use the offset and strides of the view", public=True)
def strided_sources(ctx):
    dd = ctx.solution
    rng = random.Random(ctx.seed)
    for shape in [(4,), (3, 5), (1, 5), (3, 1), (2, 3, 4), (1, 3, 4), (2, 1, 4), (2, 3, 1)]:
        for dtype in NAMES:
            x = make(dd, rng, shape, dtype, layout="strided")
            n = shape[-1]
            last = Ix([rng.randrange(-n, n) for _ in range(7)])
            first = Ix([[rng.randrange(-shape[0], shape[0])] for _ in range(6)])
            pick(dd, x, (Ellipsis, last), POSITIONS)
            pick(dd, x, (first,), POSITIONS)
            if len(shape) > 1:
                pick(dd, x, (first, Ellipsis, last), POSITIONS)
                pick(dd, x, (first, slice(None, None, 2)), POSITIONS)
    # Views made by expand, a transpose, a slice with a step, and a 0-d source with None.
    base = make(dd, rng, (1, 4), "float32")
    wide = (base[0].expand(3, 4), base[1].expand(3, 4))
    pick(dd, wide, (Ix([2, 0, 0, 1]), Ix([3, 3, 0, 1])), POSITIONS, name="b.expand(3, 4)")
    pick(dd, wide, (S, Ix([[3, 0], [1, 1]])), POSITIONS, name="b.expand(3, 4)")
    x = make(dd, rng, (3, 5), "int64")
    for (d, t), name in [((x[0].mT, x[1].mT), "x.mT"), ((x[0][::2, 1:], x[1][::2, 1:]), "x[::2, 1:]"), ((x[0][1], x[1][1]), "x[1]")]:
        pick(dd, (d, t), (Ix([1, 0, 1, 1]),), POSITIONS, name=name)
        pick(dd, (d, t), (Ellipsis, Ix([-1, 1])), POSITIONS, name=name)
    scalar = dc.pair(dd, 2.5)
    pick(dd, scalar, (None, Ix([0, 0, -1])), POSITIONS, name="s")


@case("negative and empty index tensors, and a 0-d int64 tensor as an integer", public=True)
def negatives_and_scalars(ctx):
    dd = ctx.solution
    rng = random.Random(ctx.seed)
    x = make(dd, rng, (3, 4, 5), "float32", layout="strided")
    none = Ix([])
    for items in [
        (Ix([-1, -3]), S, Ix([-5, 4])), (Ix([-3, 2, -1]),), (S, Ix([[-4], [3]]), Ix([-1, -5, 0])), (Ellipsis, Ix([-1])),
        (none,), (S, none), (Ix([[], []]),), (none, none, S), (Ix([[]]), Ix([[0], [1]])),
        (Ix(1), Ix([0, 1])), (Ix([0, 1]), Ix(2)), (Ix(-1), S, Ix([4, 0])), (Ix([2, 0]), Ix(-2), Ix(0)), (Ix(0), Ix([3, 1])),
        (Ix(1),), (Ix(-1), Ix(2)), (S, Ix(0), None),
    ]:  # fmt: skip
        scalar_only = all(not (isinstance(item, Ix) and shape_of(item.data)) for item in items)
        has_scalar = any(isinstance(item, Ix) and not shape_of(item.data) for item in items)
        pick(dd, x, items, LIST if has_scalar or scalar_only else WRAP)
    # Not in a tuple: one tensor.
    d, t = x
    what = f"x[dd.tensor([2, 0, 2])] with x = {text(t)}"
    got, want = dc.both(lambda: d[dd.tensor([2, 0, 2])], lambda: t[torch.tensor([2, 0, 2])], what, POSITIONS)
    dc.check(got, want, what, dd=dd, exact=True, rule=POSITIONS)
    dc.check_fresh(got, what, COPY)


@case("errors: dtypes, indices out of range, shapes that do not broadcast, an index on another device", public=True)
def errors(ctx):
    dd = ctx.solution
    rng = random.Random(ctx.seed)
    x = make(dd, rng, (2, 3, 4), "float32")
    pair, triple = Ix([0, 1]), Ix([0, 1, 2])
    for items in [
        (S, Ix([3])), (S, Ix([-4])), (Ix([2]),), (Ix([0, -3]),), (S, S, Ix([[0, 4]])), (Ix([0, 1, 5]), S),
        (1, Ix([3])), (S, slice(1, None), Ix([4])), (S, Ix([0, 1]), Ix([4, 0])),
        (Ix([0.0], "float32"),), (Ix([1.0, 0.0], "float64"), S), (S, Ix([[0.0]], "float32")),
        (pair, triple), (S, pair, Ix([0, 1, 2, 3])), (Ix([[0, 1, 1]]), S, pair),
        (pair, pair, pair, pair), (pair, S, S, S, pair), (pair, 0, 0, 0), (Ellipsis, pair, pair, pair, pair),
    ]:  # fmt: skip
        ran = pick(dd, x, items)
        _, _, shown = build(dd, items)
        check.that(ran is None, f"the test is wrong: PyTorch accepts x[{shown}]")
    # An index that reaches the cell after the view, inside the storage: it must be refused, not read.
    y = make(dd, rng, (3, 4), "int64")
    row = (y[0][1], y[1][1])
    for items in [(Ix([4]),), (Ix([0, -5]),), (Ix([7]),)]:
        ran = pick(dd, row, items, WRAP, name="y[1]")
        check.that(ran is None, "the test is wrong: PyTorch accepts an index out of range")
    for items in [(S, Ix([4])), (Ix([3]), S), (Ix([0]), Ix([-5]))]:
        ran = pick(dd, y, items, WRAP, name="y")
        check.that(ran is None, "the test is wrong: PyTorch accepts an index out of range")
    # An index tensor on another device than x. PyTorch moves an index from the CPU; dyad raises.
    other = dc.opaque_device(dd)
    far = make(dd, rng, (3, 4), "int64", other)
    for label, call in [
        ("x[i] with x on the python device and the int64 tensor i on another", lambda: y[0][dd.tensor([0, 2], device=other)]),
        ("x[:, i] with x on the python device and the int64 tensor i on another", lambda: y[0][:, dd.tensor([[1], [3]], device=other)]),
        ("x[i, k] with x and i on one device and k on another", lambda: far[0][dd.tensor([0, 2], device=other), dd.tensor([1, 3])]),
        ("x[i] with x on another device and the int64 tensor i on the python device", lambda: far[0][dd.tensor([0, 2])]),
    ]:
        try:
            got = call()
        except NotImplementedError:
            raise
        except RuntimeError:
            continue
        except Exception as error:  # noqa: BLE001
            check.that(False, f"{label}: expected RuntimeError, got {type(error).__name__}: {error}; {DEVICE}")
        check.that(False, f"{label}: expected RuntimeError, got {got.tolist()}; {DEVICE}")


@case("never a view: one index, every index, and a result that is written to")
def never_a_view(ctx):
    dd = ctx.solution
    rng = random.Random(ctx.seed)
    x = make(dd, rng, (3, 4), "float32")
    for items in [(Ix([1]),), (Ix([0, 1, 2]),), (Ix([0, 1, 2]), S), (S, Ix([0, 1, 2, 3])), (Ix([[1]]), Ix([2])),
                  (Ix([1]), S), (Ix([2]), slice(1, 2))]:  # fmt: skip
        pick(dd, x, items, COPY)
    # Writing an element of the result leaves x alone.
    before = x[0].tolist()
    picked = x[0][dd.tensor([0, 1, 2])]
    picked[1, 2] = 99.0
    check.that(
        x[0].tolist() == before,
        f"x after `r = x[dd.tensor([0, 1, 2])]; r[1, 2] = 99.0`: expected x unchanged, got x[1, 2] = {x[0][1, 2].item()}; {COPY}",
    )
    version = x[0]._storage._version
    x[0][dd.tensor([2, 0])]
    check.that(x[0]._storage._version == version, f"the version of x after x[dd.tensor([2, 0])]: reading writes nothing; {COPY}")


def later(dd, x, make_index, shown):
    """An index of the next lesson: NotImplementedError with no message, or PyTorch's result."""
    what = f"x[{shown}] with x = {text(x[1])}"
    for label, call in [(what, lambda: x[0][make_index(dd)]), (f"_split_index(x, index) for {what}", lambda: dd._split_index(x[0], make_index(dd)))]:
        try:
            got = call()
        except NotImplementedError as error:
            said = error.args[0] if error.args else None
            check.that(
                not error.args,
                f"{label}: expected NotImplementedError with no message, got one that says {said!r}; {LATER}",
            )
            continue
        except Exception as error:  # noqa: BLE001
            check.that(False, f"{label}: expected NotImplementedError until the next lesson is written, got {type(error).__name__}: {error}; {LATER}")
        if label is what:
            dc.check(got, x[1][make_index(torch)], what, dd=dd, exact=True, rule=LATER)


@case("masks, Python bools, lists, and tuples: NotImplementedError for now, PyTorch's result afterward", public=True)
def later_paths(ctx):
    dd = ctx.solution
    x = dc.pair(dd, dc.nest([float(p) for p in range(12)], (3, 4)))
    for shown, make_index in [
        ("dd.tensor([True, False, True])", lambda m: (m.tensor([True, False, True]),)),
        (":, dd.tensor([True, False, True, True])", lambda m: (S, m.tensor([True, False, True, True]))),
        ("x > 5", lambda m: (m.tensor([[False] * 4, [False, False, True, True], [True] * 4]),)),
        ("dd.tensor(True)", lambda m: (m.tensor(True),)),
        ("True", lambda m: (True,)),
        ("True, dd.tensor([0, 1])", lambda m: (True, m.tensor([0, 1]))),
        ("[0, 2]", lambda m: ([0, 2],)),
        ("dd.tensor([0, 2]), [1, 3]", lambda m: (m.tensor([0, 2]), [1, 3])),
        (":, (3, 0)", lambda m: (S, (3, 0))),
        ("[]", lambda m: ([],)),
        ("[True, False, True]", lambda m: ([True, False, True],)),
    ]:
        later(dd, x, make_index, shown)
    dc.check(x[0], x[1], "x after indices that the next lesson handles", dd=dd, exact=True, rule=LATER)


def count_tensors(items):
    ints = sum(1 for item in items if isinstance(item, Ix) and shape_of(item.data))
    scalars = sum(1 for item in items if isinstance(item, Ix) and not shape_of(item.data))
    return ints, scalars


@case("on a device that counts calls: one take call, two reads per index tensor at most, no element of x read")
def kernel_calls(ctx):
    dd = ctx.solution
    device = dc.counting_device(dd)
    rng = random.Random(ctx.seed)
    x = make(dd, rng, (2, 3, 4), "float32", device, layout="strided")
    for items in [
        (Ix([1, 0, 1]),), (S, Ix([[2], [0]]), Ix([3, 1, 0])), (Ix([0, 1]), S, Ix([-1, 2])), (S, S, Ix([3, 0])),
        (Ix(1), Ix([2, 0]), S), (Ix([]),), (Ix([[1, 0], [0, 0]]), None, Ix([2, 2])), (Ix([-1, -2]), Ellipsis, Ix([[0], [3]])),
    ]:  # fmt: skip
        d_index, t_index, shown = build(dd, items, device)
        what = f"x[{shown}] with x = {text(x[1])}"
        tensors, scalars = count_tensors(items)
        device.reset()
        got = x[0][d_index]
        calls = dict(device.calls)
        reads, downloads = calls.get("read", 0), calls.get("download", 0)
        check.that(
            calls.get("take", 0) == 1 and calls.get("write", 0) == 0,
            f"device calls during {what}: expected one take call and no write, got take {calls.get('take', 0)}, "
            f"write {calls.get('write', 0)}; {COST}",
            f"{what}\n  all calls  {calls}\n",
        )
        check.that(
            reads <= 2 * tensors + scalars and downloads == 0,
            f"device calls during {what}: expected at most {2 * tensors + scalars} reads and no download, "
            f"got {reads} reads and {downloads} downloads; {COST}",
            f"{what}\n  all calls  {calls}\n",
        )
        check.that(
            isinstance(got, dd.Tensor) and got._storage.device is device,
            f"device after {what}: expected the device of x (counting); {COPY}",
        )
        dc.check(got, x[1][t_index], f"{what} on the counting device", exact=True, rule=AXES)


@case("indexing with tensors on a device with opaque buffers")
def devices(ctx):
    dd = ctx.solution
    device = dc.opaque_device(dd)
    rng = random.Random(ctx.seed)
    for dtype in NAMES:
        x = make(dd, rng, (2, 3, 4), dtype, device, layout="strided")
        for items in [
            (Ix([1, -1, 0]),), (S, Ix([[2], [0]]), Ix([3, 1, 0])), (Ix([0, 1]), S, Ix([-1, 2])), (S, S, Ix([3, 0])),
            (Ix(1), Ix([2, 0]), None), (Ellipsis, Ix([[0], [3]])), (Ix([1, 0]), Ellipsis, Ix([2, 2])),
        ]:  # fmt: skip
            pick(dd, x, items, device=device)


def random_index(rng, shape):
    """A random index with int64 tensors among integers, slices, None, and one `...`."""
    common = rng.choice([(), (6,), (7,), (6, 1), (1, 7), (6, 7)])
    items, axis, tensors = [], 0, 0
    while axis < len(shape):
        n = shape[axis]
        r = rng.random()
        if r < 0.45:
            sub = tuple(1 if rng.random() < 0.3 else size for size in common[rng.randint(0, len(common)) :])
            count = 1
            for size in sub:
                count *= size
            data = dc.nest([rng.randrange(-n, n) for _ in range(count)], sub)
            items.append(Ix(data))
            tensors += 1
        elif r < 0.6:
            items.append(rng.randrange(-n, n))
        else:
            start = rng.randint(0, n) if rng.random() < 0.3 else None
            items.append(slice(start, None, rng.choice([None, None, 1, 2])))
        if rng.random() < 0.1:
            items.append(None)
        axis += 1
    if tensors == 0:
        return random_index(rng, shape)
    if rng.random() < 0.3:
        cut = rng.randint(1, len(items))
        if any(isinstance(item, Ix) for item in items[:cut]):
            items = items[:cut] + ([Ellipsis] if rng.random() < 0.5 else [])
    elif rng.random() < 0.2:
        # `...` in the middle, where it covers the axes the cut items named, or none.
        cut = rng.randint(0, len(items))
        drop = rng.randint(0, min(2, len(items) - cut))
        kept = items[:cut] + [Ellipsis] + items[cut + drop :]
        if any(isinstance(item, Ix) for item in kept):
            items = kept
    return tuple(items)


@case("seeded random indices: int64 tensors among integers, slices, None, and ...")
def random_cases(ctx):
    dd = ctx.solution
    rng = random.Random(ctx.seed)
    for _ in range(160):
        shape = rng.choice([(4,), (3, 5), (2, 3, 4), (1, 3, 4), (2, 3, 4, 5), (3, 1, 2)])
        x = make(dd, rng, shape, rng.choice(NAMES), layout=rng.choice(["plain", "strided"]))
        pick(dd, x, random_index(rng, shape))

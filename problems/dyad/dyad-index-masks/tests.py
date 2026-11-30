"""Tests for dyad-index-masks, a lesson of the chain `dyad` (the computing group).

`x[index]` with bool masks, Python bools, lists, and tuples in the index is run on the
same tensor in dyad and in PyTorch and compared exactly on shape, dtype, and values. The
result must be a new contiguous tensor that owns a storage of exactly its elements, on
the device of `x`.

The two functions of the lesson and the one it extends are also called directly, on
every index that PyTorch accepts, before the result is compared, so that a failure
names the part that went wrong:

    _list_index      the dtype and the values of the tensor a list stands for
    _expand_masks    the view (x, or x with a new axis for each 0-d mask) and the items,
                     in which each mask is replaced by the columns of its nonzero()
    _split_index     as in dyad-index-tensors, for the rewritten index

One outcome is written here and not taken from PyTorch: a mask on another device than
`x` raises RuntimeError (PyTorch moves an index tensor from the CPU).

PyTorch warns that a list as the whole index which it reads as a tuple is deprecated.
The warnings are silenced: PyTorch 2.15 still reads them that way, and so does the
given `_index_tuple`.

Which case is written for which mutant:
    mask_read_as_integers                 worked_example, masks
    mask_shape_not_checked                errors
    none_counts_as_an_axis                masks
    mask_after_ellipsis_starts_early      masks
    bool_is_the_integer_one               worked_example, python_bools
    zero_d_mask_adds_no_axis              worked_example, python_bools
    float_list_refused                    worked_example, lists
    bool_list_is_integers                 worked_example, lists
    empty_list_is_float                   lists
    mask_downloaded_per_axis              kernel_calls
"""

import random
import warnings

import torch

from learnai.judge import case, check
from learnai.kit import dyadcheck as dc

warnings.filterwarnings("ignore", message="Using a non-tuple sequence")

NAMES = ("float32", "float64", "int64", "bool")

COPY = (
    "indexing with a mask or a list never returns a view: the result is a new contiguous "
    "tensor that owns a storage of exactly its elements, with the dtype and device of x"
)
MASK = (
    "a bool mask with k axes covers k axes of the same sizes, starting at the axis an "
    "integer in its place would index, and stands for k int64 index tensors: the columns "
    "of mask.nonzero(); it is not read as the integers 0 and 1"
)
ZERO_D = (
    "a 0-d mask or a Python bool covers no axis: x gets a new axis of size 1 where the "
    "mask would start, and the mask counts as a mask of shape (1,) over it, so x[True] has "
    "the elements of x[None] and x[False] has none"
)
LIST = (
    "a list or a tuple inside the index is an index tensor: a bool mask when it holds "
    "nothing but bools, else an int64 tensor (a float is truncated toward zero, a bool "
    "beside a number counts as 0 or 1, an empty list is int64)"
)
WHOLE = (
    "the given _index_tuple reads the index before your code runs: a short list that "
    "holds a sequence, a slice, None, `...`, or a tensor is a tuple of items, and any "
    "other list is one index tensor"
)
EXPAND = (
    "_expand_masks(t, index) returns (view, items): each list or tuple replaced by "
    "_list_index of it, each mask by the k columns of its nonzero(), every other item "
    "unchanged, and the view is t with a new axis of size 1 for each 0-d mask"
)
SPLIT = (
    "_split_index(t, index) is _split_index of what _expand_masks returns: the view "
    "t[basic] and one entry per axis of it, an in-range int64 index tensor or None"
)
ERRORS = (
    "indexing raises IndexError for a mask whose sizes differ from the axes it covers, "
    "for a mask that covers more axes than x has left, and for an element of a list out "
    "of range; a list that dd.tensor refuses raises what dd.tensor raises"
)
DEVICE = (
    "a mask on another device than x raises RuntimeError, as _common_device does; dyad "
    "does not move an index tensor between devices"
)
COST = (
    "a mask costs one download, inside its nonzero(), and it is the only download in "
    "indexing; each int64 index tensor that the rewritten index holds costs at most two "
    "reads; the elements are gathered by one take kernel call and no element of x is read"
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


def torch_list(item):
    """The torch tensor a list or a tuple inside an index stands for."""
    flat = [item]
    while any(isinstance(v, (list, tuple)) for v in flat):
        flat = [w for v in flat for w in (v if isinstance(v, (list, tuple)) else [v])]
    if flat and all(isinstance(v, bool) for v in flat):
        return torch.tensor(item)
    return torch.tensor(item, dtype=torch.int64)


def is_mask(item):
    return isinstance(item, torch.Tensor) and item.dtype == torch.bool


def covered(item):
    if item is None or item is Ellipsis:
        return 0
    return item.dim() if is_mask(item) else 1


def expected_expand(x_t, t_index):
    """PyTorch's reading of masks, bools, and lists: a view of x and an index of int64 tensors."""
    items = []
    for item in t_index:
        if isinstance(item, (list, tuple)):
            item = torch_list(item)
        elif isinstance(item, bool):
            item = torch.tensor(item)
        items.append(item)
    view, out, axis, expanded = x_t, [], 0, False
    for position, item in enumerate(items):
        if item is Ellipsis and not expanded:
            axis = view.dim() - sum(covered(later) for later in items[position:])
            expanded = True
        if not is_mask(item):
            out.append(item)
            axis += covered(item)
            continue
        if item.dim() == 0:
            view = view.unsqueeze(axis)
            item = item.reshape(1)
        columns = item.nonzero()
        out.extend(columns[:, k] for k in range(item.dim()))
        axis += item.dim()
    return view, tuple(out)


def expected_split(view_t, items_t):
    """For an index of int64 tensors: PyTorch's view for the basic part, and per axis of it
    the wrapped index tensor or None."""
    basic, pending = [], []
    for item in items_t:
        if isinstance(item, torch.Tensor) and item.dim() > 0:
            basic.append(slice(None))
            pending.append(item)
        else:
            basic.append(int(item) if isinstance(item, torch.Tensor) else item)
            pending.append(None)
    source = view_t[tuple(basic)]
    named = sum(1 for item in basic if item is not None and item is not Ellipsis)
    entries, axis = [None] * source.dim(), 0
    for item, entry in zip(basic, pending, strict=True):
        if item is Ellipsis:
            axis += view_t.dim() - named
        elif item is None or isinstance(item, slice):
            if entry is not None:
                size = source.shape[axis]
                entries[axis] = torch.where(entry < 0, entry + size, entry)
            axis += 1
    return source, entries


def same_item(got, want, dd):
    if isinstance(want, torch.Tensor):
        return isinstance(got, dd.Tensor) and got.dtype is dd.int64 and got.tolist() == want.tolist()
    if isinstance(got, dd.Tensor):
        return False
    return type(got) is type(want) and got == want


def shown_item(item):
    if hasattr(item, "tolist"):
        return f"tensor({item.tolist()})"
    return "..." if item is Ellipsis else repr(item)


def check_parts(dd, x, d_index, t_index, what, rule):
    """`_expand_masks` and `_split_index` on an index that PyTorch accepts."""
    view_t, items_t = expected_expand(x[1], t_index)
    check.that(
        torch.equal(view_t[items_t], x[1][t_index]),
        f"the test is wrong: its reading of {what} is not PyTorch's",
    )
    try:
        expanded = dd._expand_masks(x[0], d_index)
    except NotImplementedError:
        raise
    except Exception as error:  # noqa: BLE001
        why = rule if rule in (MASK, ZERO_D, LIST) else EXPAND
        check.that(False, f"_expand_masks(x, index) for {what}: raised {type(error).__name__}: {error}; {why}")
    check.that(
        isinstance(expanded, tuple) and len(expanded) == 2 and isinstance(expanded[1], (tuple, list)),
        f"_expand_masks(x, index) for {what}: expected a pair (view, items), got {type(expanded).__name__}; {EXPAND}",
    )
    view, items = expanded
    label = f"the view of _expand_masks(x, index) for {what}"
    if view_t.dim() != x[1].dim():
        dc.check_view(view, view_t, label, root=x, dd=dd, rule=ZERO_D)
    else:
        dc.check_view(view, view_t, label, dd=dd, rule=EXPAND)
        check.that(view._storage is x[0]._storage, f"{label}: expected a view of the storage of x; {EXPAND}")
    ok = len(items) == len(items_t) and all(same_item(g, w, dd) for g, w in zip(items, items_t, strict=True))
    check.that(
        ok,
        f"the items of _expand_masks(x, index) for {what}: expected ({', '.join(map(shown_item, items_t))}), "
        f"got ({', '.join(map(shown_item, items))}); {rule if rule in (MASK, ZERO_D, LIST) else EXPAND}",
    )
    source_t, entries_t = expected_split(view_t, items_t)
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
    kinds = ["None" if e is None else "a tensor" for e in entries_t]
    got_kinds = ["None" if e is None else "a tensor" for e in entries]
    check.that(
        got_kinds == kinds,
        f"the entries of _split_index(x, index) for {what}: expected one per axis of the view, "
        f"[{', '.join(kinds)}], got [{', '.join(got_kinds)}]; {SPLIT}",
    )
    for axis, (entry, want) in enumerate(zip(entries, entries_t, strict=True)):
        if want is not None:
            dc.check(entry, want, f"entry {axis} of _split_index(x, index) for {what}", dd=dd, exact=True, rule=SPLIT)


def pick(dd, x, items, rule=None, name="x", device=None, parts=True):
    """`x[items]` in both libraries. Returns the pair, or None when both raise."""
    d_index, t_index, shown = build(dd, items, device)
    what = f"{name}[{shown}] with {name} = {text(x[1])}"
    rule = rule or MASK
    try:
        x[1][t_index]
    except Exception:  # noqa: BLE001
        dc.both(lambda: x[0][d_index], lambda: x[1][t_index], what, ERRORS if rule in (MASK, LIST, ZERO_D) else rule)
        return None
    if parts:
        check_parts(dd, x, d_index, t_index, what, rule)
    result = dc.both(lambda: x[0][d_index], lambda: x[1][t_index], what, rule)
    got, want = result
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


S = slice(None)


def B(*flags):
    """A 1-D bool mask."""
    return Ix(list(flags), "bool")


@case("the statement's examples: a mask is the columns of its nonzero, a list is a tensor", public=True)
def worked_example(ctx):
    dd = ctx.solution
    x = dc.pair(dd, dc.nest(list(range(12)), (3, 4)), "int64")  # dd.arange(12).view(3, 4)
    r, c = B(True, False, True), B(False, True, True, False)
    above = Ix([[False] * 4, [False] * 4, [False, False, True, True]], "bool")  # x > 9
    for items, rule in [
        ((above,), MASK), ((r,), MASK), ((S, c), MASK), ((r, slice(1, None)), MASK), ((r, c), MASK),
        ((r, [1, 3]), MASK), (([0, 2],), LIST), (([1.7],), LIST), (([True, False, True],), LIST),
        ((True,), ZERO_D), ((False,), ZERO_D), ((Ix(True, "bool"),), ZERO_D),
    ]:  # fmt: skip
        pick(dd, x, items, rule)
    # The check of the statement: a mask over an axis of size 2 is not the integers 1 and 0.
    y = dc.pair(dd, dc.nest(list(range(10)), (2, 5)), "int64")
    pick(dd, y, (B(True, False),), MASK, name="y")
    pick(dd, y, ([True, False],), MASK, name="y")
    # A mask made by a comparison of the tensor itself.
    got, want = x[0][x[0] > 9], x[1][x[1] > 9]
    dc.check(got, want, "x[x > 9] with x = dd.arange(12).view(3, 4)", dd=dd, exact=True, rule=MASK)
    dc.check_fresh(got, "x[x > 9]", COPY)


@case("bool masks with one or more axes, at any place in the index", public=True)
def masks(ctx):
    dd = ctx.solution
    rng = random.Random(ctx.seed)

    def flags(*shape):
        n = 1
        for size in shape:
            n *= size
        return Ix(dc.nest([rng.random() < 0.5 for _ in range(n)], shape), "bool")

    for layout in ("plain", "strided"):
        x = make(dd, rng, (2, 3, 4), "float32", layout=layout)
        for items in [
            (flags(2),), (flags(2, 3),), (flags(2, 3, 4),), (S, flags(3)), (S, S, flags(4)), (S, flags(3, 4)),
            (Ellipsis, flags(4)), (Ellipsis, flags(3, 4)), (Ellipsis, flags(3), S), (flags(2), Ellipsis, flags(4)),
            (flags(2), S, flags(4)), (flags(2), 1), (1, flags(3)), (1, flags(3, 4)), (flags(2, 3), Ix([0, 3, 1])),
            (Ix([[1], [0]]), flags(3)), (flags(2), None), (None, flags(2)), (None, S, flags(3)), (S, flags(3), slice(1, None)),
            (B(True, True), B(False, True, True)), (B(False, False),), (Ix([[False] * 3] * 2, "bool"), S), (S, B(True, True, True)),
            (Ix(1), flags(3)), (flags(2), Ix(-1), slice(None, None, 2)),
        ]:  # fmt: skip
            pick(dd, x, items, MASK)
    # A mask made by a comparison of the tensor itself, on a view.
    x = make(dd, rng, (3, 5), "float32", layout="strided")
    for (d, t), name in [(x, "x"), ((x[0].mT, x[1].mT), "x.mT")]:
        for threshold in (0, 99, -99):
            got, want = d[d > threshold], t[t > threshold]
            what = f"{name}[{name} > {threshold}] with {name} = {text(t)}"
            dc.check(got, want, what, dd=dd, exact=True, rule=MASK)
            dc.check_fresh(got, what, COPY)
    # A mask that is itself a strided view.
    wide = make(dd, rng, (4, 5), "bool", layout="strided")
    y = make(dd, rng, (5, 4), "int64")
    for label, d_index, t_index in [
        ("m.mT", wide[0].mT, wide[1].mT),
        (":, m[:, 0]", (S, wide[0][:, 0]), (S, wide[1][:, 0])),
        ("m[0]", wide[0][0], wide[1][0]),
    ]:
        got, want = y[0][d_index], y[1][t_index]
        dc.check(got, want, f"y[{label}] with y of shape (5, 4) and a strided bool tensor m of shape (4, 5)", dd=dd, exact=True, rule=MASK)


@case("lists and tuples inside the index: masks, integers, floats, empty lists", public=True)
def lists(ctx):
    dd = ctx.solution
    rng = random.Random(ctx.seed)
    rule = (
        "_list_index(item, device) is a bool tensor for a list that holds nothing but bools, "
        "at any depth, and an int64 tensor for every other list: a float is truncated toward "
        "zero, a bool beside a number is 0 or 1, and an empty list is int64"
    )
    other = dc.opaque_device(dd)
    for item in [
        [0, 2], (0, 2), [[0, 1], [2, 2]], [-1, -3], [], [[], []], [1.0], [1.5], [2.7], [-0.5], [-1.9], [0, 1.0],
        [True, 1], [1, True], [False, 2.5], [True], [True, False, True], [False, False], [[True], [False]],
        [[0.0, 1.0], [2.9, 0]], ((1, 0), (2, 2)), [(True, False), (False, False)],
    ]:  # fmt: skip
        want = torch_list(item)
        for device in (dd._find_device(None), other):
            what = f"_list_index({item!r}, device)"
            try:
                got = dd._list_index(item, device)
            except NotImplementedError:
                raise
            except Exception as error:  # noqa: BLE001
                check.that(False, f"{what}: raised {type(error).__name__}: {error}; {rule}")
            dc.check(got, want, what, dd=dd, exact=True, rule=rule)
            check.that(got._storage.device is device, f"device of {what}: expected the device that was passed; {rule}")
    x = make(dd, rng, (3, 4, 5), "float32", layout="strided")
    for items in [
        ([0, 2],), ([0, 2], [1, 3]), (S, [3, 0, 0]), ((0, 2),), ((0, 2), (1, 3)), (1, (2, 0)), ([[0, 1], [2, 2]],),
        ([-1, -3], S, [-5, 4]), (Ellipsis, [-1]), ([],), (S, []), ([], [], S), ([[]], Ix([[0], [1]])),
        (Ix(1), [0, 1]), ([0, 1], Ix(2)), (Ix(-1), S, [4, 0]), ([2, 0], Ix(-2), Ix(0)),
        ([True, False, True],), (S, [False, True, True, False]), ([True, False, True], [1, 2]),
        ([1.0],), ([1.5],), ([2.7], S), ([-0.5], [-1.0]), (S, [0, 1.0]), ([True, 1],), ([1, True], [3.9, 0]),
        ([[0.0, 1.0], [2.9, 0]],), (0, [1.2, 3.999]), ([1, 0], Ellipsis, [[1], [2], [3]]),
    ]:  # fmt: skip
        pick(dd, x, items, LIST)


@case("a Python bool and a 0-d mask: a new axis of size 1 that the mask keeps or empties", public=True)
def python_bools(ctx):
    dd = ctx.solution
    rng = random.Random(ctx.seed)
    yes, no = Ix(True, "bool"), Ix(False, "bool")
    for layout in ("plain", "strided"):
        x = make(dd, rng, (3, 4), "float32", layout=layout)
        for items in [
            (True,), (False,), (yes,), (no,), (True, [0, 1]), ([0, 1], True), (0, True), (S, True), (True, True),
            (True, False), (True, 0), (None, True), (Ellipsis, True), (True, Ellipsis), (Ellipsis, True, 0),
            (Ellipsis, False, slice(1, None)), ([0, 1], False), (yes, Ix([[0], [1]])), (0, 1, True), (0, 1, True, True),
            (S, True, [0, 1]), ([0, 1], S, True), (True, S, [0, 1]), ([0, 1], True, S), (B(True, False, True), True),
            (True, B(True, False, True)), (S, no, Ix([0, 3])), (S, yes), (yes, S, S), (0, yes, 1),
        ]:  # fmt: skip
            pick(dd, x, items, ZERO_D)
    # x[True] is not x[1]: the bool is a mask, whatever the sizes are.
    y = make(dd, rng, (2, 5), "int64")
    for items in [(True,), (False,), (S, True), (True, 1)]:
        pick(dd, y, items, ZERO_D, name="y")
    scalar = dc.pair(dd, 2.5)
    for items in [(True,), (False,), (yes,), (True, None)]:
        pick(dd, scalar, items, ZERO_D, name="s")


@case("a list as the whole index: one index tensor, or a tuple of items by the given _index_tuple", public=True)
def whole_index(ctx):
    dd = ctx.solution
    rng = random.Random(ctx.seed)
    x = make(dd, rng, (3, 4), "float32", layout="strided")
    d, t = x
    table = [
        ("[0, 1]", lambda m: [0, 1]), ("[[0, 1]]", lambda m: [[0, 1]]), ("[[[0, 1]]]", lambda m: [[[0, 1]]]),
        ("[[0, 1], [1, 2]]", lambda m: [[0, 1], [1, 2]]), ("([[0, 1]],)", lambda m: ([[0, 1]],)),
        ("[slice(None), [0, 1]]", lambda m: [slice(None), [0, 1]]), ("[0, [1, 2]]", lambda m: [0, [1, 2]]),
        ("[[0], [1, 2]]", lambda m: [[0], [1, 2]]), ("[None, [0, 1]]", lambda m: [None, [0, 1]]),
        ("[..., [0, 1]]", lambda m: [Ellipsis, [0, 1]]), ("[dd.tensor(0), dd.tensor(1)]", lambda m: [m.tensor(0), m.tensor(1)]),
        ("[dd.tensor([0, 1])]", lambda m: [m.tensor([0, 1])]), ("[dd.tensor([0, 1]), 2]", lambda m: [m.tensor([0, 1]), 2]),
        ("[[]]", lambda m: [[]]), ("[[True, False, True]]", lambda m: [[True, False, True]]),
        ("[[0, 1], [1.0, 2]]", lambda m: [[0, 1], [1.0, 2]]), ("[1.0]", lambda m: [1.0]), ("[1.5, 0]", lambda m: [1.5, 0]),
        ("[True, False, True]", lambda m: [True, False, True]), ("[0, 1, 2, 0]", lambda m: [0, 1, 2, 0]),
        ("[2, -1]", lambda m: [2, -1]), ("[[0]] * 32", lambda m: [[0]] * 32), ("[0] * 32", lambda m: [0] * 32),
        ("[dd.tensor([True, False, True]), [1, 3]]", lambda m: [m.tensor([True, False, True]), [1, 3]]),
    ]  # fmt: skip
    for shown, make_index in table:
        what = f"x[{shown}] with x = {text(t)}"
        result = dc.both(lambda: d[make_index(dd)], lambda: t[make_index(torch)], what, WHOLE)  # noqa: B023
        if result is None:
            continue
        dc.check(result[0], result[1], what, dd=dd, exact=True, rule=WHOLE)
        if dc.same_storage(result[1], t):
            dc.check_view(result[0], result[1], what, root=x, dd=dd, rule=WHOLE)  # every item is an integer
        else:
            dc.check_fresh(result[0], what, COPY)


@case("errors: a mask of the wrong sizes or over too many axes, a list out of range or that is no tensor", public=True)
def errors(ctx):
    dd = ctx.solution
    rng = random.Random(ctx.seed)
    x = make(dd, rng, (2, 3, 4), "float32")
    nan, inf = float("nan"), float("inf")
    for items in [
        (B(True, False, True),), (S, B(True, False)), (Ix([[True] * 4] * 2, "bool"),), (S, S, B(True, True, True)),
        (Ix([[True] * 3] * 2, "bool"), B(True, True, True)), (Ix([[[True] * 4] * 3] * 2, "bool"), 0), (B(True, True, True, True), S),
        (S, S, S, B(True)), (0, 0, 0, B(True)), (Ellipsis, B(True, True, True)), (Ellipsis, B(True, True, True, True), 0),
        (B(True, True), Ellipsis, B(True, True, True)), (S, Ix([[True] * 3] * 3, "bool")), (B(),), (S, B(False)),
        ([True, False, True],), (S, [True, False]), ([[True, False]],),
        (S, [0, 3]), ([2],), ([0, -3],), ([7],), (S, [1.0, 3.5]), ([-3.5],),
        ([nan],), ([inf],), (S, [0, -inf]), ([[0, 1], [2]],), (([0, 1], [2]),),
        (0, 0, 0, 0, True), ([0, 1], [0, 1, 2]), (B(True, True), [0, 1, 2]),
    ]:  # fmt: skip
        ran = pick(dd, x, items, ERRORS)
        _, _, shown = build(dd, items)
        check.that(ran is None, f"the test is wrong: PyTorch accepts x[{shown}]")
    # A mask on another device than x. PyTorch moves an index from the CPU; dyad raises.
    other = dc.opaque_device(dd)
    y = make(dd, rng, (3, 4), "int64")
    far = make(dd, rng, (3, 4), "int64", other)
    for label, call in [
        ("x[m] with x on the python device and the mask m on another", lambda: y[0][dd.tensor([True, False, True], device=other)]),
        ("x[:, m] with x on another device and the mask m on the python device", lambda: far[0][:, dd.tensor([True, False, True, True])]),
        ("x[m] with x on the python device and the 0-d mask m on another", lambda: y[0][dd.tensor(True, device=other)]),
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


@case("never a view: a mask of all True, a list of every row, and a result that is written to")
def never_a_view(ctx):
    dd = ctx.solution
    rng = random.Random(ctx.seed)
    x = make(dd, rng, (3, 4), "float32")
    for items in [(B(True, True, True),), (Ix([[True] * 4] * 3, "bool"),), ([0, 1, 2], S), ([2], slice(1, 2)), ((0, 1, 2),), (True,), (S, [1])]:
        pick(dd, x, items, COPY)
    before = x[0].tolist()
    for label, index in [("x[x == x]", x[0] == x[0]), ("x[[0, 1, 2]]", [0, 1, 2]), ("x[True]", True)]:
        picked = x[0][index]
        picked.fill_(99.0)
        check.that(
            x[0].tolist() == before,
            f"x after `r = {label}; r.fill_(99.0)`: expected x unchanged, got {x[0].tolist()}; {COPY}",
        )
    version = x[0]._storage._version
    x[0][x[0] > 0]
    check.that(x[0]._storage._version == version, f"the version of x after x[x > 0]: reading writes nothing; {COPY}")


def budget(items):
    """(masks, the int64 index tensors of the rewritten index, 0-d int64 tensors)."""
    masks = tensors = scalars = 0
    for item in items:
        if isinstance(item, bool):
            masks, tensors = masks + 1, tensors + 1
        elif isinstance(item, Ix) and item.dtype == "bool":
            masks, tensors = masks + 1, tensors + max(1, len(shape_of(item.data)))
        elif isinstance(item, (list, tuple)):
            as_torch = torch_list(item)
            if as_torch.dtype == torch.bool:
                masks, tensors = masks + 1, tensors + as_torch.dim()
            else:
                tensors += 1
        elif isinstance(item, Ix):
            if shape_of(item.data):
                tensors += 1
            else:
                scalars += 1
    return masks, tensors, scalars


@case("on a device that counts calls: one download per mask, two reads per index tensor at most, one take")
def kernel_calls(ctx):
    dd = ctx.solution
    device = dc.counting_device(dd)
    rng = random.Random(ctx.seed)
    x = make(dd, rng, (2, 3, 4), "float32", device, layout="strided")
    mask = Ix([[True, False, True], [False, True, True]], "bool")
    for items in [
        (mask,), (mask, Ix([0, 3, 1, 2])), (S, B(True, False, True), [1, 2]), (B(True, True), S, B(False, True, True, False)),
        (S, S, [3, 0]), ([],), ([1, 0], [2, 2]), (True,), (S, False), (Ix(1), B(False, True, True)),
        (Ix([[[True] * 4] * 3] * 2, "bool"),), ([True, False],), (B(False, False),),
    ]:  # fmt: skip
        d_index, t_index, shown = build(dd, items, device)
        what = f"x[{shown}] with x = {text(x[1])}"
        masks, tensors, scalars = budget(items)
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
            downloads == masks,
            f"device calls during {what}: expected {masks} download{'s' if masks != 1 else ''} (one per mask), got {downloads}; {COST}",
            f"{what}\n  all calls  {calls}\n",
        )
        check.that(
            reads <= 2 * tensors + scalars,
            f"device calls during {what}: expected at most {2 * tensors + scalars} reads, got {reads}; {COST}",
            f"{what}\n  all calls  {calls}\n",
        )
        check.that(
            isinstance(got, dd.Tensor) and got._storage.device is device,
            f"device after {what}: expected the device of x (counting); {COPY}",
        )
        dc.check(got, x[1][t_index], f"{what} on the counting device", exact=True, rule=MASK)


@case("masks and lists on a device with opaque buffers")
def devices(ctx):
    dd = ctx.solution
    device = dc.opaque_device(dd)
    rng = random.Random(ctx.seed)
    for dtype in NAMES:
        x = make(dd, rng, (2, 3, 4), dtype, device, layout="strided")
        for items in [
            (Ix([[True, False, True], [False, True, True]], "bool"),), (1, B(True, False, True), [1, 2]), (S, S, [3, 0]),
            ([1, -1], S, (0, 2)), (True, S), (S, Ix(False, "bool")), (Ellipsis, B(True, False, False, True)), ([1.5], [2.5]),
        ]:  # fmt: skip
            pick(dd, x, items, device=device)


def special_item(item):
    """Whether an item is one this lesson adds: a mask, a Python bool, or a list."""
    return isinstance(item, (list, bool)) or (isinstance(item, Ix) and item.dtype == "bool")


def random_index(rng, shape):
    """A random index with masks, bools, lists, or int64 tensors among integers, slices, None, and `...`."""
    common = rng.choice([(), (6,), (7,), (6, 1), (1, 7), (6, 7)])
    use_mask = rng.random() < 0.5
    items, axis, special = [], 0, 0
    while axis < len(shape):
        n = shape[axis]
        r = rng.random()
        if r < 0.45 and not use_mask:
            sub = tuple(1 if rng.random() < 0.3 else size for size in common[rng.randint(0, len(common)) :])
            count = 1
            for size in sub:
                count *= size
            data = dc.nest([rng.randrange(-n, n) for _ in range(count)], sub)
            if len(sub) == 1 and rng.random() < 0.6:
                items.append([v + rng.choice([0, 0, 0.25]) if v >= 0 else v for v in data] if rng.random() < 0.3 else data)
                special += 1
            else:
                items.append(Ix(data))
        elif r < 0.45 and special == 0:
            span = rng.randint(1, min(2, len(shape) - axis))
            spans = shape[axis : axis + span]
            count = 1
            for size in spans:
                count *= size
            flags = dc.nest([rng.random() < 0.5 for _ in range(count)], spans)
            items.append(flags if rng.random() < 0.3 else Ix(flags, "bool"))
            special += 1
            axis += span - 1
        elif r < 0.6:
            items.append(rng.randrange(-n, n))
        else:
            start = rng.randint(0, n) if rng.random() < 0.3 else None
            items.append(slice(start, None, rng.choice([None, None, 1, 2])))
        if rng.random() < 0.1:
            items.append(None)
        if rng.random() < 0.12:
            items.append(rng.choice([True, True, False, Ix(True, "bool")]))
            special += 1
        axis += 1
    if special == 0:
        return random_index(rng, shape)
    if rng.random() < 0.3:
        cut = rng.randint(1, len(items))
        if any(special_item(item) for item in items[:cut]):
            items = items[:cut] + ([Ellipsis] if rng.random() < 0.5 else [])
    return tuple(items)


@case("seeded random indices: masks, bools, and lists among integers, slices, None, and ...")
def random_cases(ctx):
    dd = ctx.solution
    rng = random.Random(ctx.seed)
    for _ in range(160):
        shape = rng.choice([(4,), (3, 5), (2, 3, 4), (1, 3, 4), (2, 3, 4, 5), (3, 1, 2)])
        x = make(dd, rng, shape, rng.choice(NAMES), layout=rng.choice(["plain", "strided"]))
        pick(dd, x, random_index(rng, shape))

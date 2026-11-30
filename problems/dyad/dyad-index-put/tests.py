"""Tests for dyad-index-put, a lesson of the chain `dyad` (the computing group).

Every write is run on the same tensor in dyad and in PyTorch. What is compared depends
on whether PyTorch defines the result:

    x[index] = value, scatter_   The cells that the index names are computed by PyTorch from
                                 a tensor that holds its own storage positions
                                 (`arange(n).as_strided(...)[index]`, `.gather(dim, index)`).
                                 A cell named once must hold its value. A cell named several
                                 times must hold one of the values sent to it: PyTorch
                                 documents the choice as undefined. Every other cell of the
                                 storage must be unchanged. When no cell repeats, x is also
                                 compared with PyTorch's x.
    scatter_add_, index_add_     x is compared with PyTorch's x exactly, with values whose
                                 sums are exact in any order.

Both must raise for the same inputs, and a call that raises must leave the storage and
`_version` as they were. The kernels `put` and `put_add` are called directly with `View`
records over buffers of the python device; there `put` must keep the last value, which is
dyad's device contract.

Inputs left out, because the library does not follow PyTorch on them (reported for a
code fix): accumulating writes on bool tensors, a written tensor that shares storage
with x, a value tensor with more axes than x[index], a src with another number of axes
than index, a number as src of scatter_add_, an index of index_add_ that is not 1-D, an
index without elements that would be refused if it had some, 0-d tensors, values that
are not numbers or tensors, and an expanded x under `x[index] = value`.

Which case is written for which mutant:
    put_keeps_the_first, put_ignores_src_strides, put_ignores_position_strides  put_kernels
    put_add_does_not_wrap                                                  put_kernels
    put_add_overwrites, index_add_writes_once, scatter_add_overwrites      worked_example, repeated
    setitem_writes_a_copy, setitem_value_not_broadcast                     worked_example, assignment
    scatter_uses_all_of_src                                                worked_example, scatters
    index_add_along_axis_zero                                              index_adds
    setitem_casts_a_tensor, index_add_shape_not_checked                    errors
    scatter_into_expanded_accepted, checks_after_writing                   errors
    version_not_raised, scatter_returns_none                               versions_and_views
    writes_on_the_host                                                     kernel_calls
"""

import itertools
import random

import torch

from learnai.judge import case, check
from learnai.kit import dyadcheck as dc

NAMES = ("float32", "float64", "int64", "bool")
SUMS = ("float32", "float64", "int64")  # the dtypes of the accumulating writes

WRITE = (
    "x[index] = value writes into the storage of x at the positions that x[index] reads; a "
    "number is cast to the dtype of x, a tensor is expanded to the shape of x[index]; no "
    "other cell changes"
)
REPEAT = (
    "where a plain write (x[index] = value, scatter_) names one cell several times, the "
    "cell ends up with one of the values sent to it"
)
ADD = (
    "an accumulating write (scatter_add_, index_add_, the kernel put_add) adds every value "
    "to its cell: a cell that the index names several times takes all of them"
)
SCATTER = (
    "scatter_(dim, index, src) writes src[i0, ..., ik] to the element of x that "
    "gather(dim, index) reads at (i0, ..., ik); of a tensor src only the corner with the "
    "shape of index is used, and a number is written to every position"
)
INDEX_ADD = (
    "index_add_(dim, index, source) adds slice i of source along dim to slice index[i] of "
    "x: the cells that x.index_select(dim, index) reads"
)
KERNEL = (
    "the put kernel sets dst_buffer[positions[i]] = src[i] for every index i in row-major "
    "order, walking positions and src each by its own offset and strides; a position is "
    "used as it is, a repeated position keeps the value written last, and no other cell changes"
)
KERNEL_ADD = (
    "the put_add kernel adds src[i] to dst_buffer[positions[i]] for every index i, walking "
    "positions and src each by its own offset and strides; a repeated position takes every "
    "value, and an int64 sum outside the range of int64 wraps around"
)
BEFORE = (
    "a write checks everything before it writes: a call that raises leaves the storage and "
    "_version as they were"
)
VERSION = (
    "a write that succeeds raises the storage's _version by 1, once per operation and also "
    "when the index names no cell; scatter_, scatter_add_, and index_add_ return x itself"
)
ERRORS = (
    "x[index] = value raises IndexError where x[index] does, and RuntimeError for a tensor "
    "value of another dtype or of a shape that does not expand to the shape of x[index]"
)
SCATTER_ERRORS = (
    "scatter_ and scatter_add_ raise IndexError for a dim out of range, and RuntimeError "
    "when index and x differ in the number of axes, when index is larger than x off dim or "
    "larger than src on any axis, when the dtype of index is not int64 or an element is "
    "outside [0, size), when src has another dtype, and when x has a stretched axis"
)
ADD_ERRORS = (
    "index_add_ raises IndexError for a dim out of range, and RuntimeError when len(index) "
    "is not source.shape[dim], when source has another dtype or another size off dim, when "
    "the dtype of index is not int64 or an element is outside [0, size), and when x has a "
    "stretched axis"
)
COST = (
    "each write is one put or put_add kernel call, with no single-element write and, "
    "without a mask in the index, no download"
)


class Ix:
    """An index tensor to build in both libraries: int64 unless `dtype` says otherwise."""

    def __init__(self, data, dtype="int64"):
        self.data, self.dtype = data, dtype

    def text(self):
        if self.dtype == "bool":
            return f"mask{shape_of(self.data)}"
        return f"tensor({self.data})" if self.dtype == "int64" else f"tensor({self.data}, dtype={self.dtype})"


class Val:
    """A value tensor to build in both libraries, with the dtype of x unless `dtype` is given."""

    def __init__(self, data, dtype=None):
        self.data, self.dtype = data, dtype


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


def name_of(t):
    return str(t.dtype).removeprefix("torch.")


def build_value(dd, value, like, device=None):
    """The dyad value, the torch value, and how the value is written."""
    if isinstance(value, Val):
        dtype = value.dtype or name_of(like)
        d, t = dc.pair(dd, value.data, dtype, device)
        shown = f"a {dtype} tensor of shape {tuple(t.shape)}" if t.numel() > 6 else f"tensor({t.tolist()}, {dtype})"
        return d, t, shown
    if isinstance(value, tuple):
        return value[0], value[1], f"a {name_of(value[1])} tensor of shape {tuple(value[1].shape)}"
    return value, value, repr(value)


def numbers(rng, n, dtype):
    """Distinct values where the dtype allows it, in quarters, so that sums are exact."""
    if dtype == "bool":
        return [rng.random() < 0.5 for _ in range(n)]
    start = rng.randint(-20, 20)
    order = list(range(start, start + n))
    rng.shuffle(order)
    return order if dtype == "int64" else [v / 4 for v in order]


def make(dd, rng, shape, dtype="float32", device=None, layout="strided"):
    build_pair = dc.random_pair if layout == "plain" else dc.strided_pair
    return build_pair(dd, rng, tuple(shape), dtype, device, draw=numbers)


def below(size):
    """A `draw` for index tensors: elements in [0, size)."""
    return lambda rng, n, dtype: [rng.randrange(size) for _ in range(n)]


def text(x):
    if x.dim() == 0:
        return f"a 0-d {name_of(x)} tensor"
    return f"({name_of(x)}, shape {tuple(x.shape)}, strides {tuple(x.stride())}, offset {x.storage_offset()})"


def storage(d):
    """The whole storage under a dyad tensor, as a list."""
    return d._storage.device.download(d._storage.buffer)


def cells_of(x):
    """A torch tensor laid out like `x` whose elements are their own storage positions."""
    d, t = x
    return torch.arange(d._storage.size).as_strided(tuple(t.shape), tuple(t.stride()), t.storage_offset())


def resync(x):
    """Give torch's x the elements that dyad's x holds, after a write whose result PyTorch leaves open."""
    x[1].copy_(torch.tensor(x[0].tolist(), dtype=x[1].dtype))


def check_unchanged(x, before, version, what):
    got = storage(x[0])
    check.that(
        repr(got) == repr(before),
        f"storage of x after {what} raised: expected it unchanged; {BEFORE}",
        f"{what}\n  storage before  {before}\n  storage after   {got}\n",
    )
    check.that(
        x[0]._version == version,
        f"_version of x after {what} raised: expected {version}, got {x[0]._version}; {BEFORE}",
    )


def same(a, b):
    return type(a) is type(b) and a == b


def check_cells(x, before, cells, values, what, rule):
    """After a plain write. `cells` holds the position each value went to, `values` the values.

    Returns whether some cell was named more than once.
    """
    sent = {}
    flat = values.expand(cells.shape).reshape(-1).tolist()
    for position, value in zip(cells.reshape(-1).tolist(), flat, strict=True):
        sent.setdefault(position, []).append(value)
    got = storage(x[0])
    repeated = False
    for position, old in enumerate(before):
        now = got[position]
        options = sent.get(position)
        if options is None:
            if same(now, old):
                continue
            message = (
                f"storage cell {position} after {what}: the index does not name it, expected it "
                f"unchanged ({old!r}), got {now!r}; {rule}"
            )
        elif all(same(v, options[0]) for v in options):
            if same(now, options[0]):
                continue
            message = f"storage cell {position} after {what}: expected {options[0]!r}, got {now!r}; {rule}"
        else:
            repeated = True
            if any(same(now, v) for v in options):
                continue
            shown = ", ".join(sorted({repr(v) for v in options}))
            message = (
                f"storage cell {position} after {what}: the index names it {len(options)} times, "
                f"expected one of the values sent to it ({shown}), got {now!r}; {REPEAT}"
            )
        check.that(False, message, f"{what}\n  storage before  {before}\n  storage after   {got}\n")
    return repeated


def check_outside(x, before, what, rule):
    """The cells of the storage that x does not cover are as they were."""
    covered = set(cells_of(x).reshape(-1).tolist())
    got = storage(x[0])
    for position, old in enumerate(before):
        if position not in covered and not same(got[position], old):
            check.that(
                False,
                f"storage cell {position} after {what}: x does not cover it, expected it unchanged "
                f"({old!r}), got {got[position]!r}; {rule}",
                f"{what}\n  storage before  {before}\n  storage after   {got}\n",
            )


def both(d_call, t_call, what, rule, error_rule):
    """Run both writes. Returns dyad's result in a tuple, or None when both raise the same kind.

    A failure names `rule` when PyTorch accepts the write and `error_rule` when it refuses.
    """
    refused = None
    try:
        t_call()
    except Exception as error:  # noqa: BLE001
        refused = error
    try:
        result = d_call()
    except NotImplementedError:
        raise
    except Exception as error:  # noqa: BLE001
        raised = f"{type(error).__name__}: {error}"
        check.that(refused is not None, f"{what}: expected a result, got {raised}; {rule}")
        kind = dc.error_kind(refused)
        check.that(
            isinstance(error, kind),
            f"{what}: expected {kind.__name__}, got {type(error).__name__}; {error_rule}",
            f"{what}\n  PyTorch raises {type(refused).__name__}: {' '.join(str(refused).split())[:200]}\n  dyad raises {raised}\n",
        )
        return None
    if refused is not None:
        kind = dc.error_kind(refused)
        check.that(
            False,
            f"{what}: expected {kind.__name__}, got a result; {error_rule}",
            f"{what}\n  PyTorch raises {type(refused).__name__}: {' '.join(str(refused).split())[:200]}\n",
        )
    return (result,)


def finish_plain(dd, x, before, version, cells, values, what, rule):
    repeated = check_cells(x, before, cells, values, what, rule)
    check.that(
        x[0]._version == version + 1,
        f"_version of x after {what}: expected {version + 1}, got {x[0]._version}; {VERSION}",
    )
    if repeated:
        resync(x)
    else:
        dc.check(x[0], x[1], what, dd=dd, exact=True, rule=rule)


def assign(dd, x, items, value, rule=WRITE, name="x", device=None):
    """`x[items] = value` in both libraries. Returns False when both raise."""
    d_index, t_index, shown = build(dd, items, device)
    d_value, t_value, value_text = build_value(dd, value, x[1], device)
    what = f"`{name}[{shown}] = {value_text}` with {name} = {text(x[1])}"
    before, version = storage(x[0]), x[0]._version
    try:
        cells = cells_of(x)[t_index]
    except Exception:  # noqa: BLE001
        cells = None

    def d_store():
        x[0][d_index] = d_value

    def t_store():
        x[1][t_index] = t_value

    if both(d_store, t_store, what, rule, ERRORS) is None:
        check_unchanged(x, before, version, what)
        return False
    values = t_value if isinstance(t_value, torch.Tensor) else torch.tensor(t_value).to(x[1].dtype)
    finish_plain(dd, x, before, version, cells, values, what, rule)
    return True


def scatter(dd, x, dim, index, src, rule=SCATTER, name="x", device=None):
    """`x.scatter_(dim, index, src)` in both libraries. Returns False when both raise."""
    d_src, t_src, src_text = build_value(dd, src, x[1], device)
    what = f"`{name}.scatter_({dim}, index, {src_text})` with {name} = {text(x[1])} and index = {index_text(index[1])}"
    before, version = storage(x[0]), x[0]._version
    ran = both(
        lambda: x[0].scatter_(dim, index[0], d_src), lambda: x[1].scatter_(dim, index[1], t_src), what,
        rule, SCATTER_ERRORS,
    )  # fmt: skip
    if ran is None:
        check_unchanged(x, before, version, what)
        return False
    check.that(ran[0] is x[0], f"the result of {what}: expected x itself, got another object; {VERSION}")
    cells = cells_of(x).gather(dim, index[1])
    if isinstance(t_src, torch.Tensor):
        values = t_src[tuple(slice(0, n) for n in index[1].shape)]
    else:
        values = torch.tensor(t_src).to(x[1].dtype)
    finish_plain(dd, x, before, version, cells, values, what, rule)
    return True


def index_text(t):
    if t.numel() <= 8 and t.is_contiguous():
        return f"tensor({t.tolist()})" if t.dtype == torch.int64 else f"tensor({t.tolist()}, {name_of(t)})"
    return text(t)


def accumulate(dd, x, method, dim, index, src, rule=ADD, name="x", device=None):
    """`x.scatter_add_(...)` or `x.index_add_(...)` in both libraries. Returns False when both raise."""
    d_src, t_src, src_text = build_value(dd, src, x[1], device)
    what = f"`{name}.{method}({dim}, index, {src_text})` with {name} = {text(x[1])} and index = {index_text(index[1])}"
    before, version = storage(x[0]), x[0]._version
    because = rule if rule is not ADD else f"{ADD}; {SCATTER if method == 'scatter_add_' else INDEX_ADD}"
    ran = both(
        lambda: getattr(x[0], method)(dim, index[0], d_src),
        lambda: getattr(x[1], method)(dim, index[1], t_src), what,
        because, SCATTER_ERRORS if method == "scatter_add_" else ADD_ERRORS,
    )  # fmt: skip
    if ran is None:
        check_unchanged(x, before, version, what)
        return False
    check.that(ran[0] is x[0], f"the result of {what}: expected x itself, got another object; {VERSION}")
    dc.check(x[0], x[1], what, dd=dd, exact=True, rule=because)
    check_outside(x, before, what, because)
    check.that(
        x[0]._version == version + 1,
        f"_version of x after {what}: expected {version + 1}, got {x[0]._version}; {VERSION}",
    )
    return True


def record(view):
    return f"(shape {tuple(view.shape)}, offset {view.offset}, strides {tuple(view.strides)})"


def wrap(value):
    return (value + 2**63) % 2**64 - 2**63


def check_kernel(dd, kernel, dtype, dst, shape, positions, src):
    """`put` or `put_add` on raw views. `positions` and `src` are (flat, offset, strides)."""
    device = dd.PythonDevice()
    kind = dc.dyad_dtype(dd, dtype)
    out = device.upload(list(dst), kind)
    where = device.upload(list(positions[0]), dd.int64)
    data = device.upload(list(src[0]), kind)
    pos_view = dd.View(where, positions[1], tuple(shape), tuple(positions[2]))
    src_view = dd.View(data, src[1], tuple(shape), tuple(src[2]))
    rule = KERNEL if kernel == "put" else KERNEL_ADD
    what = f"{kernel}(dst_buffer, positions, src) on {dtype} cells: positions {record(pos_view)}, src {record(src_view)}"
    state = (
        f"dst_buffer before       {list(dst)}\nstorage of positions    {list(positions[0])}\n"
        f"storage of src          {list(src[0])}\n"
    )
    try:
        returned = getattr(device, kernel)(out, pos_view, src_view)
    except NotImplementedError:
        raise
    except Exception as error:  # noqa: BLE001
        check.that(False, f"{what}: raised {type(error).__name__}: {error}; {rule}", state)
    check.that(returned is None, f"{what}: a kernel returns None, got {returned!r}; {rule}")
    want = list(dst)
    for index in itertools.product(*map(range, shape)):
        to = positions[0][positions[1] + sum(i * s for i, s in zip(index, positions[2], strict=True))]
        value = src[0][src[1] + sum(i * s for i, s in zip(index, src[2], strict=True))]
        if kernel == "put":
            want[to] = value
        else:
            want[to] = wrap(want[to] + value) if dtype == "int64" else want[to] + value
    got = device.download(out)
    check.that(repr(got) == repr(want), f"dst_buffer after {what}: expected {want}, got {got}; {rule}", state)
    check.that(
        device.download(where) == list(positions[0]) and repr(device.download(data)) == repr(list(src[0])),
        f"positions and src after {what}: a kernel changes only dst_buffer; {rule}",
    )


S = slice(None)


@case("the kernels put and put_add on views with offsets and strides, with repeated positions", public=True)
def put_kernels(ctx):
    dd = ctx.solution
    values = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0]
    where = [7, 0, 3, 3, 5, 1, 6, 2, 4, 0, 7, 7]
    for dtype, src, blank in [
        ("float32", [v / 4 for v in values], [0.5] * 8), ("float64", [v / 8 for v in values], [-1.0] * 8),
        ("int64", [2**40 + int(v) for v in values], [5] * 8),
        ("bool", [True, False, False, True, True, False, True, False, True, True, False, False], [False, True] * 4),
    ]:  # fmt: skip
        for kernel in ("put", "put_add") if dtype != "bool" else ("put",):
            check_kernel(dd, kernel, dtype, blank, (6,), (where, 0, (1,)), (src, 0, (1,)))
            check_kernel(dd, kernel, dtype, blank, (2, 3), (where, 0, (3, 1)), (src, 0, (3, 1)))
            # One position under every index: the cell takes six values.
            check_kernel(dd, kernel, dtype, blank, (2, 3), (where, 4, (0, 0)), (src, 0, (3, 1)))
            # src walked by its own strides: transposed, stepped with an offset, one cell under every index.
            check_kernel(dd, kernel, dtype, blank, (2, 3), (where, 0, (3, 1)), (src, 0, (1, 2)))
            check_kernel(dd, kernel, dtype, blank, (2, 2), (where, 0, (2, 1)), (src, 3, (5, 2)))
            check_kernel(dd, kernel, dtype, blank, (2, 3), (where, 0, (3, 1)), (src, 7, (0, 0)))
            # positions walked by their own strides.
            check_kernel(dd, kernel, dtype, blank, (2, 3), (where, 0, (1, 2)), (src, 0, (3, 1)))
            check_kernel(dd, kernel, dtype, blank, (3, 2), (where, 1, (4, 2)), (src, 2, (2, 5)))
            check_kernel(dd, kernel, dtype, blank, (2, 1, 2), (where, 5, (4, 9, 2)), (src, 0, (6, 1, 1)))
            # One element, and none.
            check_kernel(dd, kernel, dtype, blank, (), (where, 4, ()), (src, 9, ()))
            check_kernel(dd, kernel, dtype, blank, (0, 3), (where, 0, (3, 1)), (src, 0, (3, 1)))
    # An int64 sum outside the range wraps around, as in the binary kernel.
    big = 2**62
    check_kernel(dd, "put_add", "int64", [big, 1, -big], (4,), ([0, 0, 1, 2], 0, (1,)), ([big, big, 7, -big - 5], 0, (1,)))
    check_kernel(dd, "put_add", "int64", [2**63 - 1, -(2**63)], (2,), ([0, 1], 0, (1,)), ([1, -1], 0, (1,)))


def zeros23(dd, dtype="float32"):
    return dc.pair(dd, [[0, 0, 0], [0, 0, 0]], dtype)


@case("the statement's examples: a repeated index under a plain write and under an accumulating one", public=True)
def worked_example(ctx):
    dd = ctx.solution
    v = Val([[10.0, 20.0, 30.0], [1.0, 2.0, 3.0]])
    i = Ix([1, 1, 0])
    assign(dd, zeros23(dd), (S, i), v)
    accumulate(dd, zeros23(dd), "index_add_", 1, dc.pair(dd, [1, 1, 0], "int64"), v)
    accumulate(dd, zeros23(dd), "scatter_add_", 1, dc.pair(dd, [[1, 1, 0], [2, 0, 2]], "int64"), v)
    scatter(dd, zeros23(dd), 1, dc.pair(dd, [[2], [0]], "int64"), 7.0)
    accumulate(dd, zeros23(dd), "scatter_add_", 0, dc.pair(dd, [[1, 0, 1]], "int64"), v)
    assign(dd, zeros23(dd), (1, [0, 2]), 4)
    assign(dd, zeros23(dd), (Ix([True, False], "bool"),), Val([1.0, 2.0, 3.0]))
    accumulate(dd, zeros23(dd), "index_add_", 0, dc.pair(dd, [1, 1], "int64"), v)
    ran = assign(dd, zeros23(dd), (Ix([0, 0]),), Val([1, 2, 3], "int64"))
    check.that(not ran, "the test is wrong: PyTorch stores an int64 tensor in a float32 tensor")
    # The first sentences of the mental model, and the check.
    x = dc.pair(dd, [0.0, 0.0, 0.0])
    assign(dd, x, (Ix([0, 0, 2]),), Val([1.0, 2.0, 3.0]))
    x = dc.pair(dd, [0.0, 0.0, 0.0])
    accumulate(dd, x, "index_add_", 0, dc.pair(dd, [0, 0, 2], "int64"), Val([1.0, 2.0, 3.0]))
    d, t = dc.pair(dd, [0.0, 0.0, 0.0])
    di, ti = dc.pair(dd, [0, 0, 2], "int64")
    d[di] += 1
    t[ti] += 1
    dc.check(
        d, t, "`x[i] += 1` with x = dd.zeros(3) and i = dd.tensor([0, 0, 2])", dd=dd, exact=True,
        rule="x[i] += 1 is x[i] = x[i] + 1: a plain write of a copy, so a repeated index counts once",
    )  # fmt: skip
    # A mask made from x itself, and two index tensors.
    d, t = zeros23(dd)
    d[d == 0] = 5.0
    t[t == 0] = 5.0
    dc.check(d, t, "`x[x == 0] = 5.0` with x = dd.zeros(2, 3)", dd=dd, exact=True, rule=WRITE)
    assign(dd, zeros23(dd), (Ix([1, 0]), Ix([2, 2])), Val([8.0, 9.0]))


@case("x[index] = value: tensors, lists, and masks among integers and slices; numbers and tensors as values", public=True)
def assignment(ctx):
    dd = ctx.solution
    rng = random.Random(ctx.seed)
    mask = Ix([[True, False, True], [False, True, True]], "bool")
    for dtype in NAMES:
        number = {"float32": 1.5, "float64": -2.25, "int64": 7, "bool": True}[dtype]
        for layout in ("plain", "strided"):
            x = make(dd, rng, (2, 3, 4), dtype, layout=layout)

            def like(*shape, dtype=dtype):
                return dc.random_pair(dd, rng, shape, dtype, draw=numbers)

            for items, value in [
                ((Ix([1, 0]),), number), ((S, Ix([2, 0])), number), ((S, S, Ix([3, 1, 0])), number),
                ((Ix([0, 1]), Ix([2, 0])), number), ((Ix([[1], [0]]), S, Ix([3, 0, 1])), number),
                ((1, Ix([0, 2])), number), ((S, [0, 2], 1), number), ((Ellipsis, [3, 0]), number),
                ((Ix([-1]), S, Ix([-4, -1])), number), ((mask,), number), ((S, Ix([True, False, True], "bool")), number),
                ((Ix([1, 0]), None), number), (([],), number), ((Ix([1, 1, 0, 1]),), number),
                # tensors as values: the shape of x[index], and shapes that expand to it
                ((Ix([1, 0]),), like(2, 3, 4)), ((Ix([1, 0]),), like(3, 4)), ((Ix([1, 0]),), like(4)),
                ((Ix([1, 0]),), like(2, 1, 4)), ((Ix([1, 0]),), like(1)), ((Ix([1, 0]),), like()),
                ((S, Ix([2, 0])), like(2, 2, 4)), ((S, Ix([2, 0])), like(2, 1)), ((Ix([0, 1]), S, Ix([2, 0])), like(2, 3)),
                ((Ix([0, 1]), S, Ix([2, 0])), like(1, 3)), ((mask,), like(4, 4)), ((mask,), like(4)),
                ((1, [0, 2], slice(1, None)), like(2, 3)), (([],), like(3, 4)), ((S, S, Ix([[3], [1]])), like(1, 2, 1)),
                # a repeated index: one of the values stays
                ((Ix([1, 1, 0]),), like(3, 3, 4)), ((S, Ix([0, 0])), like(2, 2, 4)), ((Ix([0, 0, 0]), Ix([1, 1, 1])), like(3, 4)),
                ((S, S, Ix([[2, 2], [2, 0]])), like(2, 3, 2, 2)),
            ]:  # fmt: skip
                ran = assign(dd, x, items, value)
                check.that(ran, f"the test is wrong: PyTorch refuses x[{build(dd, items)[2]}] = value")
    # A number is cast to the dtype of x.
    for dtype, numbers_in in [("int64", [2.75, -2.75, True]), ("bool", [2, 0.5, 0]), ("float32", [3, True, 0.1])]:
        x = make(dd, rng, (3, 4), dtype)
        for k, number in enumerate(numbers_in):
            assign(dd, x, (Ix([k]), Ix([1, 3])), number)
    # Not in a tuple: one tensor, one list, one mask.
    d, t = make(dd, rng, (3, 4), "float32", layout="plain")
    d[dd.tensor([2, 0])] = 1.25
    t[torch.tensor([2, 0])] = 1.25
    d[[1]] = -3.5
    t[[1]] = -3.5
    d[dd.tensor([False, True, True])] = dd.tensor([4.0, 3.0, 2.0, 1.0])
    t[torch.tensor([False, True, True])] = torch.tensor([4.0, 3.0, 2.0, 1.0])
    dc.check(d, t, "x after x[dd.tensor([2, 0])] = 1.25, x[[1]] = -3.5, and x[mask] = a row", dd=dd, exact=True, rule=WRITE)


@case("a repeated index: a plain write keeps one of the values, an accumulating write adds them all", public=True)
def repeated(ctx):
    dd = ctx.solution
    rng = random.Random(ctx.seed)
    for dtype in SUMS:
        for layout in ("plain", "strided"):
            for dim in (0, 1, -1):
                x = make(dd, rng, (3, 4), dtype, layout=layout)
                size = x[1].shape[dim]
                # Every slice is named at least twice.
                picks = dc.pair(dd, [k % size for k in range(2 * size + 1)], "int64")
                shape = [3, 4]
                shape[dim] = 2 * size + 1
                source = dc.random_pair(dd, rng, shape, dtype, draw=numbers)
                accumulate(dd, x, "index_add_", dim, picks, source)
                index = dc.random_pair(dd, rng, shape, "int64", draw=below(size))
                accumulate(dd, x, "scatter_add_", dim, index, source)
                scatter(dd, x, dim, index, source, REPEAT)
                items = (S,) * (dim % 2) + (Ix(picks[1].tolist()),)
                assign(dd, x, items, source, REPEAT)
    # One cell takes every value, through each of the accumulating writes.
    x = dc.pair(dd, [[0.0, 0.0], [0.0, 0.0]])
    six = Val([[0.25, 0.5, 1.0, 2.0, 4.0, 8.0]])
    accumulate(dd, x, "scatter_add_", 1, dc.pair(dd, [[1, 1, 1, 1, 1, 1]], "int64"), six)
    x = dc.pair(dd, [0.0, 0.0])
    accumulate(dd, x, "index_add_", 0, dc.pair(dd, [1, 1, 1, 1, 1, 1], "int64"), Val([0.25, 0.5, 1.0, 2.0, 4.0, 8.0]))
    # The gradient of an embedding lookup: the row of token 3 is read twice and takes both.
    grad = dc.pair(dd, [[0.0, 0.0]] * 4)
    accumulate(dd, grad, "index_add_", 0, dc.pair(dd, [3, 1, 3], "int64"), Val([[1.0, 2.0], [10.0, 20.0], [100.0, 200.0]]), name="g")
    # An int64 sum outside the range wraps around.
    x = dc.pair(dd, [2**62, 1], "int64")
    accumulate(dd, x, "index_add_", 0, dc.pair(dd, [0, 0, 1], "int64"), Val([2**62, 2**62, 7]))


@case("scatter_ and scatter_add_ along every axis: an index smaller than x and than src, a number as src", public=True)
def scatters(ctx):
    dd = ctx.solution
    rng = random.Random(ctx.seed)
    for shape in [(5,), (3, 4), (1, 4), (3, 1), (2, 3, 4), (2, 1, 4)]:
        for dtype in NAMES if len(shape) < 3 else ("float32", "int64"):
            for dim in range(-len(shape), len(shape)):
                x = make(dd, rng, shape, dtype)
                size = shape[dim]
                # No cell twice: along dim, a sample without repeats in every line.
                index_shape = list(shape)
                index_shape[dim] = min(size, 2)
                lines = [rng.sample(range(size), index_shape[dim]) for _ in range(torch.zeros(shape).numel() // size)]
                moved = torch.tensor(lines).reshape([n for k, n in enumerate(shape) if k != dim % len(shape)] + [-1])
                t_index = moved.movedim(-1, dim % len(shape)).contiguous()
                index = (dd.tensor(t_index.tolist()), t_index)
                src_shape = [n + 1 for n in index_shape]
                scatter(dd, x, dim, index, dc.strided_pair(dd, rng, src_shape, dtype, draw=numbers))
                scatter(dd, x, dim, index, {"float32": 2.5, "float64": -0.75, "int64": 9, "bool": True}[dtype])
                # An index smaller than x on the other axes, with repeats along dim.
                small = [rng.randint(1, n) for n in shape]
                small[dim] = 3
                index = dc.strided_pair(dd, rng, small, "int64", draw=below(size))
                src = dc.random_pair(dd, rng, [n + rng.randint(0, 2) for n in small], dtype, draw=numbers)
                scatter(dd, x, dim, index, src)
                if dtype != "bool":
                    accumulate(dd, x, "scatter_add_", dim, index, src)
    x = make(dd, rng, (3, 4), "float32")
    # An index without elements writes nothing and still counts as a write.
    for index_shape, dim in [((3, 0), 1), ((0, 4), 0), ((0, 0), 1)]:
        index = dc.random_pair(dd, rng, index_shape, "int64")
        scatter(dd, x, dim, index, dc.random_pair(dd, rng, (3, 4), "float32", draw=numbers))
        scatter(dd, x, dim, index, 1.0)
        accumulate(dd, x, "scatter_add_", dim, index, dc.random_pair(dd, rng, (3, 4), "float32", draw=numbers))
    # A number is cast to the dtype of x.
    y = make(dd, rng, (2, 3), "int64")
    scatter(dd, y, 1, dc.pair(dd, [[2], [0]], "int64"), 2.75)
    scatter(dd, y, 0, dc.pair(dd, [[1, 0, 1]], "int64"), True)
    # _scatter is the front end of both.
    for kernel, method in (("put", "scatter_"), ("put_add", "scatter_add_")):
        d, t = make(dd, rng, (3, 4), "float32")
        index = dc.pair(dd, [[3, 0], [1, 1]], "int64")
        src = dc.random_pair(dd, rng, (2, 2), "float32", draw=numbers)
        what = f"_scatter({kernel!r}, x, 1, index, src) with index = [[3, 0], [1, 1]]"
        got = dd._scatter(kernel, d, 1, index[0], src[0])
        check.that(got is d, f"the result of {what}: expected the tensor that was passed; {SCATTER}")
        if method == "scatter_add_":
            dc.check(d, t.scatter_add_(1, index[1], src[1]), f"x after {what}", dd=dd, exact=True, rule=ADD)
        else:
            cells = cells_of((d, t)).gather(1, index[1])
            got = storage(d)
            check.that(
                got[cells[0, 0]] == src[1][0, 0].item() and got[cells[0, 1]] == src[1][0, 1].item()
                and got[cells[1, 0]] in (src[1][1, 0].item(), src[1][1, 1].item()),
                f"x after {what}: the values of src are not in the cells that the index names; {SCATTER}",
            )  # fmt: skip


@case("index_add_ along every axis, with repeated and missing slices and an index that is a view", public=True)
def index_adds(ctx):
    dd = ctx.solution
    rng = random.Random(ctx.seed)
    for shape in [(5,), (3, 4), (1, 4), (3, 1), (2, 3, 4), (2, 1, 4)]:
        for dtype in SUMS if len(shape) < 3 else ("float32",):
            for dim in range(-len(shape), len(shape)):
                x = make(dd, rng, shape, dtype)
                size = shape[dim]
                for count in (1, 4, 0):
                    source_shape = list(shape)
                    source_shape[dim] = count
                    source = dc.strided_pair(dd, rng, source_shape, dtype, draw=numbers) if count else dc.random_pair(dd, rng, source_shape, dtype)
                    index = dc.random_pair(dd, rng, (count,), "int64", draw=below(size))
                    accumulate(dd, x, "index_add_", dim, index, source)
    x = make(dd, rng, (3, 4), "float32")
    wide = dc.pair(dd, [3, 9, 0, 9, 3, 9], "int64")
    accumulate(dd, x, "index_add_", 1, (wide[0][::2], wide[1][::2]), dc.random_pair(dd, rng, (3, 3), "float32", draw=numbers))
    # A source made by expand: one row added to rows 2, 0, and 2.
    row = dc.random_pair(dd, rng, (1, 4), "float32", draw=numbers)
    accumulate(dd, x, "index_add_", 0, dc.pair(dd, [2, 0, 2], "int64"), (row[0].expand(3, 4), row[1].expand(3, 4)))


@case("errors: nothing is written and _version stays when a write is refused", public=True)
def errors(ctx):
    dd = ctx.solution
    rng = random.Random(ctx.seed)
    x = make(dd, rng, (3, 4), "float32")
    other = Val([1, 2, 3, 4], "int64")
    for items, value in [
        ((Ix([3]),), 1.0), ((S, Ix([-5])), 1.0), ((Ix([0, 1]), Ix([0, 1, 2])), 1.0), ((Ix([0.0], "float32"),), 1.0),
        ((Ix([True, False], "bool"),), 1.0), ((Ix([0]), S, S), 1.0), ((Ix([0, 3]),), Val([[1.0] * 4] * 2)),
        ((Ix([0, 2]),), other), ((Ix([0, 2]),), Val([1.0, 2.0, 3.0, 4.0], "float64")), ((Ix([0, 2]),), Val(True, "bool")),
        ((Ix([0, 2]),), Val(5, "int64")), ((Ix([0, 2]),), Val([1.0, 2.0, 3.0])), ((Ix([0, 2]),), Val([[1.0], [2.0], [3.0]])),
        ((S, Ix([0, 2, 3])), Val([1.0, 2.0])), ((Ix([[True] * 4] * 3, "bool"),), Val([1.0] * 5)), (([],), Val([1.0, 2.0, 3.0])),
    ]:  # fmt: skip
        ran = assign(dd, x, items, value)
        check.that(not ran, f"the test is wrong: PyTorch accepts x[{build(dd, items)[2]}] = value")
    ints = make(dd, rng, (3, 4), "int64")
    ran = assign(dd, ints, (Ix([1]),), Val([1.0, 2.0, 3.0, 4.0], "float32"), name="n")
    check.that(not ran, "the test is wrong: PyTorch stores a float32 tensor in an int64 tensor")

    def ix(data, dtype="int64"):
        return dc.pair(dd, data, dtype)

    full = Val([[1.0, 2.0, 3.0, 4.0]] * 3)
    for method in ("scatter_", "scatter_add_"):
        for dim, index, src in [
            (1, ix([[4]]), full), (1, ix([[-1]]), full), (0, ix([[0, 3, 0, 0]]), full), (1, ix([0, 1]), full),
            (1, ix([[[0]]]), full), (1, ix([[0], [1], [2], [0]]), Val([[1.0]] * 4)), (0, ix([[0, 1, 2, 0, 1]]), Val([[1.0] * 5])),
            (1, ix([[0.0]], "float32"), full), (1, ix([[True]], "bool"), full), (2, ix([[0]]), full), (-3, ix([[0]]), full),
            (1, ix([[0, 1]]), Val([[1, 2]], "int64")), (1, ix([[0, 1]]), Val([[1.0, 2.0]], "float64")),
            (1, ix([[0, 1], [2, 3]]), Val([[1.0, 2.0]])), (1, ix([[0, 1, 2]]), Val([[1.0, 2.0], [3.0, 4.0]])),
        ]:  # fmt: skip
            if method == "scatter_":
                ran = scatter(dd, x, dim, index, src)
            else:
                ran = accumulate(dd, x, method, dim, index, src)
            check.that(not ran, f"the test is wrong: PyTorch accepts x.{method}({dim}, {index[1].tolist()}, src)")
    ran = scatter(dd, x, 1, ix([[0, 5]]), 1.0)
    check.that(not ran, "the test is wrong: PyTorch accepts an index out of range with a number as src")
    row = Val([[1.0, 2.0, 3.0, 4.0]])
    for dim, index, source in [
        (0, ix([3]), row), (0, ix([-1]), row), (0, ix([1, 1]), row), (0, ix([1]), Val([[1.0, 2.0, 3.0]])),
        (0, ix([1]), Val([1.0, 2.0, 3.0, 4.0])), (0, ix([1]), Val([[[1.0, 2.0, 3.0, 4.0]]])), (1, ix([1]), row),
        (0, ix([1]), Val([[1, 2, 3, 4]], "int64")), (0, ix([1]), Val([[1.0, 2.0, 3.0, 4.0]], "float64")),
        (0, ix([1.0], "float32"), row), (0, ix([True], "bool"), row), (2, ix([1]), row), (-3, ix([1]), row),
    ]:  # fmt: skip
        ran = accumulate(dd, x, "index_add_", dim, index, source)
        check.that(not ran, f"the test is wrong: PyTorch accepts x.index_add_({dim}, {index[1].tolist()}, source)")
    # A tensor with a stretched axis holds one cell under several elements: refused, not written.
    base = dc.pair(dd, [[1.0, 2.0, 3.0, 4.0]])
    wide = (base[0].expand(3, 4), base[1].expand(3, 4))
    check.that(not scatter(dd, wide, 0, ix([[0, 1, 2, 0]]), row, name="b.expand(3, 4)"), "the test is wrong")
    check.that(not scatter(dd, wide, 1, ix([[0]]), 9.0, name="b.expand(3, 4)"), "the test is wrong")
    check.that(not accumulate(dd, wide, "scatter_add_", 0, ix([[0, 1, 2, 0]]), row, name="b.expand(3, 4)"), "the test is wrong")
    check.that(not accumulate(dd, wide, "index_add_", 0, ix([1]), row, name="b.expand(3, 4)"), "the test is wrong")
    # A write with a wrong element at the end of the index: no cell before it is written either.
    y = make(dd, rng, (3, 4), "int64", layout="plain")
    check.that(not assign(dd, y, (Ix([0, 1, 2, 3]),), 5, name="y"), "the test is wrong")
    check.that(not scatter(dd, y, 0, ix([[0, 1, 2, 3]]), 5, name="y"), "the test is wrong")
    check.that(not accumulate(dd, y, "index_add_", 0, ix([0, 1, 2, 3]), Val([[1, 1, 1, 1]] * 4), name="y"), "the test is wrong")


@case("versions and views: one write is one version, a view sees it, and the methods return x itself")
def versions_and_views(ctx):
    dd = ctx.solution
    rng = random.Random(ctx.seed)
    d, t = make(dd, rng, (3, 4), "float32", layout="plain")
    column, t_column = d[:, 1], t[:, 1]
    lower, t_lower = d[1:], t[1:]
    start = d._version
    d[dd.tensor([0, 2]), dd.tensor([1, 1])] = 7.5
    t[torch.tensor([0, 2]), torch.tensor([1, 1])] = 7.5
    dc.check(column, t_column, "a view x[:, 1] made before `x[i, j] = 7.5`", dd=dd, exact=True, rule="a write through index tensors goes into the storage of x, so a view of x sees it")
    # Writes through a view land in the base, and every tensor over the storage counts them.
    lower[dd.tensor([1]), dd.tensor([3])] = -1.0
    t_lower[torch.tensor([1]), torch.tensor([3])] = -1.0
    lower.scatter_(1, dd.tensor([[0], [0]]), dd.tensor([[2.5], [3.5]]))
    t_lower.scatter_(1, torch.tensor([[0], [0]]), torch.tensor([[2.5], [3.5]]))
    column.index_add_(0, dd.tensor([2, 2]), dd.tensor([0.5, 0.25]))
    t_column.index_add_(0, torch.tensor([2, 2]), torch.tensor([0.5, 0.25]))
    lower.scatter_add_(0, dd.tensor([[1, 0, 1, 1]]), dd.tensor([[1.0, 2.0, 3.0, 4.0]]))
    t_lower.scatter_add_(0, torch.tensor([[1, 0, 1, 1]]), torch.tensor([[1.0, 2.0, 3.0, 4.0]]))
    dc.check(d, t, "x after four writes through its views x[1:] and x[:, 1]", dd=dd, exact=True, rule="a view writes into the storage it shares with x")
    check.that(
        d._version == column._version == lower._version == start + 5,
        f"_version after five writes through x and two of its views: expected {start + 5} on each, got "
        f"{d._version}, {column._version}, {lower._version}; {VERSION}",
    )
    # The return values, and writes that name no cell.
    index = dd.tensor([[0, 1]])
    for label, result in [
        ("x.scatter_(1, index, src)", d.scatter_(1, index, dd.tensor([[1.0, 2.0]]))),
        ("x.scatter_add_(1, index, src)", d.scatter_add_(1, index, dd.tensor([[1.0, 2.0]]))),
        ("x.index_add_(0, index, source)", d.index_add_(0, dd.tensor([1]), dd.ones(1, 4))),
    ]:
        check.that(result is d, f"the result of {label}: expected x itself (`result is x`), got another object; {VERSION}")
    version = d._version
    empty = dd.tensor([], dtype=dd.int64)
    d[empty] = 1.0
    d[d > 1e9] = 0.0
    d.scatter_(1, dd.zeros(3, 0, dtype=dd.int64), 1.0)
    d.index_add_(0, empty, dd.zeros(0, 4))
    check.that(d._version == version + 4, f"_version after four writes that name no cell: expected {version + 4}, got {d._version}; {VERSION}")
    result = d.__setitem__((dd.tensor([0]),), 1.0)
    check.that(result is None, f"the result of x.__setitem__(index, value): expected None, got {type(result).__name__}; {WRITE}")
    # The written tensor is read, never changed.
    src = dd.tensor([[1.0, 2.0, 3.0, 4.0]])
    d[dd.tensor([0, 1])] = src
    d.scatter_add_(0, dd.tensor([[2, 2, 2, 2]]), src)
    check.that(src.tolist() == [[1.0, 2.0, 3.0, 4.0]] and src._version == 0, f"src after two writes of it: expected it unchanged with _version 0; {WRITE}")


@case("on a device that counts calls: one put or put_add call per write, and no single-element write")
def kernel_calls(ctx):
    dd = ctx.solution
    device = dc.counting_device(dd)
    rng = random.Random(ctx.seed)
    x = make(dd, rng, (2, 3, 4), "float32", device)

    def on(data, dtype="int64"):
        return dd.tensor(data, dtype=dc.dyad_dtype(dd, dtype), device=device)

    mask = on([[True, False, True], [False, True, True]], "bool")
    index = on(dc.nest([0, 2, 1, 1] * 6, (2, 3, 4)))
    runs = [
        ("x[:, i] = 1.5", "put", False, lambda: x[0].__setitem__((S, on([0, 2])), 1.5)),
        ("x[:, i] = a row", "put", False, lambda: x[0].__setitem__((S, on([0, 2])), on([1.0, 2.0, 3.0, 4.0], "float32"))),
        ("x[i, :, j] = 2", "put", False, lambda: x[0].__setitem__((on([1, 0]), S, on([[3], [0]])), 2)),
        ("x[mask] = 0.5", "put", True, lambda: x[0].__setitem__((mask,), 0.5)),
        ("x.scatter_(1, index, src)", "put", False, lambda: x[0].scatter_(1, index, x[0].clone())),
        ("x.scatter_(1, index, 3.0)", "put", False, lambda: x[0].scatter_(1, index, 3.0)),
        ("x.scatter_add_(2, index, src)", "put_add", False, lambda: x[0].scatter_add_(2, on(dc.nest([0, 3] * 6, (2, 3, 2))), x[0].clone())),
        ("x.index_add_(2, index, source)", "put_add", False, lambda: x[0].index_add_(2, on([0, 0, 3]), on(dc.nest([0.5] * 18, (2, 3, 3)), "float32"))),
    ]  # fmt: skip
    for what, kernel, has_mask, run in runs:
        device.reset()
        try:
            run()
        except NotImplementedError:
            raise
        except Exception as error:  # noqa: BLE001
            check.that(False, f"{what} on the counting device: expected a result, got {type(error).__name__}: {error}; {WRITE}")
        calls = dict(device.calls)
        other = "put_add" if kernel == "put" else "put"
        # x.clone() in a run is one copy kernel call of its own; the write itself makes none of these.
        check.that(
            calls.get(kernel, 0) == 1 and calls.get(other, 0) == 0 and calls.get("write", 0) == 0,
            f"device calls during {what}: expected one {kernel} call, no {other} call, and no single-element write, got "
            f"{kernel} {calls.get(kernel, 0)}, {other} {calls.get(other, 0)}, write {calls.get('write', 0)}; {COST}",
            f"{what}\n  all calls  {calls}\n",
        )
        check.that(
            calls.get("download", 0) <= (1 if has_mask else 0),
            f"device calls during {what}: expected {'one download (the mask)' if has_mask else 'no download'}, got "
            f"{calls.get('download', 0)}; {COST}",
            f"{what}\n  all calls  {calls}\n",
        )


@case("writes with index tensors on a device with opaque buffers")
def devices(ctx):
    dd = ctx.solution
    device = dc.opaque_device(dd)
    rng = random.Random(ctx.seed)
    for dtype in NAMES:
        number = {"float32": 1.5, "float64": -2.25, "int64": 7, "bool": True}[dtype]
        x = make(dd, rng, (2, 3, 4), dtype, device)
        assign(dd, x, (S, Ix([2, 0]), Ix([1, 3])), number, device=device)
        assign(dd, x, (Ix([1, 0]),), dc.random_pair(dd, rng, (3, 4), dtype, device, draw=numbers), device=device)
        assign(dd, x, (Ix([[True, False, True], [False, True, True]], "bool"),), number, device=device)
        index = dc.random_pair(dd, rng, (2, 2, 4), "int64", device, draw=below(3))
        src = dc.random_pair(dd, rng, (2, 3, 4), dtype, device, draw=numbers)
        scatter(dd, x, 1, index, src, device=device)
        scatter(dd, x, 1, index, number, device=device)
        if dtype != "bool":
            accumulate(dd, x, "scatter_add_", 1, index, src, device=device)
            picks = dc.pair(dd, [3, 0, 3], "int64", device)
            accumulate(dd, x, "index_add_", 2, picks, dc.random_pair(dd, rng, (2, 3, 3), dtype, device, draw=numbers), device=device)
    # Tensors on two devices: refused, and nothing is written.
    d, _ = x = make(dd, rng, (3, 4), "float32", device)
    here = dd.tensor([0, 2], device=device)
    there = dd.tensor([0, 2])
    row = dd.tensor([[1.0, 2.0, 3.0, 4.0]])
    grid = dd.tensor([[0, 1, 2, 0]], device=device)
    for what, run in [
        ("`x[index] = value` with value on another device", lambda: d.__setitem__((here,), row)),
        ("`x[index] = value` with index on another device", lambda: d.__setitem__((there,), 1.0)),
        ("`x.scatter_(0, index, src)` with src on another device", lambda: d.scatter_(0, grid, row)),
        ("`x.scatter_add_(0, index, src)` with index on another device", lambda: d.scatter_add_(0, dd.tensor([[0, 1, 2, 0]]), dd.tensor([[1.0, 2.0, 3.0, 4.0]], device=device))),
        ("`x.index_add_(0, index, source)` with source on another device", lambda: d.index_add_(0, dd.tensor([1], device=device), row)),
        ("`x.index_add_(0, index, source)` with index on another device", lambda: d.index_add_(0, dd.tensor([1]), dd.tensor([[1.0, 2.0, 3.0, 4.0]], device=device))),
    ]:
        before, version = storage(d), d._version
        try:
            run()
        except NotImplementedError:
            raise
        except RuntimeError:
            check_unchanged(x, before, version, what)
            continue
        except Exception as error:  # noqa: BLE001
            check.that(False, f"{what}: expected RuntimeError, got {type(error).__name__}; an operation on tensors of two devices raises RuntimeError, as in PyTorch")
        check.that(False, f"{what}: expected RuntimeError, got a result; an operation on tensors of two devices raises RuntimeError, as in PyTorch")


def random_index(rng, shape):
    """A random index with int64 tensors or a mask among integers, slices, and None."""
    use_mask = rng.random() < 0.25
    common = rng.choice([(), (3,), (2, 1), (1, 3), (2, 3)])
    items, axis, tensors = [], 0, 0
    while axis < len(shape):
        n = shape[axis]
        r = rng.random()
        if r < 0.5 and not use_mask:
            sub = common[rng.randint(0, len(common)) :]
            count = 1
            for size in sub:
                count *= size
            data = dc.nest([rng.randrange(-n, n) for _ in range(count)], sub)
            items.append(data if len(sub) == 1 and rng.random() < 0.25 else Ix(data))
            tensors += 1
        elif r < 0.5 and tensors == 0:
            items.append(Ix([rng.random() < 0.6 for _ in range(n)], "bool"))
            tensors += 1
        elif r < 0.65:
            items.append(rng.randrange(-n, n))
        else:
            items.append(slice(rng.randint(0, n) if rng.random() < 0.3 else None, None, rng.choice([None, None, 2])))
        if rng.random() < 0.08:
            items.append(None)
        axis += 1
    if tensors == 0:
        return random_index(rng, shape)
    return tuple(items)


@case("random writes: indices, values that expand, scatters, and accumulating writes (seeded)")
def random_writes(ctx):
    dd = ctx.solution
    rng = random.Random(ctx.seed)
    for _ in range(50):
        shape = rng.choice([(5,), (3, 4), (2, 3, 4), (1, 3, 4), (3, 1, 2)])
        dtype = rng.choice(NAMES)
        x = make(dd, rng, shape, dtype, layout=rng.choice(["plain", "strided"]))
        items = random_index(rng, shape)
        target = tuple(cells_of(x)[build(dd, items)[1]].shape)
        # A value whose shape expands to the shape of x[index]: trailing axes, some of size 1.
        value_shape = [1 if rng.random() < 0.25 else n for n in target[rng.randint(0, len(target)) :]]
        value = rng.choice([1, 2.5, True, -3]) if rng.random() < 0.4 else dc.random_pair(dd, rng, value_shape, dtype, draw=numbers)
        ran = assign(dd, x, items, value)
        check.that(ran, f"the test is wrong: PyTorch refuses x[{build(dd, items)[2]}] = value")
        dim = rng.randrange(-len(shape), len(shape))
        size = shape[dim]
        index_shape = [rng.randint(1, n) for n in shape]
        index_shape[dim] = rng.randint(1, 4)
        index = dc.random_pair(dd, rng, index_shape, "int64", draw=below(size))
        src = dc.strided_pair(dd, rng, index_shape, dtype, draw=numbers)
        scatter(dd, x, dim, index, src)
        if dtype != "bool":
            accumulate(dd, x, "scatter_add_", dim, index, src)
            source_shape = list(shape)
            source_shape[dim] = 3
            accumulate(dd, x, "index_add_", dim, dc.random_pair(dd, rng, (3,), "int64", draw=below(size)), dc.random_pair(dd, rng, source_shape, dtype, draw=numbers))

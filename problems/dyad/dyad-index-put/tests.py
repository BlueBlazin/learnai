"""Tests for dyad-index-put, a lesson of the chain `dyad` (the computing group).

Every write is run on the same tensor in dyad and in PyTorch. What is compared depends
on whether PyTorch defines the result:

    a plain write       `x[index] = value` and `index_put_(indices, values)`. The cells
                        that the index names are computed by PyTorch from a tensor that
                        holds its own storage positions (`arange(n).as_strided(...)[index]`).
                        A cell named once must hold its value. A cell named several times
                        must hold one of the values sent to it: PyTorch documents the
                        choice as undefined. Every other cell of the storage must be
                        unchanged. When no cell repeats, x is also compared with PyTorch's x.
    an accumulating     `index_put_(indices, values, accumulate=True)`. x is compared with
    write               PyTorch's x exactly, with values whose sums are exact in any order.

Both must raise the same kind of error for the same inputs, and a call that raises must
leave the storage and `_version` as they were. The kernels `put` and `put_add` are called
directly with `View` records over buffers of the python device, and `_index_put` with
both kernel names.

PyTorch warns that writing through index tensors into a tensor made by `expand` is
deprecated. It still writes, and so does the library; the warnings are silenced.

One outcome is written here and not taken from PyTorch: an index tensor on another
device than `x` raises RuntimeError, as in `x[index]` (PyTorch moves an index from the
CPU). A value on another device raises in both.

Inputs left out, because the library does not follow PyTorch on them (reported for a
code fix): a one-element view of x written through a mask (PyTorch fills, the given
overlap check raises), and a 0-d mask among the `indices` of `index_put_`.

Which case is written for which mutant:
    put_ignores_src_strides, put_ignores_position_strides        put_kernels
    put_add_does_not_wrap, put_add_counts_in_bool                put_kernels
    put_add_overwrites, accumulate_ignored                       worked_example, repeated
    accumulate_reads_then_writes                                 worked_example, repeated
    setitem_writes_a_copy, setitem_value_not_broadcast           worked_example, assignment
    leading_ones_kept                                            worked_example, assignment
    index_put_returns_none                                       worked_example, index_puts
    index_put_drops_leading_ones, setitem_casts_a_tensor         worked_example, errors
    number_not_checked, overlap_not_checked                      errors
    version_raised_before_the_checks                             errors
    version_not_raised                                           versions_and_views
    writes_on_the_host                                           kernel_calls
"""

import itertools
import random
import warnings

import torch

from learnai.judge import case, check
from learnai.kit import dyadcheck as dc

warnings.filterwarnings("ignore", message="Use of index_(put|fill)_ on expanded tensors")

NAMES = ("float32", "float64", "int64", "bool")

WRITE = (
    "x[index] = value writes into the storage of x at the positions that x[index] reads; a "
    "number is cast to the dtype of x, a tensor loses its leading axes of size 1 and is "
    "expanded to the shape of x[index]; no other cell changes"
)
PUT = (
    "index_put_(indices, values) writes values into the storage of x at the positions that "
    "x[tuple(indices)] reads, expanded to that shape, and returns x; no other cell changes"
)
REPEAT = (
    "where a plain write (x[index] = value, index_put_ without accumulate, the kernel put) "
    "names one cell several times, the cell ends up with one of the values sent to it"
)
ADD = (
    "an accumulating write (index_put_ with accumulate=True, the kernel put_add) adds every "
    "value to its cell: a cell that the index names several times takes all of them; an "
    "int64 sum wraps around, and in a bool tensor the sum is a logical or"
)
KERNEL = (
    "the put kernel sets dst_buffer[positions[i]] = src[i] for every index i, walking "
    "positions and src each by its own offset and strides; a position is used as it is, a "
    "repeated position keeps one of its values, and no other cell changes"
)
KERNEL_ADD = (
    "the put_add kernel adds src[i] to dst_buffer[positions[i]] for every index i, walking "
    "positions and src each by its own offset and strides; a repeated position takes every "
    "value, an int64 sum outside the range of int64 wraps around, and in a bool buffer the "
    "sum is a logical or that leaves true or false in the cell"
)
BEFORE = (
    "a write checks everything before it writes: a call that raises leaves the storage and "
    "_version as they were"
)
VERSION = (
    "a write that succeeds raises the storage's _version by 1, once per operation and also "
    "when the index names no cell; index_put_ returns x itself"
)
ERRORS = (
    "x[index] = value raises the errors of x[index]; TypeError for a value that is neither "
    "a number nor a tensor; RuntimeError for a number the dtype cannot hold, and for a "
    "tensor value of another dtype, of a shape that does not expand to the shape of "
    "x[index], or that shares cells with x"
)
PUT_ERRORS = (
    "index_put_ raises TypeError when indices is not a tuple or a list of tensors, when "
    "values is not a tensor, and when accumulate is not a bool; RuntimeError for empty "
    "indices and for values of another dtype, of a shape that does not broadcast to the "
    "shape of x[tuple(indices)], or that share cells with x; and the errors of x[tuple(indices)]"
)
OVERLAP = (
    "a write through index tensors raises RuntimeError when _check_no_overlap refuses the "
    "value or an int64 index tensor: a tensor that shares cells with x is not written into x"
)
COST = (
    "each write is one put or one put_add kernel call, with no single-element write and, "
    "without a mask in the index, no download"
)
DEVICE = (
    "a write with a value or an index tensor on another device than x raises RuntimeError "
    "and writes nothing"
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
    while values.dim() > 0 and values.shape[0] == 1:
        values = values[0]  # assignment drops the leading axes of size 1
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
    except Exception as error:
        if dc.is_stub(error):
            raise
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


def index_put(dd, x, indices, values, accumulate=None, rule=None, name="x", device=None, as_list=False):
    """`x.index_put_(indices, values[, accumulate])` in both libraries. Returns False when both raise."""
    d_index, t_index, shown = build(dd, indices, device)
    if as_list:
        d_index, t_index = list(d_index), list(t_index)
    d_value, t_value, value_text = build_value(dd, values, x[1], device)
    extra = () if accumulate is None else (accumulate,)
    flag = "" if accumulate is None else f", accumulate={accumulate!r}"
    brackets = "[{}]" if as_list else "({},)"
    what = f"`{name}.index_put_({brackets.format(shown)}, {value_text}{flag})` with {name} = {text(x[1])}"
    adds = accumulate is True
    rule = rule or (ADD if adds else PUT)
    before, version = storage(x[0]), x[0]._version
    try:
        cells = cells_of(x)[tuple(t_index)]
    except Exception:  # noqa: BLE001
        cells = None
    ran = both(
        lambda: x[0].index_put_(d_index, d_value, *extra), lambda: x[1].index_put_(t_index, t_value, *extra),
        what, rule, PUT_ERRORS,
    )  # fmt: skip
    if ran is None:
        check_unchanged(x, before, version, what)
        return False
    check.that(ran[0] is x[0], f"the result of {what}: expected x itself (`result is x`), got {type(ran[0]).__name__}; {VERSION}")
    if not adds:
        finish_plain(dd, x, before, version, cells, t_value, what, rule)
        return True
    dc.check(x[0], x[1], what, dd=dd, exact=True, rule=rule)
    check_outside(x, before, what, rule)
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
    except Exception as error:
        if dc.is_stub(error):
            raise
        check.that(False, f"{what}: raised {type(error).__name__}: {error}; {rule}", state)
    check.that(returned is None, f"{what}: a kernel returns None, got {returned!r}; {rule}")
    want, sent = list(dst), {}
    for index in itertools.product(*map(range, shape)):
        to = positions[0][positions[1] + sum(i * s for i, s in zip(index, positions[2], strict=True))]
        value = src[0][src[1] + sum(i * s for i, s in zip(index, src[2], strict=True))]
        sent.setdefault(to, []).append(value)
        if dtype == "bool":
            want[to] = want[to] or value
        elif kernel == "put_add":
            want[to] = wrap(want[to] + value) if dtype == "int64" else want[to] + value
    got = device.download(out)
    if kernel == "put_add":
        check.that(repr(got) == repr(want), f"dst_buffer after {what}: expected {want}, got {got}; {rule}", state)
        if dtype == "bool":
            raw = sorted({int(cell) for cell in out})
            check.that(
                set(raw) <= {0, 1},
                f"the cells of a bool dst_buffer after {what}: expected each to hold true or false (1 or 0 in the "
                f"array), got the numbers {raw}; {rule}", state,
            )  # fmt: skip
    else:
        for cell, (was, now) in enumerate(zip(dst, got, strict=True)):
            values = sent.get(cell)
            if values is None:
                check.that(same(now, was), f"dst_buffer[{cell}] after {what}: no position names it, expected it unchanged ({was!r}), got {now!r}; {rule}", state)
            elif len(values) == 1 or all(same(v, values[0]) for v in values):
                check.that(same(now, values[0]), f"dst_buffer[{cell}] after {what}: expected {values[0]!r}, got {now!r}; {rule}", state)
            else:
                shown = ", ".join(sorted({repr(v) for v in values}))
                check.that(
                    any(same(now, v) for v in values),
                    f"dst_buffer[{cell}] after {what}: {len(values)} positions name it, expected one of the values "
                    f"sent to it ({shown}), got {now!r}; {rule}", state,
                )  # fmt: skip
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
        for kernel in ("put", "put_add"):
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
    # A bool sum is a logical or: three trues on one cell leave true, falses leave the cell as it was.
    check_kernel(dd, "put_add", "bool", [False, False, True, False], (5,), ([0, 0, 0, 1, 2], 0, (1,)), ([True, True, True, False, False], 0, (1,)))


def zeros23(dd, dtype="float32"):
    return dc.pair(dd, [[0, 0, 0], [0, 0, 0]], dtype)


@case("the statement's examples: a repeated index under a plain write and under an accumulating one", public=True)
def worked_example(ctx):
    dd = ctx.solution
    v = Val([[10.0, 20.0, 30.0], [1.0, 2.0, 3.0]])
    i = Ix([1, 1, 0])
    rows = Ix([[0], [1]])
    assign(dd, zeros23(dd), (S, i), v)
    index_put(dd, zeros23(dd), (rows, i), v)
    index_put(dd, zeros23(dd), (rows, i), v, accumulate=True)
    index_put(dd, zeros23(dd), (Ix([1, 1]),), v, accumulate=True)
    index_put(dd, zeros23(dd), (Ix([1, 1]),), v)
    assign(dd, zeros23(dd), (1, [0, 2]), 4)
    assign(dd, zeros23(dd), (Ix([True, False], "bool"),), Val([1.0, 2.0, 3.0]))
    index_put(dd, zeros23(dd), (Ix([0, 1]), Ix([2, 2])), Val(5.0), accumulate=False, as_list=True)
    assign(dd, zeros23(dd), (Ix([1, 0]),), Val([[[7.0, 8.0, 9.0]]]))
    ran = index_put(dd, zeros23(dd), (Ix([1, 0]),), Val([[[7.0, 8.0, 9.0]]]))
    check.that(not ran, "the test is wrong: PyTorch's index_put_ drops leading axes of size 1")
    ran = assign(dd, zeros23(dd), (Ix([0, 0]),), Val([1, 2, 3], "int64"))
    check.that(not ran, "the test is wrong: PyTorch stores an int64 tensor in a float32 tensor")
    # The first sentences of the mental model, and the check.
    x = dc.pair(dd, [0.0, 0.0, 0.0])
    assign(dd, x, (Ix([0, 0, 2]),), Val([1.0, 2.0, 3.0]))
    index_put(dd, dc.pair(dd, [0.0, 0.0, 0.0]), (Ix([0, 0, 2]),), Val([1.0, 2.0, 3.0]))
    index_put(dd, dc.pair(dd, [0.0, 0.0, 0.0]), (Ix([0, 0, 2]),), Val([1.0, 2.0, 3.0]), accumulate=True)
    d, t = dc.pair(dd, [0.0, 0.0, 0.0])
    di, ti = dc.pair(dd, [0, 0, 2], "int64")
    d[di] += 1
    t[ti] += 1
    dc.check(
        d, t, "`x[i] += 1` with x = dd.zeros(3) and i = dd.tensor([0, 0, 2])", dd=dd, exact=True,
        rule="x[i] += 1 is x[i] = x[i] + 1: a plain write of a copy, so a repeated index counts once",
    )  # fmt: skip
    index_put(dd, dc.pair(dd, [0.0, 0.0, 0.0]), (Ix([0, 0, 2]),), Val(1.0), accumulate=True)  # the count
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
                ((Ix([1, 0]), None), number), (([],), number), ((Ix([1, 1, 0, 1]),), number), ((True,), number),
                # tensors as values: the shape of x[index], and shapes that expand to it
                ((Ix([1, 0]),), like(2, 3, 4)), ((Ix([1, 0]),), like(3, 4)), ((Ix([1, 0]),), like(4)),
                ((Ix([1, 0]),), like(2, 1, 4)), ((Ix([1, 0]),), like(1)), ((Ix([1, 0]),), like()),
                ((S, Ix([2, 0])), like(2, 2, 4)), ((S, Ix([2, 0])), like(2, 1)), ((Ix([0, 1]), S, Ix([2, 0])), like(2, 3)),
                ((Ix([0, 1]), S, Ix([2, 0])), like(1, 3)), ((mask,), like(4, 4)), ((mask,), like(4)),
                ((1, [0, 2], slice(1, None)), like(2, 3)), (([],), like(3, 4)), ((S, S, Ix([[3], [1]])), like(1, 2, 1)),
                # leading axes of size 1 are dropped from a value before it is expanded
                ((Ix([1, 0]),), like(1, 2, 3, 4)), ((Ix([1, 0]),), like(1, 1, 1, 4)), ((mask,), like(1, 1, 4)),
                ((Ix([0, 1]), Ix([2, 0])), like(1, 1, 2, 4)), ((S, Ix([2, 0])), like(1, 1, 1, 1)),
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
    # A tensor with a stretched axis is written like any other: both rows share the cells.
    base = dc.pair(dd, [[1.0, 2.0, 3.0, 4.0]])
    wide = (base[0].expand(3, 4), base[1].expand(3, 4))
    assign(dd, wide, (Ix([0, 2]),), 6.5, name="b.expand(3, 4)")
    assign(dd, wide, (S, Ix([1, 3])), Val([[0.5, 0.25]]), name="b.expand(3, 4)")
    dc.check(base[0], base[1], "b after two writes through b.expand(3, 4)", dd=dd, exact=True, rule=WRITE)


@case("index_put_: one index tensor per axis from the left, values that broadcast, with and without accumulate", public=True)
def index_puts(ctx):
    dd = ctx.solution
    rng = random.Random(ctx.seed)
    mask = Ix([[True, False, True], [False, True, True]], "bool")
    for dtype in NAMES:
        for layout in ("plain", "strided"):
            x = make(dd, rng, (2, 3, 4), dtype, layout=layout)

            def like(*shape, dtype=dtype):
                return dc.random_pair(dd, rng, shape, dtype, draw=numbers)

            for indices, values in [
                ((Ix([1, 0]),), like(2, 3, 4)), ((Ix([1, 0]),), like(4)), ((Ix([1]),), like()), ((Ix(1),), like(3, 1)),
                ((Ix([0, 1]), Ix([2, 0])), like(2, 4)), ((Ix([0, 1]), Ix([2, 0])), like(1)),
                ((Ix([[0], [1]]), Ix([2, 0, 1])), like(2, 3, 4)), ((Ix([0, 1]), Ix([2, 0]), Ix([3, 3])), like(2)),
                ((Ix([-1]), Ix([-3]), Ix([-4, -1])), like(2)), ((Ix([[1]]), Ix([[0, 2]]), Ix([[1], [3]])), like(2, 2)),
                ((mask,), like(4, 4)), ((mask,), like(4)), ((Ix([True, False], "bool"), Ix([0, 2])), like(1, 4)),
                ((Ix([], "int64"),), like(3, 4)), ((Ix([], "int64"),), like()),
            ]:  # fmt: skip
                for accumulate in (None, False, True):
                    ran = index_put(dd, x, indices, values, accumulate)
                    check.that(ran, f"the test is wrong: PyTorch refuses x.index_put_(({build(dd, indices)[2]},), values)")
            index_put(dd, x, (Ix([0, 1]), Ix([2, 0])), like(2, 4), True, as_list=True)
            index_put(dd, x, (Ix([1]),), like(3, 4), as_list=True)
    # accumulate by keyword.
    d, t = make(dd, rng, (3, 4), "float32")
    got = d.index_put_((dd.tensor([2, 2, 0]),), dd.tensor([0.5, 1.0, 2.0, 4.0]), accumulate=True)
    t.index_put_((torch.tensor([2, 2, 0]),), torch.tensor([0.5, 1.0, 2.0, 4.0]), accumulate=True)
    dc.check(d, t, "x after x.index_put_((dd.tensor([2, 2, 0]),), a row, accumulate=True)", dd=dd, exact=True, rule=ADD)
    check.that(got is d, f"the result of x.index_put_(indices, values, accumulate=True): expected x itself; {VERSION}")
    # A tensor with a stretched axis: every row is the same cells, so each takes both values.
    base = dc.pair(dd, [[1.0, 2.0, 3.0, 4.0]])
    wide = (base[0].expand(3, 4), base[1].expand(3, 4))
    index_put(dd, wide, (Ix([0, 2]),), Val([0.5, 0.25, 0.125, 1.0]), True, name="b.expand(3, 4)")
    dc.check(base[0], base[1], "b after b.expand(3, 4).index_put_((dd.tensor([0, 2]),), a row, accumulate=True)", dd=dd, exact=True, rule=ADD)
    # _index_put is the front end of both, with the name of the kernel.
    for kernel in ("put", "put_add"):
        d, t = make(dd, rng, (3, 4), "float32")
        version = d._version
        index = dc.pair(dd, [3, 0, 3], "int64")
        value = dc.random_pair(dd, rng, (3, 3), "float32", draw=numbers)
        what = f"_index_put(x, (slice(None), dd.tensor([3, 0, 3])), value, {kernel!r}) with x = {text(t)}"
        try:
            got = dd._index_put(d, (S, index[0]), value[0], kernel)
        except Exception as error:
            if dc.is_stub(error):
                raise
            check.that(False, f"{what}: raised {type(error).__name__}: {error}; {PUT}")
        check.that(got is None, f"the result of {what}: expected None, got {type(got).__name__}; {PUT}")
        check.that(d._version == version + 1, f"_version after {what}: expected {version + 1}, got {d._version}; {VERSION}")
        if kernel == "put_add":
            t.index_put_((torch.arange(3)[:, None], index[1]), value[1], accumulate=True)
            dc.check(d, t, f"x after {what}", dd=dd, exact=True, rule=ADD)
        else:
            want = t.clone()
            want[:, 0] = value[1][:, 1]
            rows = d.tolist()
            check.that(
                [row[0] for row in rows] == want[:, 0].tolist() and [row[1:3] for row in rows] == want[:, 1:3].tolist()
                and all(row[3] in (value[1][r, 0].item(), value[1][r, 2].item()) for r, row in enumerate(rows)),
                f"x after {what}: column 0 takes column 1 of value, column 3 takes column 0 or column 2 of value, and "
                f"columns 1 and 2 stay; got {rows}; {REPEAT}",
            )  # fmt: skip


@case("a repeated index: a plain write keeps one of the values, an accumulating write adds them all", public=True)
def repeated(ctx):
    dd = ctx.solution
    rng = random.Random(ctx.seed)
    for dtype in NAMES:
        for layout in ("plain", "strided"):
            x = make(dd, rng, (3, 4), dtype, layout=layout)
            # Every row is named at least twice.
            picks = [k % 3 for k in range(7)]
            source = dc.random_pair(dd, rng, (7, 4), dtype, draw=numbers)
            index_put(dd, x, (Ix(picks),), source, True)
            index_put(dd, x, (Ix(picks),), source, rule=REPEAT)
            assign(dd, x, (Ix(picks),), source, REPEAT)
            # Every cell of two columns is named twice, through two index tensors.
            rows, columns = Ix([[0], [1], [2], [0], [1], [2]]), Ix([3, 1])
            source = dc.random_pair(dd, rng, (6, 2), dtype, draw=numbers)
            index_put(dd, x, (rows, columns), source, True)
            index_put(dd, x, (rows, columns), source, False, rule=REPEAT)
            assign(dd, x, (S, Ix([2, 2, 0, 2])), dc.random_pair(dd, rng, (3, 4), dtype, draw=numbers), REPEAT)
    # One cell takes every value.
    six = Val([0.25, 0.5, 1.0, 2.0, 4.0, 8.0])
    index_put(dd, dc.pair(dd, [0.0, 0.0]), (Ix([1, 1, 1, 1, 1, 1]),), six, True)
    index_put(dd, dc.pair(dd, [[0.0, 0.0], [0.0, 0.0]]), (Ix([1] * 6), Ix([0] * 6)), six, True)
    # Counting: how often each number occurs.
    index_put(dd, dc.pair(dd, [0, 0, 0, 0], "int64"), (Ix([3, 1, 3, 3, 0]),), Val(1, "int64"), True, name="counts")
    # The gradient of a lookup: row 3 is read twice and takes both.
    grad = dc.pair(dd, [[0.0, 0.0]] * 4)
    index_put(dd, grad, (Ix([3, 1, 3]),), Val([[1.0, 2.0], [10.0, 20.0], [100.0, 200.0]]), True, name="g")
    # An int64 sum outside the range wraps around, and a bool sum is a logical or.
    index_put(dd, dc.pair(dd, [2**62, 1], "int64"), (Ix([0, 0, 1]),), Val([2**62, 2**62, 7]), True)
    flags = dc.pair(dd, [False, False, True, False], "bool")
    index_put(dd, flags, (Ix([0, 0, 0, 1, 2]),), Val([True, True, True, False, False]), True, name="flags")
    d, t = flags
    dc.check(d.to(dd.int64).sum(), t.to(torch.int64).sum(), "flags.to(dd.int64).sum() after an accumulating write of three trues to one cell", dd=dd, exact=True, rule=ADD)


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
        # more axes than x[index], and not all of the extra ones have size 1
        ((Ix([0, 2]),), Val([[[1.0] * 4] * 2] * 2)), ((Ix([0, 2]),), Val([[[1.0] * 4], [[2.0] * 4]])),
        # a value that is neither a number nor a tensor, and numbers the dtype cannot hold
        ((Ix([0, 2]),), [1.0, 2.0, 3.0, 4.0]), ((Ix([0, 2]),), None), ((Ix([0, 2]),), "1"), ((Ix([0, 2]),), 1e40),
        ((Ix([0, 2]),), 2**70),
    ]:  # fmt: skip
        ran = assign(dd, x, items, value)
        check.that(not ran, f"the test is wrong: PyTorch accepts x[{build(dd, items)[2]}] = value")
    ints = make(dd, rng, (3, 4), "int64")
    ran = assign(dd, ints, (Ix([1]),), Val([1.0, 2.0, 3.0, 4.0], "float32"), name="n")
    check.that(not ran, "the test is wrong: PyTorch stores a float32 tensor in an int64 tensor")
    for number in (float("nan"), float("inf"), 1e30):
        check.that(not assign(dd, ints, (Ix([1]),), number, name="n"), f"the test is wrong: PyTorch stores {number} in an int64 tensor")
    # index_put_: the arguments, then what x[tuple(indices)] = values refuses.
    row = Val([1.0, 2.0, 3.0, 4.0])
    for indices, values, accumulate in [
        ((Ix([0, 2]),), 1.0, None), ((Ix([0, 2]),), [1.0, 2.0, 3.0, 4.0], None), ((Ix([0, 2]),), row, 1),
        ((Ix([0, 2]),), row, 0), ((0, Ix([1])), row, None), ((S, Ix([1])), row, None), ((None, Ix([1])), row, None),
        (([0, 2],), row, None), ((), row, None), ((), row, True),
        ((Ix([3]),), row, None), ((Ix([3]),), row, True), ((Ix([0]), Ix([-5])), Val(1.0), True),
        ((Ix([0]), Ix([0]), Ix([0])), Val(1.0), None), ((Ix([0.0], "float32"),), row, None), ((Ix([0, 1]), Ix([0, 1, 2])), Val(1.0), True),
        ((Ix([True, False], "bool"),), row, None), ((Ix([0, 2]),), other, None), ((Ix([0, 2]),), other, True),
        ((Ix([0, 2]),), Val([1.0, 2.0, 3.0]), None), ((Ix([0, 2]),), Val([1.0, 2.0, 3.0]), True),
        # index_put_ keeps the leading axes of size 1 that assignment drops
        ((Ix([0, 2]),), Val([[[1.0, 2.0, 3.0, 4.0]]]), None), ((Ix([0, 2]),), Val([[[1.0, 2.0, 3.0, 4.0]]]), True),
        ((Ix([], "int64"),), Val([1.0, 2.0]), None),
    ]:  # fmt: skip
        ran = index_put(dd, x, indices, values, accumulate)
        check.that(not ran, f"the test is wrong: PyTorch accepts x.index_put_(({build(dd, indices)[2]},), values)")
    for what, d_call, t_call in [
        ("x.index_put_(dd.tensor([0, 2]), values) with a tensor as indices", lambda: x[0].index_put_(dd.tensor([0, 2]), dd.ones(4)), lambda: x[1].index_put_(torch.tensor([0, 2]), torch.ones(4))),
        ("x.index_put_((i,), values, None)", lambda: x[0].index_put_((dd.tensor([0]),), dd.ones(4), None), lambda: x[1].index_put_((torch.tensor([0]),), torch.ones(4), None)),
    ]:  # fmt: skip
        before, version = storage(x[0]), x[0]._version
        check.that(both(d_call, t_call, what, PUT, PUT_ERRORS) is None, f"the test is wrong: PyTorch accepts {what}")
        check_unchanged(x, before, version, what)
    # A value or an int64 index that shares cells with x: refused by the given overlap check.
    y = make(dd, rng, (3, 4), "float32", layout="plain")
    n = make(dd, rng, (6,), "int64", layout="plain")
    n[0][:] = dd.tensor([0, 1, 2, 3, 4, 5])
    n[1][:] = torch.tensor([0, 1, 2, 3, 4, 5])
    target = None
    for what, d_call, t_call in [
        ("`y[i] = y[0]` with i = dd.tensor([1, 1]): the value is a row of y", lambda: y[0].__setitem__(dd.tensor([1, 1]), y[0][0]), lambda: y[1].__setitem__(torch.tensor([1, 1]), y[1][0])),
        ("`y[i] = y` with i = dd.tensor([0, 1, 2])", lambda: y[0].__setitem__(dd.tensor([0, 1, 2]), y[0]), lambda: y[1].__setitem__(torch.tensor([0, 1, 2]), y[1])),
        ("`y[i, j] = y[0, :2]`", lambda: y[0].__setitem__((dd.tensor([0, 1]), dd.tensor([0, 1])), y[0][0, :2]), lambda: y[1].__setitem__((torch.tensor([0, 1]), torch.tensor([0, 1])), y[1][0, :2])),
        ("`y.index_put_((i,), y[2])`", lambda: y[0].index_put_((dd.tensor([0, 1]),), y[0][2]), lambda: y[1].index_put_((torch.tensor([0, 1]),), y[1][2])),
        ("`y.index_put_((i,), y[2], accumulate=True)`", lambda: y[0].index_put_((dd.tensor([0, 1]),), y[0][2], accumulate=True), lambda: y[1].index_put_((torch.tensor([0, 1]),), y[1][2], accumulate=True)),
        ("`n[n[:2]] = 9` for an int64 n: the index is a view of n", lambda: n[0].__setitem__(n[0][:2], 9), lambda: n[1].__setitem__(n[1][:2], 9)),
        ("`n.index_put_((n,), values)` for an int64 n", lambda: n[0].index_put_((n[0],), dd.tensor(9)), lambda: n[1].index_put_((n[1],), torch.tensor(9))),
    ]:  # fmt: skip
        target = n if what.startswith("`n") else y
        before, version = storage(target[0]), target[0]._version
        check.that(both(d_call, t_call, what, OVERLAP, OVERLAP) is None, f"the test is wrong: PyTorch accepts {what}")
        check_unchanged(target, before, version, what)
    # Negative entries in an overlapping index tensor are wrapped into a new tensor by
    # _split_index, so _check_no_overlap must inspect the original index tensors.
    neg = dc.pair(dd, [-1, 0, 1], "int64")
    for what, d_call, t_call in [
        ("`n[n[:2]] = 9` for n = dd.tensor([-1, 0, 1]): negative index view of n", lambda: neg[0].__setitem__(neg[0][:2], 9), lambda: neg[1].__setitem__(neg[1][:2], 9)),
        ("`n.index_put_((n[:2],), dd.tensor(9))` for n = dd.tensor([-1, 0, 1])", lambda: neg[0].index_put_((neg[0][:2],), dd.tensor(9)), lambda: neg[1].index_put_((neg[1][:2],), torch.tensor(9))),
    ]:
        before, version = storage(neg[0]), neg[0]._version
        check.that(both(d_call, t_call, what, OVERLAP, OVERLAP) is None, f"the test is wrong: PyTorch accepts {what}")
        check_unchanged(neg, before, version, what)
    # A value over another storage with the same elements is written.
    assign(dd, y, (Ix([1, 1]),), (y[0][0].clone(), y[1][0].clone()), name="y")
    # A write with a wrong element at the end of the index, or a value checked late: no cell is written.
    z = make(dd, rng, (3, 4), "int64", layout="plain")
    check.that(not assign(dd, z, (Ix([0, 1, 2, 3]),), 5, name="z"), "the test is wrong")
    check.that(not index_put(dd, z, (Ix([0, 1, 2, 3]),), Val(5, "int64"), True, name="z"), "the test is wrong")
    check.that(not index_put(dd, z, (Ix([0, 1, 2]),), Val([1, 2, 3], "int64"), True, name="z"), "the test is wrong")
    check.that(not assign(dd, z, (Ix([0, 1, 2]),), Val([1, 2, 3], "int64"), name="z"), "the test is wrong")


@case("versions and views: one write is one version, a view sees it, and index_put_ returns x itself")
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
    lower.index_put_((dd.tensor([0, 1]), dd.tensor([0, 0])), dd.tensor([2.5, 3.5]))
    t_lower.index_put_((torch.tensor([0, 1]), torch.tensor([0, 0])), torch.tensor([2.5, 3.5]))
    column.index_put_((dd.tensor([2, 2]),), dd.tensor([0.5, 0.25]), accumulate=True)
    t_column.index_put_((torch.tensor([2, 2]),), torch.tensor([0.5, 0.25]), accumulate=True)
    dc.check(d, t, "x after three writes through its views x[1:] and x[:, 1]", dd=dd, exact=True, rule="a view writes into the storage it shares with x")
    check.that(
        d._version == column._version == lower._version == start + 4,
        f"_version after four writes through x and two of its views: expected {start + 4} on each, got "
        f"{d._version}, {column._version}, {lower._version}; {VERSION}",
    )
    # The return values, and writes that name no cell.
    for label, result in [
        ("x.index_put_((i,), values)", d.index_put_((dd.tensor([1]),), dd.ones(4))),
        ("x.index_put_((i,), values, accumulate=True)", d.index_put_((dd.tensor([1]),), dd.ones(4), accumulate=True)),
    ]:
        check.that(result is d, f"the result of {label}: expected x itself (`result is x`), got another object; {VERSION}")
    version = d._version
    empty = dd.tensor([], dtype=dd.int64)
    d[empty] = 1.0
    d[d > 1e9] = 0.0
    d.index_put_((empty,), dd.ones(4))
    d.index_put_((empty,), dd.ones(4), accumulate=True)
    check.that(d._version == version + 4, f"_version after four writes that name no cell: expected {version + 4}, got {d._version}; {VERSION}")
    result = d.__setitem__((dd.tensor([0]),), 1.0)
    check.that(result is None, f"the result of x.__setitem__(index, value): expected None, got {type(result).__name__}; {WRITE}")
    # The written tensor is read, never changed.
    src = dd.tensor([[1.0, 2.0, 3.0, 4.0]])
    d[dd.tensor([0, 1])] = src
    d.index_put_((dd.tensor([2, 2]),), src, accumulate=True)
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
    row = on([1.0, 2.0, 3.0, 4.0], "float32")
    runs = [
        ("x[:, i] = 1.5", "put", False, lambda: x[0].__setitem__((S, on([0, 2])), 1.5)),
        ("x[:, i] = a row", "put", False, lambda: x[0].__setitem__((S, on([0, 2])), row)),
        ("x[i, :, j] = 2", "put", False, lambda: x[0].__setitem__((on([1, 0]), S, on([[3], [0]])), 2)),
        ("x[mask] = 0.5", "put", True, lambda: x[0].__setitem__((mask,), 0.5)),
        ("x.index_put_((i, j), a row)", "put", False, lambda: x[0].index_put_((on([1, 0]), on([2, 2])), row)),
        ("x.index_put_((i, j), a row, accumulate=True)", "put_add", False, lambda: x[0].index_put_((on([1, 1, 1]), on([2, 2, 0])), row, accumulate=True)),
        ("x.index_put_((mask,), a row, accumulate=True)", "put_add", True, lambda: x[0].index_put_((mask,), row, accumulate=True)),
    ]  # fmt: skip
    for what, kernel, has_mask, run in runs:
        device.reset()
        try:
            run()
        except Exception as error:
            if dc.is_stub(error):
                raise
            check.that(False, f"{what} on the counting device: expected a result, got {type(error).__name__}: {error}; {WRITE}")
        calls = dict(device.calls)
        other = "put_add" if kernel == "put" else "put"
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


@case("writes with index tensors on a device with opaque buffers, and tensors on two devices")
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
        values = dc.random_pair(dd, rng, (3, 4), dtype, device, draw=numbers)
        index_put(dd, x, (Ix([1, 1, 0]), Ix([2, 2, 2])), values, device=device)
        index_put(dd, x, (Ix([1, 1, 0]), Ix([2, 2, 2])), values, True, device=device)
    # Tensors on two devices: refused, and nothing is written.
    d, _ = x = make(dd, rng, (3, 4), "float32", device)
    here = dd.tensor([0, 2], device=device)
    there = dd.tensor([0, 2])
    row = dd.tensor([[1.0, 2.0, 3.0, 4.0]])
    for what, run in [
        ("`x[index] = value` with value on another device", lambda: d.__setitem__((here,), row)),
        ("`x[index] = value` with index on another device", lambda: d.__setitem__((there,), 1.0)),
        ("`x.index_put_((index,), values)` with values on another device", lambda: d.index_put_((here,), row)),
        ("`x.index_put_((index,), values, accumulate=True)` with values on another device", lambda: d.index_put_((here,), row, accumulate=True)),
        ("`x.index_put_((index,), values)` with index on another device", lambda: d.index_put_((there,), dd.tensor(1.0, device=device))),
    ]:
        before, version = storage(d), d._version
        try:
            run()
        except RuntimeError as error:
            if dc.is_stub(error):
                raise
            check_unchanged(x, before, version, what)
            continue
        except Exception as error:  # noqa: BLE001
            check.that(False, f"{what}: expected RuntimeError, got {type(error).__name__}; {DEVICE}")
        check.that(False, f"{what}: expected RuntimeError, got a result; {DEVICE}")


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


def random_indices(rng, shape):
    """Index tensors for index_put_: int64 tensors that broadcast, for some of the leading axes."""
    common = rng.choice([(), (3,), (2, 1), (1, 3), (2, 3), (4,)])
    indices = []
    for n in shape[: rng.randint(1, len(shape))]:
        sub = common[rng.randint(0, len(common)) :]
        count = 1
        for size in sub:
            count *= size
        indices.append(Ix(dc.nest([rng.randrange(-n, n) for _ in range(count)], sub)))
    return tuple(indices)


@case("random writes: indices, values that expand, plain and accumulating (seeded)")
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
        indices = random_indices(rng, shape)
        target = tuple(cells_of(x)[build(dd, indices)[1]].shape)
        value_shape = [1 if rng.random() < 0.25 else n for n in target[rng.randint(0, len(target)) :]]
        values = dc.random_pair(dd, rng, value_shape, dtype, draw=numbers)
        for accumulate in (None, True):
            ran = index_put(dd, x, indices, values, accumulate)
            check.that(ran, f"the test is wrong: PyTorch refuses x.index_put_(({build(dd, indices)[2]},), values)")

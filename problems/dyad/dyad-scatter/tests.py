"""Tests for dyad-scatter, a lesson of the chain `dyad` (the computing group).

`scatter_`, `scatter_add_`, and `index_add_` are run on the same tensors in dyad and in
PyTorch. For plain `scatter_` with repeated destination cells, PyTorch documents the
result as undefined: the cell must hold one of the values sent to it, and no specific
order is required. For `scatter_` without repeats, and for `scatter_add_` and
`index_add_` (with exact float values), the whole storage is compared with PyTorch
exactly.

Every error is compared by kind with PyTorch's, and a refused call must leave storage
and `_version` untouched.

Which case is written for which mutant:
    scatter_uses_all_of_src                                      worked_example, scatter_and_scatter_add
    scatter_add_overwrites                                       worked_example, scatter_and_scatter_add
    scatter_returns_none                                         worked_example, versions_and_views
    scatter_into_expanded_accepted                               errors
    scatter_overlap_not_checked                                  errors
    scatter_empty_index_checked                                  zero_d_and_empty
    scatter_scalar_accepted_in_add                               errors
    scatter_casts_src                                            errors
    scatter_version_not_raised                                   worked_example, versions_and_views
    index_add_broadcasts_source                                  worked_example, errors
    index_add_writes_once                                        worked_example, index_add_slices
    index_add_along_axis_zero                                    worked_example, index_add_slices
    index_add_always_runtime_error                               errors
    index_add_into_expanded_accepted                             errors
    index_add_overlap_not_checked                                errors
    index_add_returns_none                                       worked_example, versions_and_views
    scatters_on_the_host                                         kernel_calls
    zero_d_scatter_refused                                       zero_d_and_empty
"""

import itertools
import random

import torch

from learnai.judge import case, check
from learnai.kit import dyadcheck as dc

NAMES = ("float32", "float64", "int64", "bool")

SCATTER = (
    "scatter_(dim, index, src) writes the corner of src matching index.shape into self "
    "at _positions_along(self, dim, index, 'index') via put, bumps _version by 1, and "
    "returns self; no other cell changes"
)
SCATTER_REPEAT = (
    "when two elements of index in scatter_ name the same cell of self, the cell ends up "
    "holding one of the values sent to it, and no other cell changes"
)
SCATTER_ADD = (
    "scatter_add_(dim, index, src) adds every element in the corner of src matching "
    "index.shape into self at _positions_along(self, dim, index, 'index') via put_add, "
    "bumps _version by 1, and returns self"
)
INDEX_ADD = (
    "index_add_(dim, index, source) adds slice i of source to slice index[i] of self "
    "along dim via put_add, bumps _version by 1, and returns self; repeated indices "
    "accumulate every slice"
)
BEFORE = (
    "every check runs before any cell or _version changes: a call that raises leaves "
    "storage and _version as they were"
)
VERSION = (
    "an in-place scatter or index_add_ bumps _version by 1 (also when index is empty) "
    "and returns self"
)
EMPTY = (
    "an empty index in scatter_/scatter_add_ skips shape and index-dtype checks while "
    "still checking dim, devices, src dtype, and overlap and bumping _version; index_add_ "
    "runs all checks even when index is empty"
)
ZERO_D = (
    "a 0-d self, index, or src counts as one axis of one element in scatter_, "
    "scatter_add_, and index_add_"
)
NO_BROADCAST = (
    "index_add_ requires source to match self exactly on every axis other than dim: "
    "nothing broadcasts, so a size-1 axis on source off dim raises RuntimeError"
)
OOB = (
    "index_add_ does not wrap negative indices; out-of-range raises RuntimeError when "
    "self has two or more axes and dim is 0 or self.ndim - 1, and IndexError otherwise"
)
OVERLAP = (
    "scatter_, scatter_add_, and index_add_ refuse an expanded destination "
    "(_check_no_internal_overlap) and any index or source view sharing cells with self "
    "(_check_no_overlap)"
)
ERRORS = (
    "scatter_, scatter_add_, and index_add_ raise the same error kind as PyTorch 2.15 "
    "and leave storage and _version unchanged"
)
COST = (
    "each non-empty scatter_, scatter_add_, or index_add_ makes one put or put_add "
    "kernel call, no single-element write, no download, and at most 2 single-element reads "
    "for scatter_/scatter_add_ (4 for index_add_)"
)
DEVICE = (
    "tensors on different devices raise RuntimeError (also when index is empty) and "
    "leave storage and _version unchanged"
)


def numbers(rng, n, dtype):
    """Distinct values in quarters where floating point, so sums are exact in any order."""
    if dtype == "bool":
        return [rng.random() < 0.5 for _ in range(n)]
    start = rng.randint(-20, 20)
    order = list(range(start, start + n))
    rng.shuffle(order)
    return order if dtype == "int64" else [v / 4 for v in order]


def make(dd, rng, shape, dtype="float32", device=None, layout="strided"):
    build = dc.random_pair if layout == "plain" else dc.strided_pair
    return build(dd, rng, tuple(shape), dtype, device, draw=numbers)


def below(size):
    return lambda rng, n, dtype: [rng.randrange(size) for _ in range(n)]


def storage(d):
    return d._storage.device.download(d._storage.buffer)


def cells_of(x):
    d, t = x
    return torch.arange(d._storage.size).as_strided(
        tuple(t.shape), tuple(t.stride()), t.storage_offset()
    )


def name_of(t):
    return str(t.dtype).removeprefix("torch.")


def text(x):
    if x.dim() == 0:
        return f"a 0-d {name_of(x)} tensor"
    return f"({name_of(x)}, shape {tuple(x.shape)}, strides {tuple(x.stride())}, offset {x.storage_offset()})"


def same(a, b):
    return type(a) is type(b) and a == b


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


def check_outside(x, before, what, rule):
    covered = set(cells_of(x).reshape(-1).tolist())
    got = storage(x[0])
    for pos, old in enumerate(before):
        if pos not in covered and not same(got[pos], old):
            check.that(
                False,
                f"storage cell {pos} after {what}: x does not cover it, expected {old!r}, "
                f"got {got[pos]!r}; {rule}",
                f"{what}\n  storage before  {before}\n  storage after   {got}\n",
            )


def run_both(d_call, t_call, what, ok_rule, err_rule):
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
        check.that(refused is not None, f"{what}: expected a result, got {raised}; {ok_rule}")
        kind = dc.error_kind(refused)
        check.that(
            isinstance(error, kind),
            f"{what}: expected {kind.__name__}, got {type(error).__name__}; {err_rule}",
            f"{what}\n  PyTorch raises {type(refused).__name__}: "
            f"{' '.join(str(refused).split())[:200]}\n  dyad raises {raised}\n",
        )
        return None
    if refused is not None:
        kind = dc.error_kind(refused)
        check.that(
            False,
            f"{what}: expected {kind.__name__}, got a result; {err_rule}",
            f"{what}\n  PyTorch raises {type(refused).__name__}: "
            f"{' '.join(str(refused).split())[:200]}\n",
        )
    return (result,)


def check_scatter_cells(x, before, dim, t_index, t_src, what, rule):
    """For plain scatter_: verify every cell named once matches and repeated cells hold one sent value."""
    if t_index.numel() == 0:
        check.that(
            repr(storage(x[0])) == repr(before),
            f"storage of x after {what} with empty index: expected unchanged; {EMPTY}",
        )
        return False
    cells_t = cells_of(x)
    c1 = cells_t.reshape(1) if cells_t.dim() == 0 else cells_t
    i1 = t_index.reshape(1) if t_index.dim() == 0 else t_index
    d_norm = dim % c1.dim()
    positions = c1.gather(d_norm, i1)
    if isinstance(t_src, torch.Tensor):
        s1 = t_src.reshape(1) if t_src.dim() == 0 else t_src
        corner = s1[tuple(slice(0, n) for n in i1.shape)]
        vals = corner.reshape(-1).tolist()
    else:
        val = torch.tensor(t_src).to(x[1].dtype).item()
        vals = [val] * i1.numel()
    sent = {}
    for pos, val in zip(positions.reshape(-1).tolist(), vals, strict=True):
        sent.setdefault(pos, []).append(val)
    got = storage(x[0])
    repeated = False
    for pos, old in enumerate(before):
        now = got[pos]
        options = sent.get(pos)
        if options is None:
            if not same(now, old):
                check.that(
                    False,
                    f"storage cell {pos} after {what}: not named by index, expected {old!r}, "
                    f"got {now!r}; {rule}",
                    f"{what}\n  storage before  {before}\n  storage after   {got}\n",
                )
        elif all(same(v, options[0]) for v in options):
            if not same(now, options[0]):
                check.that(
                    False,
                    f"storage cell {pos} after {what}: expected {options[0]!r}, got {now!r}; {rule}",
                    f"{what}\n  storage before  {before}\n  storage after   {got}\n",
                )
        else:
            repeated = True
            if not any(same(now, v) for v in options):
                shown = ", ".join(sorted({repr(v) for v in options}))
                check.that(
                    False,
                    f"storage cell {pos} after {what}: named {len(options)} times, expected one "
                    f"of ({shown}), got {now!r}; {SCATTER_REPEAT}",
                    f"{what}\n  storage before  {before}\n  storage after   {got}\n",
                )
    return repeated


def do_scatter(dd, method, x, dim, index, src, rule=None, err_rule=ERRORS, name="x"):
    """Run `x.scatter_(dim, index, src)` or `scatter_add_` in both libraries."""
    d_idx, t_idx = index if isinstance(index, tuple) else (index, index)
    d_src, t_src = src if isinstance(src, tuple) else (src, src)
    src_desc = text(t_src) if isinstance(t_src, torch.Tensor) else repr(t_src)
    idx_desc = text(t_idx) if isinstance(t_idx, torch.Tensor) else repr(t_idx)
    what = f"`{name}.{method}({dim}, index={idx_desc}, src={src_desc})` on {name}={text(x[1])}"
    ok_rule = rule or (SCATTER if method == "scatter_" else SCATTER_ADD)
    before, version = storage(x[0]), x[0]._version
    ran = run_both(
        lambda: getattr(x[0], method)(dim, d_idx, d_src),
        lambda: getattr(x[1], method)(dim, t_idx, t_src),
        what, ok_rule, err_rule,
    )  # fmt: skip
    if ran is None:
        check_unchanged(x, before, version, what)
        return False
    check.that(
        ran[0] is x[0],
        f"return value of {what}: expected x itself (`result is x`), got {type(ran[0]).__name__}; {VERSION}",
    )
    check.that(
        x[0]._version == version + 1,
        f"_version after {what}: expected {version + 1}, got {x[0]._version}; {VERSION}",
    )
    if method == "scatter_":
        repeated = check_scatter_cells(x, before, dim, t_idx, t_src, what, ok_rule)
        if repeated:
            x[1].copy_(torch.tensor(x[0].tolist(), dtype=x[1].dtype))
        else:
            dc.check(x[0], x[1], what, dd=dd, exact=True, rule=ok_rule)
    else:
        dc.check(x[0], x[1], what, dd=dd, exact=True, rule=ok_rule)
        check_outside(x, before, what, ok_rule)
    return True


def do_index_add(dd, x, dim, index, source, rule=INDEX_ADD, err_rule=ERRORS, name="x"):
    """Run `x.index_add_(dim, index, source)` in both libraries."""
    d_idx, t_idx = index if isinstance(index, tuple) else (index, index)
    d_src, t_src = source if isinstance(source, tuple) else (source, source)
    idx_desc = text(t_idx) if isinstance(t_idx, torch.Tensor) else repr(t_idx)
    src_desc = text(t_src) if isinstance(t_src, torch.Tensor) else repr(t_src)
    what = f"`{name}.index_add_({dim}, index={idx_desc}, source={src_desc})` on {name}={text(x[1])}"
    before, version = storage(x[0]), x[0]._version
    ran = run_both(
        lambda: x[0].index_add_(dim, d_idx, d_src),
        lambda: x[1].index_add_(dim, t_idx, t_src),
        what, rule, err_rule,
    )  # fmt: skip
    if ran is None:
        check_unchanged(x, before, version, what)
        return False
    check.that(
        ran[0] is x[0],
        f"return value of {what}: expected x itself (`result is x`), got {type(ran[0]).__name__}; {VERSION}",
    )
    check.that(
        x[0]._version == version + 1,
        f"_version after {what}: expected {version + 1}, got {x[0]._version}; {VERSION}",
    )
    dc.check(x[0], x[1], what, dd=dd, exact=True, rule=rule)
    check_outside(x, before, what, rule)
    return True


@case("the statement's examples: corner-sliced scatter_, accumulating scatter_add_, and index_add_", public=True)
def worked_example(ctx):
    dd = ctx.solution
    # Main example: scatter_ with larger src (only corner used)
    x = dc.pair(dd, [[0.0] * 4, [0.0] * 4], "float32")
    idx = dc.pair(dd, [[2, 0], [3, 1]], "int64")
    src = dc.pair(dd, [[10.0, 20.0, 99.0], [30.0, 40.0, 99.0]], "float32")
    do_scatter(dd, "scatter_", x, 1, idx, src)
    check.that(
        x[0].tolist() == [[20.0, 0.0, 10.0, 0.0], [0.0, 40.0, 0.0, 30.0]],
        f"worked example scatter_: got {x[0].tolist()}; {SCATTER}",
    )

    # scatter_add_ with repeated indices
    x2 = dc.pair(dd, [[0.0] * 4, [0.0] * 4], "float32")
    idx_rep = dc.pair(dd, [[1, 1, 3], [0, 2, 0]], "int64")
    src_rep = dc.pair(dd, [[1.0, 2.0, 4.0], [8.0, 16.0, 32.0]], "float32")
    do_scatter(dd, "scatter_add_", x2, 1, idx_rep, src_rep)
    check.that(
        x2[0].tolist() == [[0.0, 3.0, 0.0, 4.0], [40.0, 0.0, 16.0, 0.0]],
        f"worked example scatter_add_: got {x2[0].tolist()}; {SCATTER_ADD}",
    )

    # One-hot rows via scalar scatter_
    oh = dc.pair(dd, [[0.0] * 4 for _ in range(3)], "float32")
    ids = dc.pair(dd, [[2], [0], [3]], "int64")
    do_scatter(dd, "scatter_", oh, 1, ids, 1.0)

    # index_add_ along dim 0 with repeated row 2
    x4 = dc.pair(dd, [[0.0] * 4 for _ in range(3)], "float32")
    rows = dc.pair(dd, [2, 0, 2], "int64")
    source = dc.pair(
        dd,
        [[1.0, 2.0, 3.0, 4.0], [10.0, 20.0, 30.0, 40.0], [100.0, 200.0, 300.0, 400.0]],
        "float32",
    )
    do_index_add(dd, x4, 0, rows, source)
    check.that(
        x4[0].tolist() == [[10.0, 20.0, 30.0, 40.0], [0.0, 0.0, 0.0, 0.0], [101.0, 202.0, 303.0, 404.0]],
        f"worked example index_add_ dim 0: got {x4[0].tolist()}; {INDEX_ADD}",
    )

    # index_add_ along dim 1 with repeated column 3
    x5 = dc.pair(dd, [[0.0] * 4 for _ in range(2)], "float32")
    cols = dc.pair(dd, [3, 1, 3], "int64")
    csrc = dc.pair(dd, [[1.0, 2.0, 4.0], [10.0, 20.0, 40.0]], "float32")
    do_index_add(dd, x5, 1, cols, csrc)

    # Last table row: index_add_ rejects broadcasting a size-1 off-dim axis
    x6 = dc.pair(dd, [[0.0] * 4 for _ in range(3)], "float32")
    ran = do_index_add(
        dd, x6, 0, dc.pair(dd, [1], "int64"), dc.pair(dd, [[1.0]], "float32"), err_rule=NO_BROADCAST
    )
    check.that(not ran, "the test is wrong: PyTorch accepts size-1 off-dim broadcasting in index_add_")


@case("scatter_ and scatter_add_ across axes, views, larger src, repeats, wraparound, and bool", public=True)
def scatter_and_scatter_add(ctx):
    dd = ctx.solution
    rng = random.Random(ctx.seed)
    for shape in [(5,), (3, 4), (1, 4), (2, 3, 4), (2, 1, 4)]:
        for dtype in NAMES if len(shape) < 3 else ("float32", "int64"):
            for dim in range(-len(shape), len(shape)):
                d_norm = dim % len(shape)
                size = shape[d_norm]
                # Smaller off-dim index, larger src (corner slicing)
                idx_shape = [rng.randint(1, n) for n in shape]
                idx_shape[d_norm] = rng.randint(1, min(size, 3) + 2)
                src_shape = [n + rng.randint(0, 2) for n in idx_shape]
                x = make(dd, rng, shape, dtype, layout="strided")
                idx = dc.strided_pair(dd, rng, idx_shape, "int64", draw=below(size))
                src = make(dd, rng, src_shape, dtype, layout="strided")
                do_scatter(dd, "scatter_", x, dim, idx, src)
                # Scalar scatter_
                scalar = {"float32": 2.5, "float64": -1.25, "int64": 7, "bool": True}[dtype]
                do_scatter(dd, "scatter_", x, dim, idx, scalar)
                # scatter_add_ with explicit repeats
                x_add = make(dd, rng, shape, dtype, layout="strided")
                do_scatter(dd, "scatter_add_", x_add, dim, idx, src)

    # Repeated indices in plain scatter_: cell holds one of the sent values, never requires last-wins
    x_rep = dc.pair(dd, [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], "float32")
    do_scatter(
        dd, "scatter_", x_rep, 1,
        dc.pair(dd, [[0, 0, 2], [1, 1, 1]], "int64"),
        dc.pair(dd, [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], "float32"),
        rule=SCATTER_REPEAT,
    )  # fmt: skip

    # int64 wraparound in scatter_add_
    big = 2**62
    x_big = dc.pair(dd, [big, 1], "int64")
    do_scatter(
        dd, "scatter_add_", x_big, 0,
        dc.pair(dd, [0, 0, 1], "int64"),
        dc.pair(dd, [big, big, 7], "int64"),
    )  # fmt: skip

    # bool logical-or in scatter_add_ (300 trues into cell 0 stays True / 1)
    x_bool = dc.pair(dd, [False, False, True], "bool")
    do_scatter(
        dd, "scatter_add_", x_bool, 0,
        dc.pair(dd, [0] * 300 + [1, 2], "int64"),
        dc.pair(dd, [True] * 301 + [False], "bool"),
    )  # fmt: skip
    dc.check(
        x_bool[0].long().sum(), x_bool[1].long().sum(),
        "x_bool.long().sum() after bool scatter_add_", dd=dd, exact=True, rule=SCATTER_ADD,
    )


@case("index_add_ across axes, negative dim, strided views, 0-d index, repeats, wraparound, and bool", public=True)
def index_add_slices(ctx):
    dd = ctx.solution
    rng = random.Random(ctx.seed)
    for shape in [(5,), (3, 4), (1, 4), (3, 1), (2, 3, 4), (2, 1, 4)]:
        for dtype in NAMES if len(shape) < 3 else ("float32", "int64"):
            for dim in range(-len(shape), len(shape)):
                d_norm = dim % len(shape)
                size = shape[d_norm]
                x = make(dd, rng, shape, dtype, layout="strided")
                # 1-D index with repeats
                picks = [rng.randrange(size) for _ in range(5)]
                src_shape = list(shape)
                src_shape[d_norm] = 5
                source = make(dd, rng, src_shape, dtype, layout="strided")
                do_index_add(dd, x, dim, dc.pair(dd, picks, "int64"), source)
                # 0-d index: one slice
                one_shape = list(shape)
                one_shape[d_norm] = 1
                one_src = make(dd, rng, one_shape, dtype, layout="strided")
                do_index_add(dd, x, dim, dc.pair(dd, rng.randrange(size), "int64"), one_src)

    # int64 wraparound
    big = 2**62
    x_big = dc.pair(dd, [big, 1], "int64")
    do_index_add(
        dd, x_big, 0,
        dc.pair(dd, [0, 0, 1], "int64"),
        dc.pair(dd, [big, big, 7], "int64"),
    )  # fmt: skip

    # bool logical-or
    x_bool = dc.pair(dd, [False, False, True], "bool")
    do_index_add(
        dd, x_bool, 0,
        dc.pair(dd, [0] * 300 + [1, 2], "int64"),
        dc.pair(dd, [True] * 301 + [False], "bool"),
    )  # fmt: skip
    dc.check(
        x_bool[0].long().sum(), x_bool[1].long().sum(),
        "x_bool.long().sum() after bool index_add_", dd=dd, exact=True, rule=INDEX_ADD,
    )


@case("0-d tensors count as one element, and empty index rules for scatter_ vs index_add_", public=True)
def zero_d_and_empty(ctx):
    dd = ctx.solution
    rng = random.Random(ctx.seed)
    # 0-d scatter_ and scatter_add_
    for method in ("scatter_", "scatter_add_"):
        s = dc.pair(dd, 5.0, "float32")
        do_scatter(dd, method, s, 0, dc.pair(dd, 0, "int64"), dc.pair(dd, 2.0, "float32"), ZERO_D, name="s")
        do_scatter(dd, method, s, -1, dc.pair(dd, [0], "int64"), dc.pair(dd, [3.0, 9.0], "float32"), ZERO_D, name="s")
        do_scatter(dd, method, s, 0, dc.pair(dd, 0, "int64"), dc.pair(dd, [1.5], "float32"), ZERO_D, name="s")
        do_scatter(dd, method, s, 0, dc.pair(dd, [0], "int64"), dc.pair(dd, 1.5, "float32"), ZERO_D, name="s")
        v = dc.pair(dd, [5.0, 6.0], "float32")
        do_scatter(dd, method, v, 0, dc.pair(dd, 1, "int64"), dc.pair(dd, 2.0, "float32"), ZERO_D, name="v")
        do_scatter(dd, method, v, 0, dc.pair(dd, 1, "int64"), dc.pair(dd, [2.0], "float32"), ZERO_D, name="v")
    do_scatter(dd, "scatter_", dc.pair(dd, 5.0, "float32"), 0, dc.pair(dd, 0, "int64"), 9.0, ZERO_D, name="s")
    do_scatter(dd, "scatter_", dc.pair(dd, [5.0, 6.0], "float32"), 0, dc.pair(dd, 1, "int64"), 7.0, ZERO_D, name="v")

    # 0-d index_add_
    s = dc.pair(dd, 5.0, "float32")
    do_index_add(dd, s, 0, dc.pair(dd, 0, "int64"), dc.pair(dd, 2.5, "float32"), ZERO_D, name="s")
    do_index_add(dd, s, -1, dc.pair(dd, [0], "int64"), dc.pair(dd, 1.5, "float32"), ZERO_D, name="s")
    check.that(
        not do_index_add(dd, s, 0, dc.pair(dd, [0, 0], "int64"), dc.pair(dd, 1.0, "float32"), err_rule=ZERO_D, name="s"),
        "the test is wrong: PyTorch accepts 2 indices with 0-d source",
    )
    check.that(
        not do_index_add(dd, s, 0, dc.pair(dd, [1], "int64"), dc.pair(dd, 1.0, "float32"), err_rule=OOB, name="s"),
        "the test is wrong: PyTorch accepts index 1 on 0-d self",
    )

    # Empty index in scatter_ and scatter_add_: skips index dtype, rank, and sizes; checks dim and src dtype
    for method in ("scatter_", "scatter_add_"):
        x = make(dd, rng, (3, 4), "float32")
        for idx_shape, idx_dtype, src_shape in [
            ((0,), "int64", (0,)),
            ((0,), "float32", (3, 4)),
            ((0, 5, 2), "int64", (1,)),
            ((0, 5), "bool", (3, 4)),
        ]:
            idx = dc.random_pair(dd, rng, idx_shape, idx_dtype)
            src = dc.random_pair(dd, rng, src_shape, "float32")
            ran = do_scatter(dd, method, x, 0, idx, src, EMPTY)
            check.that(ran, f"the test is wrong: PyTorch refuses empty index {idx_shape} in {method}")
        # dim out of range and src dtype mismatch still fail on empty index
        empty_idx = dc.random_pair(dd, rng, (0,), "int64")
        check.that(
            not do_scatter(dd, method, x, 5, empty_idx, dc.random_pair(dd, rng, (3, 4), "float32"), err_rule=EMPTY),
            "the test is wrong",
        )
        check.that(
            not do_scatter(dd, method, x, 0, empty_idx, dc.random_pair(dd, rng, (3, 4), "int64"), err_rule=EMPTY),
            "the test is wrong",
        )
    do_scatter(dd, "scatter_", make(dd, rng, (3, 4), "float32"), 0, dc.random_pair(dd, rng, (0,), "int64"), 2.0, EMPTY)
    # Scalar and invalid non-tensor src must still be validated when index is empty
    x_empty = make(dd, rng, (3, 4), "float32")
    empty_idx = dc.random_pair(dd, rng, (0,), "int64")
    check.that(
        not do_scatter(dd, "scatter_add_", x_empty, 0, empty_idx, 1.0, err_rule=EMPTY),
        "the test is wrong: PyTorch accepts scalar src in scatter_add_ with empty index",
    )
    check.that(
        not do_scatter(dd, "scatter_", x_empty, 0, empty_idx, None, err_rule=EMPTY),
        "the test is wrong: PyTorch accepts None src in scatter_ with empty index",
    )

    # Empty index in index_add_: all checks still run
    x = make(dd, rng, (3, 4), "float32")
    do_index_add(dd, x, 0, dc.random_pair(dd, rng, (0,), "int64"), dc.random_pair(dd, rng, (0, 4), "float32"), EMPTY)
    do_index_add(dd, x, 1, dc.random_pair(dd, rng, (0,), "int64"), dc.random_pair(dd, rng, (3, 0), "float32"), EMPTY)
    for idx_dtype, src_shape, src_dtype in [
        ("float32", (0, 4), "float32"),
        ("int64", (0, 5), "float32"),
        ("int64", (0,), "float32"),
        ("int64", (2, 4), "float32"),
        ("int64", (0, 4), "int64"),
    ]:
        ran = do_index_add(
            dd, x, 0,
            dc.random_pair(dd, rng, (0,), idx_dtype),
            dc.random_pair(dd, rng, src_shape, src_dtype),
            err_rule=EMPTY,
        )  # fmt: skip
        check.that(not ran, "the test is wrong: PyTorch accepts invalid empty index_add_")


@case("errors: no broadcasting in index_add_, out-of-range kinds, overlap, expanded target, bad types", public=True)
def errors(ctx):
    dd = ctx.solution
    rng = random.Random(ctx.seed)
    x = make(dd, rng, (3, 4), "float32", layout="plain")

    # index_add_ rejects broadcasting a size-1 off-dim axis (and other bad source shapes)
    for dim, idx_data, src_shape in [
        (0, [1], (1, 1)),
        (0, [0, 2], (2, 1)),
        (1, [1], (1, 1)),
        (1, [1, 2], (1, 2)),
        (0, [1], (1, 5)),
        (0, [1], (1, 3)),
        (0, [1, 2], (1, 4)),
        (0, [1], (2, 4)),
        (0, [1], (1, 4, 1)),
        (0, [1], (4,)),
    ]:
        ran = do_index_add(
            dd, x, dim,
            dc.pair(dd, idx_data, "int64"),
            dc.random_pair(dd, rng, src_shape, "float32"),
            err_rule=NO_BROADCAST,
        )  # fmt: skip
        check.that(not ran, f"the test is wrong: PyTorch accepts index_add_({dim}, {idx_data}, shape {src_shape})")

    # index_add_ out-of-range error kinds across 1-D, 2-D, 3-D, 4-D (RuntimeError at ends of >=2-D, else IndexError)
    for shape in [(4,), (3, 4), (2, 3, 4), (2, 3, 4, 5)]:
        target = make(dd, rng, shape, "float32", layout="strided")
        for dim in range(-len(shape), len(shape)):
            part = list(shape)
            part[dim % len(shape)] = 1
            src = make(dd, rng, part, "float32", layout="plain")
            for bad in (99, -1):
                ran = do_index_add(dd, target, dim, dc.pair(dd, [bad], "int64"), src, err_rule=OOB)
                check.that(not ran, f"the test is wrong: PyTorch accepts OOB {bad} in index_add_")

    # scatter_ and scatter_add_ bad types, dtypes, shapes, OOB
    check.that(not do_scatter(dd, "scatter_add_", x, 0, dc.pair(dd, [[0]], "int64"), 1.0), "the test is wrong")
    check.that(not do_scatter(dd, "scatter_add_", x, 0, dc.pair(dd, [[0]], "int64"), True), "the test is wrong")
    check.that(not do_scatter(dd, "scatter_", x, 0, [[0]], 1.0), "the test is wrong")
    check.that(not do_scatter(dd, "scatter_", x, 0, dc.pair(dd, [[0]], "int64"), [1.0]), "the test is wrong")
    check.that(not do_scatter(dd, "scatter_", x, 0, dc.pair(dd, [[0]], "int64"), None), "the test is wrong")
    check.that(not do_scatter(dd, "scatter_", x, 0, dc.pair(dd, [[0]], "int64"), 1e40), "the test is wrong")
    ints = make(dd, rng, (3, 4), "int64", layout="plain")
    check.that(not do_scatter(dd, "scatter_", ints, 0, dc.pair(dd, [[0]], "int64"), float("nan")), "the test is wrong: nan into int64")
    check.that(not do_scatter(dd, "scatter_", ints, 0, dc.pair(dd, [[0]], "int64"), 1e30), "the test is wrong: 1e30 into int64")
    check.that(do_scatter(dd, "scatter_", ints, 0, dc.pair(dd, [[0]], "int64"), 2.5), "the test is wrong: 2.5 into int64")

    for method in ("scatter_", "scatter_add_"):
        for dim, idx, src in [
            (0, dc.pair(dd, [[0, 1]], "int64"), dc.pair(dd, [[1, 2]], "int64")),  # wrong src dtype
            (0, dc.pair(dd, [[0.0]], "float32"), dc.pair(dd, [[1.0]], "float32")),  # wrong index dtype
            (0, dc.pair(dd, [[True]], "bool"), dc.pair(dd, [[1.0]], "float32")),  # bool index
            (0, dc.pair(dd, [[3]], "int64"), dc.pair(dd, [[1.0]], "float32")),  # OOB high
            (0, dc.pair(dd, [[-1]], "int64"), dc.pair(dd, [[1.0]], "float32")),  # OOB negative
            (2, dc.pair(dd, [[0]], "int64"), dc.pair(dd, [[1.0]], "float32")),  # dim OOB
            (0, dc.pair(dd, [0, 1], "int64"), dc.pair(dd, [1.0, 2.0], "float32")),  # index ndim != self ndim
            (0, dc.pair(dd, [[0, 1, 2, 3, 4]], "int64"), dc.random_pair(dd, rng, (1, 5), "float32")),  # index > self off dim
            (0, dc.pair(dd, [[0, 1], [1, 0]], "int64"), dc.random_pair(dd, rng, (2, 1), "float32")),  # index > src
            (0, dc.pair(dd, [[0, 1], [1, 0]], "int64"), dc.random_pair(dd, rng, (3,), "float32")),  # src fewer axes (IndexError)
            (0, dc.pair(dd, [[0, 1], [1, 0]], "int64"), dc.random_pair(dd, rng, (2, 2, 2), "float32")),  # src more axes
        ]:
            check.that(not do_scatter(dd, method, x, dim, idx, src), "the test is wrong")

    # index_add_ bad argument types and dtypes
    check.that(not do_index_add(dd, x, 0, [0], dc.random_pair(dd, rng, (1, 4), "float32")), "the test is wrong")
    check.that(not do_index_add(dd, x, 0, dc.pair(dd, [0], "int64"), 1.0), "the test is wrong")
    check.that(not do_index_add(dd, x, 0, dc.pair(dd, [[0]], "int64"), dc.random_pair(dd, rng, (1, 4), "float32")), "the test is wrong")
    check.that(not do_index_add(dd, x, 0, dc.pair(dd, [0.0], "float32"), dc.random_pair(dd, rng, (1, 4), "float32")), "the test is wrong")
    check.that(not do_index_add(dd, x, 0, dc.pair(dd, [0], "int64"), dc.random_pair(dd, rng, (1, 4), "int64")), "the test is wrong")
    check.that(not do_index_add(dd, x, 2, dc.pair(dd, [0], "int64"), dc.random_pair(dd, rng, (1, 4), "float32")), "the test is wrong")

    # Expanded destination refused for all three (also when index is empty in scatter_)
    base = dc.pair(dd, [0.0], "float32")
    wide = (base[0].expand(3), base[1].expand(3))
    idx3 = dc.pair(dd, [0, 1, 0], "int64")
    src3 = dc.pair(dd, [1.0, 2.0, 3.0], "float32")
    check.that(not do_scatter(dd, "scatter_", wide, 0, idx3, src3, err_rule=OVERLAP, name="b.expand(3)"), "the test is wrong")
    check.that(not do_scatter(dd, "scatter_", wide, 0, dc.random_pair(dd, rng, (0,), "int64"), src3, err_rule=OVERLAP, name="b.expand(3)"), "the test is wrong")
    check.that(not do_scatter(dd, "scatter_add_", wide, 0, idx3, src3, err_rule=OVERLAP, name="b.expand(3)"), "the test is wrong")
    check.that(not do_index_add(dd, wide, 0, idx3, src3, err_rule=OVERLAP, name="b.expand(3)"), "the test is wrong")

    # Overlapping views of self refused for all three (including empty index in scatter_/scatter_add_)
    y = make(dd, rng, (3, 4), "float32", layout="plain")
    rows_idx = dc.pair(dd, [[0, 1, 2, 0]], "int64")
    empty_idx = dc.random_pair(dd, rng, (0,), "int64")
    check.that(not do_scatter(dd, "scatter_", y, 0, rows_idx, y, err_rule=OVERLAP, name="y"), "the test is wrong")
    check.that(not do_scatter(dd, "scatter_", y, 0, empty_idx, y, err_rule=OVERLAP, name="y"), "the test is wrong")
    check.that(not do_scatter(dd, "scatter_", y, 0, rows_idx, (y[0][1:], y[1][1:]), err_rule=OVERLAP, name="y"), "the test is wrong")
    check.that(not do_scatter(dd, "scatter_add_", y, 0, rows_idx, y, err_rule=OVERLAP, name="y"), "the test is wrong")
    check.that(not do_scatter(dd, "scatter_add_", y, 0, empty_idx, y, err_rule=OVERLAP, name="y"), "the test is wrong")
    check.that(not do_index_add(dd, y, 0, dc.pair(dd, [0, 1], "int64"), (y[0][:2], y[1][:2]), err_rule=OVERLAP, name="y"), "the test is wrong")
    check.that(not do_index_add(dd, y, 0, dc.pair(dd, [0, 1, 2], "int64"), y, err_rule=OVERLAP, name="y"), "the test is wrong")
    # Overlapping int64 index tensor refused
    n = dc.pair(dd, [0, 1, 2, 3, 4, 5], "int64")
    check.that(not do_scatter(dd, "scatter_", n, 0, n, 7, err_rule=OVERLAP, name="n"), "the test is wrong")
    check.that(not do_scatter(dd, "scatter_add_", n, 0, n, dc.pair(dd, [1] * 6, "int64"), err_rule=OVERLAP, name="n"), "the test is wrong")
    check.that(not do_index_add(dd, n, 0, n, dc.pair(dd, [1] * 6, "int64"), err_rule=OVERLAP, name="n"), "the test is wrong")


@case("versions and views: views see writes, _version bumps by 1, and src is untouched")
def versions_and_views(ctx):
    dd = ctx.solution
    rng = random.Random(ctx.seed)
    d, t = make(dd, rng, (4, 5), "float32", layout="plain")
    sub_d, sub_t = d[1:3, 1:5], t[1:3, 1:5]
    start = d._version
    # Write through the view sub_d
    idx = dc.pair(dd, [[2, 0], [3, 1]], "int64")
    src = dc.pair(dd, [[1.5, 2.5, 9.0], [3.5, 4.5, 9.0]], "float32")
    got = sub_d.scatter_(1, idx[0], src[0])
    sub_t.scatter_(1, idx[1], src[1])
    check.that(got is sub_d, f"scatter_ return value: expected self; {VERSION}")
    got2 = sub_d.scatter_add_(1, idx[0], src[0])
    sub_t.scatter_add_(1, idx[1], src[1])
    check.that(got2 is sub_d, f"scatter_add_ return value: expected self; {VERSION}")
    got3 = sub_d.index_add_(0, dd.tensor([1, 1]), dd.ones(2, 4))
    sub_t.index_add_(0, torch.tensor([1, 1]), torch.ones(2, 4))
    check.that(got3 is sub_d, f"index_add_ return value: expected self; {VERSION}")
    dc.check(d, t, "base tensor after writes through view", dd=dd, exact=True, rule=SCATTER)
    check.that(
        d._version == sub_d._version == start + 3,
        f"_version after 3 writes through view: expected {start + 3}, got {d._version} and {sub_d._version}; {VERSION}",
    )
    # Empty index still bumps _version by 1
    empty = dd.tensor([], dtype=dd.int64)
    d.scatter_(0, empty, dd.zeros(0))
    d.scatter_add_(0, empty, dd.zeros(0))
    d.index_add_(0, empty, dd.zeros(0, 5))
    check.that(
        d._version == start + 6,
        f"_version after 3 empty-index calls: expected {start + 6}, got {d._version}; {VERSION}",
    )
    check.that(src[0]._version == 0, f"src._version after scatter_ and scatter_add_: expected 0, got {src[0]._version}; {SCATTER}")


@case("on a device that counts calls: one put or put_add call per write, no host write, no download")
def kernel_calls(ctx):
    dd = ctx.solution
    device = dc.counting_device(dd)
    rng = random.Random(ctx.seed)
    x = make(dd, rng, (2, 3, 4), "float32", device)
    idx_sc = dc.random_pair(dd, rng, (2, 2, 3), "int64", device, draw=below(3))
    src_sc = dc.random_pair(dd, rng, (2, 3, 4), "float32", device, draw=numbers)
    idx_ia = dc.random_pair(dd, rng, (5,), "int64", device, draw=below(3))
    src_ia = dc.random_pair(dd, rng, (2, 5, 4), "float32", device, draw=numbers)
    runs = [
        ("x.scatter_(1, idx, src)", "put", 2, lambda: x[0].scatter_(1, idx_sc[0], src_sc[0])),
        ("x.scatter_(1, idx, 2.5)", "put", 2, lambda: x[0].scatter_(1, idx_sc[0], 2.5)),
        ("x.scatter_add_(1, idx, src)", "put_add", 2, lambda: x[0].scatter_add_(1, idx_sc[0], src_sc[0])),
        ("x.index_add_(1, idx, source)", "put_add", 4, lambda: x[0].index_add_(1, idx_ia[0], src_ia[0])),
    ]
    for what, kernel, max_reads, run in runs:
        device.reset()
        try:
            run()
        except Exception as error:
            if dc.is_stub(error):
                raise
            check.that(False, f"{what} on counting device: raised {type(error).__name__}: {error}; {COST}")
        calls = dict(device.calls)
        other = "put_add" if kernel == "put" else "put"
        check.that(
            calls.get(kernel, 0) == 1 and calls.get(other, 0) == 0 and calls.get("write", 0) == 0,
            f"device calls during {what}: expected 1 {kernel}, 0 {other}, 0 write; got {calls}; {COST}",
            f"{what}\n  all calls  {calls}\n",
        )
        check.that(
            calls.get("download", 0) == 0 and calls.get("read", 0) <= max_reads,
            f"device calls during {what}: expected 0 downloads and at most {max_reads} reads; got {calls}; {COST}",
            f"{what}\n  all calls  {calls}\n",
        )


@case("scatter_, scatter_add_, and index_add_ on an opaque device, and cross-device errors")
def devices(ctx):
    dd = ctx.solution
    device = dc.opaque_device(dd)
    rng = random.Random(ctx.seed)
    for dtype in NAMES:
        x = make(dd, rng, (2, 3, 4), dtype, device)
        idx = dc.strided_pair(dd, rng, (2, 2, 3), "int64", device, draw=below(3))
        src = make(dd, rng, (2, 3, 4), dtype, device)
        do_scatter(dd, "scatter_", x, 1, idx, src)
        do_scatter(dd, "scatter_add_", x, 1, idx, src)
        idx_ia = dc.random_pair(dd, rng, (4,), "int64", device, draw=below(4))
        src_ia = make(dd, rng, (2, 3, 4), dtype, device)
        do_index_add(dd, x, -1, idx_ia, src_ia)

    # Cross-device calls must raise RuntimeError and touch nothing (including empty index)
    x = make(dd, rng, (3, 4), "float32", device)
    d = x[0]
    idx_here = dd.tensor([[0, 1]], device=device)
    idx_there = dd.tensor([[0, 1]])
    src_here = dd.ones(1, 2, device=device)
    src_there = dd.ones(1, 2)
    ia_here = dd.tensor([0, 2], device=device)
    ia_there = dd.tensor([0, 2])
    ia_src_here = dd.ones(2, 4, device=device)
    ia_src_there = dd.ones(2, 4)
    for what, call in [
        ("scatter_ with index on another device", lambda: d.scatter_(0, idx_there, src_here)),
        ("scatter_ with src on another device", lambda: d.scatter_(0, idx_here, src_there)),
        ("scatter_ with empty index on another device", lambda: d.scatter_(0, dd.zeros(0, dtype=dd.int64), src_here)),
        ("scatter_add_ with src on another device", lambda: d.scatter_add_(0, idx_here, src_there)),
        ("index_add_ with index on another device", lambda: d.index_add_(0, ia_there, ia_src_here)),
        ("index_add_ with source on another device", lambda: d.index_add_(0, ia_here, ia_src_there)),
    ]:
        before, version = storage(d), d._version
        try:
            call()
        except RuntimeError as error:
            if dc.is_stub(error):
                raise
            check_unchanged(x, before, version, what)
            continue
        except Exception as error:  # noqa: BLE001
            check.that(False, f"{what}: expected RuntimeError, got {type(error).__name__}; {DEVICE}")
        check.that(False, f"{what}: expected RuntimeError, got a result; {DEVICE}")


@case("random shapes, axes, views, corner slices, and repeats (seeded)")
def random_scatters(ctx):
    dd = ctx.solution
    rng = random.Random(ctx.seed)
    shapes = [(5,), (3, 4), (4, 3), (1, 5), (2, 3, 4), (3, 1, 2)]
    for _ in range(36):
        shape = rng.choice(shapes)
        dtype = rng.choice(NAMES)
        layout = rng.choice(["plain", "strided"])
        dim = rng.randrange(-len(shape), len(shape))
        d_norm = dim % len(shape)
        size = shape[d_norm]

        # scatter_ and scatter_add_
        idx_shape = [rng.randint(1, n) for n in shape]
        idx_shape[d_norm] = rng.randint(1, size + 2)
        src_shape = [n + rng.randint(0, 2) for n in idx_shape]
        idx = dc.random_pair(dd, rng, idx_shape, "int64", draw=below(size))
        src = make(dd, rng, src_shape, dtype, layout=rng.choice(["plain", "strided"]))
        x1 = make(dd, rng, shape, dtype, layout=layout)
        do_scatter(dd, "scatter_", x1, dim, idx, src)
        x2 = make(dd, rng, shape, dtype, layout=layout)
        do_scatter(dd, "scatter_add_", x2, dim, idx, src)

        # index_add_
        k = rng.randint(1, 5)
        ia_idx = dc.random_pair(dd, rng, (k,), "int64", draw=below(size))
        ia_shape = list(shape)
        ia_shape[d_norm] = k
        ia_src = make(dd, rng, ia_shape, dtype, layout=rng.choice(["plain", "strided"]))
        x3 = make(dd, rng, shape, dtype, layout=layout)
        do_index_add(dd, x3, dim, ia_idx, ia_src)

    # Make sure itertools is exercised in a multi-index sanity check
    for dims in itertools.product((0, 1), repeat=2):
        x = dc.pair(dd, [[0, 0], [0, 0]], "int64")
        do_scatter(
            dd, "scatter_add_", x, dims[0],
            dc.pair(dd, [[dims[1], dims[1]], [0, 1]], "int64"),
            dc.pair(dd, [[3, 4], [5, 6]], "int64"),
        )  # fmt: skip

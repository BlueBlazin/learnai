"""Tests for dyad-permute-squeeze, lesson 3 of the chain `dyad`.

Every result is compared with PyTorch on its record (shape, strides, offset), its
values, whether it shares the storage of the tensor it came from, and `_base`. The
check that the result is a view comes first, so that a copy is reported as a copy.

The inverse permutation gives the same result as the permutation for every swap of two
axes, so the cases that are about `permute` use rotations of three and four axes.

Which case is written for which mutant:
    inverse_permutation, permute_copies             worked_example
    transpose_keeps_strides, mT_swaps_first_two     transpose_and_mT
    squeeze_refuses_other_sizes, squeeze_drops_other_sizes, squeeze_dim_drops_all   squeeze
    unsqueeze_negative_off_by_one, unsqueeze_stride_one                             unsqueeze
    unchanged_view_is_self                                                          unchanged
"""

# ruff: noqa: B023
# The lambdas below close over loop variables on purpose: `dc.both` calls each at once,
# before the loop moves on.

import itertools
import random
import warnings

from learnai.judge import case, check
from learnai.kit import dyadcheck as dc

# PyTorch warns once that mT of a 0-d tensor is deprecated. The random chains reach it.
warnings.filterwarnings("ignore", message="Tensor.mT is deprecated on 0-D tensors")

VIEW = "no element moves: the result is a view of the same storage with a new shape and strides"
PERMUTE = "axis k of x.permute(dims) is axis dims[k] of x: it takes that axis's size and its stride"
TRANSPOSE = "transpose swaps the sizes and the strides of two axes and leaves the others alone"
MT = "mT swaps the last two axes"
SQUEEZE = (
    "squeeze removes axes of size 1 with their strides; a named axis whose size is not 1 is kept"
)
UNSQUEEZE = (
    "unsqueeze(dim) puts an axis of size 1 at position dim of the result, with stride "
    "size * stride of the axis that follows it, or 1 at the end"
)
ROOT = "`_base` is the tensor that owns the storage (the root), not the view it was made from"
NEW = (
    "every operation of this lesson returns a new tensor object whose `_base` is the root, "
    "also when the record does not change"
)

# Every axis has its own size, and a size of 1 appears in every position.
SHAPES = [(4,), (1,), (3, 5), (1, 5), (3, 1), (2, 3, 4), (1, 3, 4), (2, 1, 4), (2, 3, 1)]
SHAPES_4D = [(2, 3, 4, 5), (1, 3, 4, 5), (2, 3, 1, 5), (2, 3, 4, 1)]


def compare(d, t, what, root, rule):
    """`d` is a view of the root's storage with PyTorch's record, values, and `_base`."""
    root_d = root[0]
    check.that(
        isinstance(d, type(root_d)) and d._storage is root_d._storage,
        f"shared storage after {what}: expected a view of the same storage, got a tensor "
        f"with a storage of its own; {VIEW}",
        f"{what}\n  torch  {dc.describe(t)}\n",
    )
    owner = root_d if root_d._base is None else root_d._base
    if d is not root_d:
        got = "None" if d._base is None else "another tensor"
        check.that(
            d._base is owner,
            f"`_base` after {what}: expected the tensor that owns the storage, got {got}; {ROOT}",
        )
    dc.check_view(d, t, what, root=root, rule=rule)


def apply(call, d, t, what, root, rule):
    """Run one operation on both. Returns the pair, or None when both refuse it."""
    result = dc.both(lambda: call(d), lambda: call(t), what, rule)
    if result is not None:
        if result[1] is not t:  # PyTorch returns the tensor itself only for mT of a 0-d tensor
            dc.check_new_view(result[0], d, what)
        compare(*result, what, root, rule)
    return result


def counting(dd, shape=(2, 3, 4)):
    """An int64 tensor whose element is its storage position."""
    n = 1
    for size in shape:
        n *= size
    return dc.pair(dd, dc.nest(list(range(n)), shape), "int64")


def strided(dd, rng, shape):
    """A tensor of `shape` that is a stepped slice with an offset: not contiguous."""
    big = [2 * n + 1 for n in shape]
    d, t = dc.random_pair(dd, rng, big)
    steps = (slice(1, None, 2),) * len(shape)
    return (d[steps], t[steps]), (d, t)


def random_layout(dd, rng):
    """A tensor laid directly over a storage with random strides (0 included) and an offset."""
    shape = rng.sample([1, 2, 3, 4], rng.randint(0, 3))
    strides = [rng.randint(0, 5) for _ in shape]
    offset = rng.randint(0, 5)
    reach = offset + sum((n - 1) * s for n, s in zip(shape, strides, strict=True))
    flat = dc.values(rng, reach + rng.randint(1, 3), "float32")
    name = f"x (shape {tuple(shape)}, strides {tuple(strides)}, offset {offset})"
    return dc.raw_pair(dd, flat, shape, strides, offset), name


def index_text(index):
    """A tuple of integers and slices as a learner writes it: `1, ::2, 1:`."""
    if not index:
        return "()"

    def one(item):
        if not isinstance(item, slice):
            return str(item)
        start, stop = ("" if v is None else str(v) for v in (item.start, item.stop))
        return f"{start}:{stop}" + ("" if item.step is None else f":{item.step}")

    return ", ".join(one(item) for item in index)


def random_op(rng, ndim, shape):
    """One random operation of this lesson (or a basic index): `(call, text)`."""
    kind = rng.choice(["permute", "transpose", "mT", "squeeze", "unsqueeze", "index"])
    if kind == "permute":
        dims = list(range(ndim))
        rng.shuffle(dims)
        dims = [k - ndim if rng.random() < 0.3 else k for k in dims]
        if not dims:  # a 0-d tensor: the statement's spelling, never `permute()`
            return (lambda x: x.permute(())), ".permute(())"
        if rng.random() < 0.5:
            return (lambda x: x.permute(dims)), f".permute({dims})"
        return (lambda x: x.permute(*dims)), f".permute({', '.join(map(str, dims))})"
    if kind == "transpose":
        i, j = (rng.randint(-ndim, ndim) for _ in range(2))
        return (lambda x: x.transpose(i, j)), f".transpose({i}, {j})"
    if kind == "mT":
        return (lambda x: x.mT), ".mT"
    if kind == "squeeze":
        r = rng.random()
        if r < 0.3:
            return (lambda x: x.squeeze()), ".squeeze()"
        if r < 0.8:
            dim = rng.randint(-ndim - 1, ndim)
            return (lambda x: x.squeeze(dim)), f".squeeze({dim})"
        dims = tuple(rng.sample(range(ndim), rng.randint(1, ndim))) if ndim else (0,)
        return (lambda x: x.squeeze(dims)), f".squeeze({dims})"
    if kind == "unsqueeze":
        dim = rng.randint(-ndim - 2, ndim + 1)
        return (lambda x: x.unsqueeze(dim)), f".unsqueeze({dim})"
    index = tuple(
        rng.choice([slice(None), slice(None, None, 2), slice(1, None), rng.randrange(n)])
        if n
        else slice(None)
        for n in shape[: rng.randint(0, ndim)]
    )
    return (lambda x: x[index]), f"[{index_text(index)}]"


def run_chain(rng, d, t, steps, rule=VIEW, name="x"):
    root = (d, t)
    for _ in range(steps):
        call, text = random_op(rng, d.dim(), d.shape)
        result = apply(call, d, t, name + text, root, rule)
        if result is not None and result[1].numel() <= 400 and result[1].dim() <= 6:
            d, t = result
            name += text


@case("the statement's example: x.permute(2, 0, 1) and x.permute(1, 2, 0)", public=True)
def worked_example(ctx):
    dd = ctx.solution
    d, t = counting(dd)
    for dims in [(2, 0, 1), (1, 2, 0)]:
        what = f"x.permute{dims}"
        p_d, p_t = d.permute(*dims), t.permute(*dims)
        compare(p_d, p_t, what, (d, t), PERMUTE)
    p_d = d.permute(2, 0, 1)
    got, want = p_d[3, 1, 2].item(), d[1, 2, 3].item()
    check.that(
        got == want == 23,
        f"x.permute(2, 0, 1)[3, 1, 2]: expected x[1, 2, 3] = 23, got {got}; {PERMUTE}",
    )
    same = "the storage is untouched: permute changes the record, never a cell"
    check.that(
        d._storage.tolist() == list(range(24)), f"storage of x after x.permute(2, 0, 1); {same}"
    )
    p_d[3, 1, 2] = -1
    got = d[1, 2, 3].item()
    check.that(
        got == -1,
        f"x[1, 2, 3] after x.permute(2, 0, 1)[3, 1, 2] = -1: expected -1, got {got}; a write "
        "through the permuted view lands in the storage that x reads",
    )


@case(
    "permute: every order of three and four axes, negative dims, dims as one sequence", public=True
)
def permute_orders(ctx):
    dd = ctx.solution
    for shape in [(2, 3, 4), (2, 1, 4), (2, 3, 4, 5)]:
        d, t = counting(dd, shape)
        for dims in itertools.permutations(range(len(shape))):
            apply(
                lambda x: x.permute(*dims),
                d,
                t,
                f"x.permute{dims} on shape {shape}",
                (d, t),
                PERMUTE,
            )
    d, t = counting(dd)
    forms = "dims may be separate arguments or one sequence, and a negative dim counts from the end"
    apply(lambda x: x.permute((2, 0, 1)), d, t, "x.permute((2, 0, 1))", (d, t), forms)
    apply(lambda x: x.permute([1, 2, 0]), d, t, "x.permute([1, 2, 0])", (d, t), forms)
    apply(lambda x: x.permute(-1, 0, -2), d, t, "x.permute(-1, 0, -2)", (d, t), forms)
    (view_d, view_t), root = strided(dd, random.Random(ctx.seed), (2, 3, 4))
    for dims in [(2, 0, 1), (1, 2, 0), (0, 2, 1)]:
        apply(
            lambda x: x.permute(*dims),
            view_d,
            view_t,
            f"x[1::2, 1::2, 1::2].permute{dims}",
            root,
            PERMUTE,
        )


@case("transpose swaps two axes; mT swaps the last two", public=True)
def transpose_and_mT(ctx):
    dd = ctx.solution
    d, t = counting(dd, (2, 3, 4, 5))
    for i, j in itertools.product(range(-4, 4), repeat=2):
        apply(
            lambda x: x.transpose(i, j),
            d,
            t,
            f"x.transpose({i}, {j}) on shape (2, 3, 4, 5)",
            (d, t),
            TRANSPOSE,
        )
    for shape in [(2, 3, 4, 5), (2, 3, 4), (3, 5), (1, 5)]:
        d, t = counting(dd, shape)
        apply(lambda x: x.mT, d, t, f"x.mT on shape {shape}", (d, t), MT)
    (view_d, view_t), root = strided(dd, random.Random(ctx.seed), (2, 3, 4))
    apply(
        lambda x: x.transpose(0, 2),
        view_d,
        view_t,
        "x[1::2, 1::2, 1::2].transpose(0, 2)",
        root,
        TRANSPOSE,
    )
    apply(lambda x: x.mT, view_d, view_t, "x[1::2, 1::2, 1::2].mT", root, MT)


@case("squeeze: all axes of size 1, one named axis, several, and axes that are not 1", public=True)
def squeeze(ctx):
    dd = ctx.solution
    for shape in [(1, 3, 1, 4), (2, 1, 4), (1, 1), (2, 3), (1,), (3, 1, 1)]:
        d, t = counting(dd, shape)
        apply(lambda x: x.squeeze(), d, t, f"x.squeeze() on shape {shape}", (d, t), SQUEEZE)
        for dim in [*range(len(shape)), *range(-1, -len(shape) - 1, -1)]:
            apply(
                lambda x: x.squeeze(dim),
                d,
                t,
                f"x.squeeze({dim}) on shape {shape}",
                (d, t),
                SQUEEZE,
            )
    d, t = counting(dd, (1, 3, 1, 4))
    for dims in [(0, 2), (2, 0), (0, 1), (-2, 1, 0), (1, 3), [0, 2]]:
        apply(
            lambda x: x.squeeze(dims),
            d,
            t,
            f"x.squeeze({dims}) on shape (1, 3, 1, 4)",
            (d, t),
            SQUEEZE,
        )
    (view_d, view_t), root = strided(dd, random.Random(ctx.seed), (1, 3, 1))
    apply(lambda x: x.squeeze(), view_d, view_t, "x[1::2, 1::2, 1::2].squeeze()", root, SQUEEZE)
    apply(lambda x: x.squeeze(2), view_d, view_t, "x[1::2, 1::2, 1::2].squeeze(2)", root, SQUEEZE)


@case("unsqueeze: every position, negative positions, and the stride of the new axis", public=True)
def unsqueeze(ctx):
    dd = ctx.solution
    for shape in [(2, 3, 4), (3, 5), (4,), (2, 1, 4)]:
        d, t = counting(dd, shape)
        for dim in [*range(len(shape) + 1), *range(-1, -len(shape) - 2, -1)]:
            apply(
                lambda x: x.unsqueeze(dim),
                d,
                t,
                f"x.unsqueeze({dim}) on shape {shape}",
                (d, t),
                UNSQUEEZE,
            )
    d, t = counting(dd)
    for dims in [(2, 0, 1), (1, 2, 0)]:
        p_d, p_t = d.permute(*dims), t.permute(*dims)
        for dim in (0, 1, 2, 3, -1, -2):
            apply(
                lambda x: x.unsqueeze(dim),
                p_d,
                p_t,
                f"x.permute{dims}.unsqueeze({dim})",
                (d, t),
                UNSQUEEZE,
            )
    (view_d, view_t), root = strided(dd, random.Random(ctx.seed), (2, 3))
    for dim in (0, 1, 2, -1):
        apply(
            lambda x: x.unsqueeze(dim),
            view_d,
            view_t,
            f"x[1::2, 1::2].unsqueeze({dim})",
            root,
            UNSQUEEZE,
        )


@case("an operation that changes nothing still returns a new view", public=True)
def unchanged(ctx):
    dd = ctx.solution
    d, t = counting(dd)
    same = [
        (lambda x: x.transpose(1, 1), "x.transpose(1, 1)"),
        (lambda x: x.transpose(0, -3), "x.transpose(0, -3)"),
        (lambda x: x.permute(0, 1, 2), "x.permute(0, 1, 2)"),
        (lambda x: x.permute([0, -2, 2]), "x.permute([0, -2, 2])"),
        (lambda x: x.squeeze(), "x.squeeze()"),
        (lambda x: x.squeeze(0), "x.squeeze(0)"),
        (lambda x: x.squeeze((0, 2)), "x.squeeze((0, 2))"),
    ]
    for call, what in same:
        what += " on shape (2, 3, 4)"
        got = call(d)
        check.that(got is not d, f"{what}: expected a new tensor object, got x itself; {NEW}")
        check.that(got._base is d, f"`_base` after {what}: expected x, the root; {NEW}")
        apply(call, d, t, what, (d, t), NEW)
    view_d, view_t = d[:, ::2], t[:, ::2]
    for call, what in same:
        what = what.replace("x.", "v.") + " with v = x[:, ::2]"
        got = call(view_d)
        check.that(got is not view_d, f"{what}: expected a new tensor object, got v itself; {NEW}")
        check.that(got._base is d, f"`_base` after {what}: expected x, the root; {NEW}")
        apply(call, view_d, view_t, what, (d, t), NEW)
    zero_d, zero_t = dc.pair(dd, 5.0)
    for call, what in [
        (lambda x: x.permute(()), "permute(())"),
        (lambda x: x.transpose(0, 0), "transpose(0, 0)"),
        (lambda x: x.squeeze(), "squeeze()"),
        (lambda x: x.squeeze(0), "squeeze(0)"),
    ]:
        apply(call, zero_d, zero_t, f"{what} on a 0-d tensor", (zero_d, zero_t), NEW)


@case("errors: wrong or repeated dims, dims out of range, mT of a vector", public=True)
def errors(ctx):
    dd = ctx.solution
    d, t = counting(dd)
    every = "permute needs every axis exactly once and raises RuntimeError otherwise"
    for dims in [(0, 1), (0, 1, 2, 0), (0, 0, 1), (2, -1, 0)]:
        dc.check_raises(
            lambda: d.permute(*dims), lambda: t.permute(*dims), f"x.permute{dims}", every
        )
    out = "a dim outside the allowed range raises IndexError"
    for call, what in [
        (lambda x: x.permute(0, 1, 3), "x.permute(0, 1, 3)"),
        (lambda x: x.permute(0, 1, -4), "x.permute(0, 1, -4)"),
        (lambda x: x.transpose(0, 3), "x.transpose(0, 3)"),
        (lambda x: x.transpose(-4, 1), "x.transpose(-4, 1)"),
        (lambda x: x.squeeze(3), "x.squeeze(3)"),
        (lambda x: x.squeeze((0, -4)), "x.squeeze((0, -4))"),
        (lambda x: x.unsqueeze(4), "x.unsqueeze(4)"),
        (lambda x: x.unsqueeze(-5), "x.unsqueeze(-5)"),
    ]:
        dc.check_raises(lambda: call(d), lambda: call(t), what + " on shape (2, 3, 4)", out)
    dc.check_raises(lambda: d.squeeze((0, 0)), lambda: t.squeeze((0, 0)), "x.squeeze((0, 0))",
                    "an axis named twice in squeeze raises RuntimeError")  # fmt: skip
    dc.check_raises(lambda: d.squeeze((1, -2)), lambda: t.squeeze((1, -2)), "x.squeeze((1, -2))",
                    "an axis named twice in squeeze raises RuntimeError, also as 1 and -2")  # fmt: skip
    dc.check_raises(lambda: d[0, 0].mT, lambda: t[0, 0].mT, "x[0, 0].mT",
                    "mT of a tensor with one axis raises RuntimeError")  # fmt: skip


@case("0-d tensors: permute(()), transpose(0, -1), squeeze, unsqueeze")
def zero_d(ctx):
    dd = ctx.solution
    d, t = counting(dd)
    zero_d, zero_t = d[1, 2, 3], t[1, 2, 3]
    rule = "a 0-d tensor accepts dim 0 and -1; it has nothing to reorder and nothing to drop"
    for call, what in [
        (lambda x: x.permute(()), "permute(())"),
        (lambda x: x.transpose(0, -1), "transpose(0, -1)"),
        (lambda x: x.transpose(-1, -1), "transpose(-1, -1)"),
        (lambda x: x.squeeze(), "squeeze()"),
        (lambda x: x.squeeze(0), "squeeze(0)"),
        (lambda x: x.squeeze(-1), "squeeze(-1)"),
        (lambda x: x.unsqueeze(0), "unsqueeze(0)"),
        (lambda x: x.unsqueeze(-1), "unsqueeze(-1)"),
        (lambda x: x.unsqueeze(1), "unsqueeze(1)"),
        (lambda x: x.squeeze(1), "squeeze(1)"),
        (lambda x: x.transpose(0, 1), "transpose(0, 1)"),
        (lambda x: x.permute(0), "permute(0)"),
    ]:
        apply(call, zero_d, zero_t, f"x[1, 2, 3].{what}", (d, t), rule)


@case("every operation on shapes with a size of 1 in each position")
def sizes_of_one(ctx):
    dd = ctx.solution
    rng = random.Random(ctx.seed)
    for shape in SHAPES + SHAPES_4D:
        (d, t), root = strided(dd, rng, shape)
        name = f"x (shape {shape}, a stepped slice)"
        for dims in itertools.permutations(range(len(shape))):
            apply(lambda x: x.permute(dims), d, t, f"{name}.permute({dims})", root, PERMUTE)
        apply(lambda x: x.squeeze(), d, t, f"{name}.squeeze()", root, SQUEEZE)
        for dim in range(-len(shape) - 2, len(shape) + 2):
            apply(lambda x: x.squeeze(dim), d, t, f"{name}.squeeze({dim})", root, SQUEEZE)
            apply(lambda x: x.unsqueeze(dim), d, t, f"{name}.unsqueeze({dim})", root, UNSQUEEZE)
        apply(lambda x: x.mT, d, t, f"{name}.mT", root, MT)


@case("random chains of permute, transpose, mT, squeeze, unsqueeze, and indexing")
def random_chains(ctx):
    dd = ctx.solution
    rng = random.Random(ctx.seed)
    for _ in range(100):
        shape = rng.choice([*SHAPES, SHAPES_4D[0], ()])
        d, t = dc.random_pair(dd, rng, shape, rng.choice(["float32", "int64"]))
        run_chain(rng, d, t, 6)


@case(
    "tensors built with unusual strides and offsets: the operations use the record they are given"
)
def strided_bases(ctx):
    dd = ctx.solution
    rng = random.Random(ctx.seed)
    rule = "each operation rearranges the tensor's own strides; it never recomputes them from the shape"
    for _ in range(80):
        (d, t), name = random_layout(dd, rng)
        run_chain(rng, d, t, 3, rule=rule, name=name)


@case("on a device with opaque buffers: no operation of this lesson touches a buffer")
def opaque_buffers(ctx):
    dd = ctx.solution
    device = dc.opaque_device(dd)
    rng = random.Random(ctx.seed)
    rule = "these operations are arithmetic on shape and strides and never look inside a buffer"
    for _ in range(30):
        shape = rng.choice(SHAPES + SHAPES_4D[:1])
        d, t = dc.random_pair(dd, rng, shape, "float32", device)
        run_chain(rng, d, t, 4, rule=rule)

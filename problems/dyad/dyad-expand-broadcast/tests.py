"""Tests for dyad-expand-broadcast, a lesson of the chain `dyad` (the shape group).

Every result of `expand`, `broadcast_to`, and `broadcast_tensors` is compared with
PyTorch on its record (shape, strides, offset), contiguity, values, shared storage, and
`_base`. The check that the result is a view comes first, so that a copy is reported as
a copy. `broadcast_shapes` is compared with `torch.broadcast_shapes`.

Sizes are ints of 0 or more (and -1 for `expand`): the statement defines nothing else.
Negative sizes other than -1 are passed to `expand` only on an existing axis whose size
is not 1, where PyTorch names the same error as for any other mismatch.

Which case is written for which mutant:
    aligns_from_the_left                                  worked_example (check_alignment)
    shapes_align_from_the_left                            worked_example, shapes
    shapes_take_the_maximum                               shapes
    expanded_axis_keeps_stride, new_axis_stride_not_zero  worked_example, expand
    expand_copies                                         worked_example, writes
    non_singleton_expanded                                expand_errors
    minus_one_on_new_axis, fewer_sizes_accepted           expand_errors
    kept_new_axis_stride_one                              expand
    expand_unchanged_is_self                              expand
    broadcast_tensors_pairwise                            tensors
"""

# ruff: noqa: B023
# The lambdas below close over loop variables on purpose: `dc.both` calls each at once,
# before the loop moves on.

import random

import torch

from learnai.judge import case, check
from learnai.kit import dyadcheck as dc

VIEW = "expand returns a view: a new shape and strides over the same storage, and no cell is copied"
ROOT = "`_base` is the tensor that owns the storage (the root), not the view it was made from"
NEW = "expand returns a new tensor object whose `_base` is the root, also when no size changes"
ALIGN = (
    "shapes align from the right; on each axis the sizes must be equal or one of them is 1 "
    "(a missing axis counts as 1), and the result takes the other size"
)
STRETCH = (
    "an axis whose size changes gets stride 0, so every index on it reads the same cells; an "
    "axis whose size stays keeps its stride"
)
LEADING = (
    "a new leading axis starts as an axis of size 1 whose stride is size * stride of the axis "
    "to its right in the result (0 when there is none); stretched, its stride is 0"
)
ZERO_RIGHT = (
    LEADING + "; a size of 0 to its right is not special: the product, and so the stride, is 0"
)
EXPAND_ALIGN = (
    "expand aligns its sizes with the shape of the tensor at the right: the last size belongs "
    "to the last axis, and the sizes left of every axis of the tensor are new leading axes"
)
REFUSE = (
    "expand raises RuntimeError for fewer sizes than axes, for a size that differs from an "
    "axis whose size is not 1, and for -1 on a new leading axis"
)
TENSORS = (
    "broadcast_tensors returns a tuple with one view per tensor, each expanded to the shape "
    "that all of them broadcast to"
)
SHARED = (
    "the elements of an expanded axis are the same cells: a write to one of them is read at "
    "every index of that axis, and through the base"
)

# Every axis has its own size, and a size of 1 appears in every position.
SHAPES = [(), (4,), (1,), (3, 5), (1, 5), (3, 1), (2, 3, 4), (1, 3, 4), (2, 1, 4), (2, 3, 1)]


def args_text(args):
    return ", ".join(map(str, args))


def count(sizes):
    """How many sizes a call `expand(*sizes)` gives: separate ints, or one tuple or list."""
    if len(sizes) == 1 and isinstance(sizes[0], (tuple, list)):
        return len(sizes[0])
    return len(sizes)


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
        dc.check_new_view(result[0], d, what)
        compare(*result, what, root, rule)
    return result


def check_alignment(d, t, sizes, what):
    """`d.expand(*sizes)` has PyTorch's shape, or both refuse: which size meets which axis."""
    result = dc.both(lambda: d.expand(*sizes), lambda: t.expand(*sizes), what, EXPAND_ALIGN)
    if result is not None:
        got = tuple(result[0].shape) if isinstance(result[0], type(d)) else type(result[0]).__name__
        want = tuple(result[1].shape)
        check.that(got == want, f"shape after {what}: expected {want}, got {got}; {EXPAND_ALIGN}")


def record_name(t, name="x"):
    return f"{name} (shape {tuple(t.shape)}, strides {tuple(t.stride())}, offset {t.storage_offset()})"


def counting(dd, shape):
    """An int64 tensor whose element is its storage position."""
    n = 1
    for size in shape:
        n *= size
    return dc.pair(dd, dc.nest(list(range(n)), shape), "int64")


def strided(dd, rng, shape):
    """A tensor of `shape` that is a permuted, stepped slice with an offset, and its root."""
    order = list(range(len(shape)))
    rng.shuffle(order)
    big = [2 * shape[axis] + 1 for axis in order]
    d, t = dc.random_pair(dd, rng, big)
    if not shape:
        return (d, t), (d, t)
    steps = (slice(1, None, 2),) * len(shape)
    back = [order.index(axis) for axis in range(len(shape))]
    return (d[steps].permute(back), t[steps].permute(back)), (d, t)


def check_shapes(dd, shapes, rule=ALIGN):
    """`dd.broadcast_shapes(*shapes)` is the tuple PyTorch gives, or both raise."""
    what = f"broadcast_shapes({args_text(shapes)})"
    result = dc.both(lambda: dd.broadcast_shapes(*shapes), lambda: torch.broadcast_shapes(*shapes), what, rule)
    if result is None:
        return
    got, want = result[0], tuple(result[1])
    check.that(got == want, f"{what}: expected {want}, got {got!r}; {rule}")
    check.that(
        type(got) is tuple,
        f"type of {what}: expected a tuple, got {type(got).__name__}; broadcast_shapes returns a tuple",
    )


def broadcast(dd, group_d, group_t, what):
    """`broadcast_tensors` on both. Returns the two tuples; fails when dyad raises alone."""
    return dc.both(
        lambda: dd.broadcast_tensors(*group_d), lambda: torch.broadcast_tensors(*group_t), what,
        "shapes that do not broadcast raise RuntimeError; " + ALIGN,
    )  # fmt: skip


def random_sizes(rng, shape):
    """Sizes for `expand` on `shape`: mostly valid, with -1, new leading axes, and mistakes."""
    sizes = [n if n != 1 else rng.choice([1, 1, 2, 3, 0]) for n in shape]
    sizes = [-1 if rng.random() < 0.25 else n for n in sizes]
    lead = [rng.choice([1, 1, 2, 3]) for _ in range(rng.choice([0, 0, 1, 2]))]
    r = rng.random()
    if r < 0.08 and shape:
        sizes[rng.randrange(len(sizes))] = rng.choice([5, 7])  # a size no axis has
    elif r < 0.14 and lead and shape:
        # PyTorch 2.15 on Windows does not reject -1 on new leading axes of a 0-d tensor;
        # expand_errors checks that case directly on dyad.
        lead[rng.randrange(len(lead))] = -1
    elif r < 0.2 and sizes:
        sizes = sizes[1:]
        lead = []
    return lead + sizes


@case("the statement's example: broadcast_shapes, the strides of expand, broadcast_tensors", public=True)
def worked_example(ctx):
    dd = ctx.solution
    check_shapes(dd, [(2, 1, 4), (3, 1)])
    check_shapes(dd, [(2, 1, 4), (3, 1), ()])
    check_shapes(dd, [(2, 3), (3, 2)])
    c_d, c_t = dc.pair(dd, [[10], [20], [30]], "int64")
    r_d, r_t = dc.pair(dd, [1, 2, 3], "int64")
    # Which size meets which axis comes first, so that a wrong alignment is named as that.
    check_alignment(c_d, c_t, (2, 3, 4), "c.expand(2, 3, 4) on shape (3, 1)")
    check_alignment(r_d, r_t, (2, 3), "r.expand(2, 3) on shape (3,)")
    apply(lambda x: x.expand(2, 3, 4), c_d, c_t, "c.expand(2, 3, 4) on shape (3, 1)", (c_d, c_t), STRETCH)
    got = c_d.expand(2, 3, 4)[1, 2, 3].item()
    check.that(got == 30, f"c.expand(2, 3, 4)[1, 2, 3]: expected 30, got {got}; {STRETCH}")
    apply(lambda x: x.expand(-1, 4), c_d, c_t, "c.expand(-1, 4) on shape (3, 1)", (c_d, c_t), STRETCH)
    for sizes in [(2, 3), (1, 3), (2, 1, 3), (1, 2, 3)]:
        what = f"r.expand({args_text(sizes)}) on shape (3,)"
        apply(lambda x: x.expand(*sizes), r_d, r_t, what, (r_d, r_t), LEADING)
    dc.check_raises(lambda: r_d.expand(2, 4), lambda: r_t.expand(2, 4), "r.expand(2, 4) on shape (3,)", REFUSE)
    got, want = broadcast(dd, (c_d, r_d), (c_t, r_t), "broadcast_tensors(c, r)")
    check.that(
        type(got) is tuple and len(got) == 2,
        f"broadcast_tensors(c, r): expected a tuple of 2 tensors, got {type(got).__name__}; {TENSORS}",
    )
    compare(got[0], want[0], "broadcast_tensors(c, r)[0]", (c_d, c_t), TENSORS)
    compare(got[1], want[1], "broadcast_tensors(c, r)[1]", (r_d, r_t), TENSORS)
    check.that(
        c_d._storage.tolist() == [10, 20, 30] and r_d._storage.tolist() == [1, 2, 3],
        "storages of c and r after these calls: broadcasting changes records and never a cell",
    )


@case("broadcast_shapes: alignment from the right, sizes of 1 and 0, ints, no shapes, errors", public=True)
def shapes(ctx):
    dd = ctx.solution
    for group in [
        [(3, 4)],
        [(3, 4), (3, 4)],
        [(2, 3, 4), (4,)],
        [(4,), (2, 3, 4)],
        [(3, 1), (1, 4)],
        [(2, 1, 4), (3, 1)],
        [(), (3,)],
        [(), ()],
        [(1,), (2, 3, 1)],
        [(5, 1, 1), (1, 3, 1), (1, 1, 2)],
        [(1, 3), (4, 1), (2, 1, 1)],
        [[2, 1], [3]],  # lists
        [(2, 1), 3],  # an int is a shape with one axis
        [3],
        [1, 4, (2, 1)],
        [(0,), (1,)],  # 1 stretches to 0
        [(1,), (0,)],
        [(2, 0), (2, 1), (1, 1)],
        [(0, 3), (1,)],
        [(1, 0), (4, 1)],
    ]:
        check_shapes(dd, group)
    check_shapes(dd, [])
    wrong = "two sizes on one axis that differ, neither of them 1, raise RuntimeError; " + ALIGN
    for group in [
        [(2, 3), (3, 2)],
        [(3,), (4,)],
        [(2, 3, 4), (2, 3)],  # equal from the left, not from the right
        [(4, 3), (4,)],
        [(0,), (2,)],  # 0 is not 1
        [(2, 3), (1, 3), (5, 3)],  # the third shape disagrees with the first
        [(1, 3), (4, 1), (5, 3)],
        [(2,), 3],
    ]:
        check_shapes(dd, group, wrong)


@case("expand: stride 0 on stretched and new axes, -1, kept axes, sizes of 0, strided tensors", public=True)
def expand(ctx):
    dd = ctx.solution
    rng = random.Random(ctx.seed)
    for shape, sizes_list in [
        ((3,), [(3,), (-1,), (2, 3), (2, -1), (5, 2, 3), (0, 3), ([2, 3],), ((2, 3),)]),
        ((3, 1), [(3, 4), (3, 0), (-1, -1), (3, 1), (-1, 4), (2, 3, 4), (2, 3, 1), (1, 3, 1)]),
        ((1, 4), [(3, 4), (3, -1), (1, 4), (2, 3, 4), (0, 4)]),
        ((2, 1, 4), [(2, 3, 4), (-1, 3, -1), (5, 2, 3, 4), (2, 1, 4)]),
        ((1, 1), [(2, 3), (1, 3), (2, 1), (4, 2, 3), (0, 0)]),
        ((1,), [(4,), (1,), (0,), (2, 4), (1, 1, 1), (1, 1, 5), (1, 5, 1)]),
        ((), [((),), (1,), (4,), (0,), (2, 3), (1, 1), (1, 2), (2, 1)]),
    ]:
        d, t = counting(dd, shape)
        for sizes in sizes_list:
            what = f"x.expand({args_text(sizes)}) on shape {shape}"
            rule = LEADING if count(sizes) > len(shape) else STRETCH
            apply(lambda x: x.expand(*sizes), d, t, what, (d, t), rule)
    # A new leading axis that stays at size 1 has a stride that depends on what is right of it.
    r_d, r_t = counting(dd, (3,))
    for sizes in [(1, 3), (1, 1, 3), (1, 2, 3), (2, 1, 3), (1, 2, 1, 3)]:
        apply(lambda x: x.expand(*sizes), r_d, r_t, f"x.expand({args_text(sizes)}) on shape (3,)", (r_d, r_t), LEADING)
    # A new leading axis left of an axis of size 0: size * stride is 0, also when it stays at 1.
    for shape, sizes_list in [
        ((0, 3), [(1, 0, 3), (2, 0, 3), (1, 1, 0, 3), (4, 1, 0, 3)]),
        ((3, 0), [(1, 3, 0), (1, 1, 3, 0)]),
        ((0,), [(1, 0), (1, 1, 0)]),
        ((1, 0), [(1, 1, 0), (1, 3, 0)]),
    ]:
        z_d, z_t = dd.zeros(shape), torch.zeros(shape)
        for sizes in sizes_list:
            what = f"x.expand({args_text(sizes)}) on x = zeros{shape}"
            apply(lambda x: x.expand(*sizes), z_d, z_t, what, (z_d, z_t), ZERO_RIGHT)
    # Tensors that are views with unusual strides and an offset: kept strides are the tensor's own.
    for shape, sizes in [((2, 1, 4), (3, 2, 5, 4)), ((1, 3), (4, 3)), ((3, 1), (3, 2)), ((2, 3), (1, 2, 3))]:
        (d, t), root = strided(dd, rng, shape)
        what = f"{record_name(t)}.expand({args_text(sizes)})"
        apply(lambda x: x.expand(*sizes), d, t, what, root, STRETCH)
    for flat_shape, strides, offset, sizes in [((3, 1), (2, 7), 1, (3, 4)), ((1, 2), (9, 3), 2, (5, 2)), ((1,), (6,), 4, (2, 3))]:
        d, t = dc.raw_pair(dd, list(range(12)), flat_shape, strides, offset, "int64")
        what = f"{record_name(t)}.expand({args_text(sizes)})"
        apply(lambda x: x.expand(*sizes), d, t, what, (d, t), STRETCH)
    # An expand that changes nothing still makes a new view.
    base_d, base_t = counting(dd, (3, 4))
    for source_d, source_t, name in [(base_d, base_t, "x"), (base_d[1:, ::2], base_t[1:, ::2], "x[1:, ::2]")]:
        for sizes in [tuple(source_d.shape), (-1, -1)]:
            what = f"{name}.expand({args_text(sizes)})"
            got = source_d.expand(*sizes)
            check.that(got is not source_d, f"{what}: expected a new tensor object; {NEW}")
            check.that(got._base is base_d, f"`_base` after {what}: expected x, the root; {NEW}")
            apply(lambda x: x.expand(*sizes), source_d, source_t, what, (base_d, base_t), NEW)


@case("expand refuses too few sizes, a changed size on an axis that is not 1, and -1 on a new axis", public=True)
def expand_errors(ctx):
    dd = ctx.solution
    d, t = counting(dd, (2, 3, 4))
    for sizes in [(2, 3, 5), (4, 3, 4), (2, 1, 4), (2, 3, 1), (2, 6, 4), (2, 3, 8), (2, 3, 0), (3, 4), (4,), (2, 3, -2)]:
        what = f"x.expand({args_text(sizes)}) on shape (2, 3, 4)"
        dc.check_raises(lambda: d.expand(*sizes), lambda: t.expand(*sizes), what, REFUSE)
    for sizes in [(-1, 2, 3, 4), (-1, -1, -1, -1), (2, -1, 2, 3, 4)]:
        what = f"x.expand({args_text(sizes)}) on shape (2, 3, 4)"
        dc.check_raises(lambda: d.expand(*sizes), lambda: t.expand(*sizes), what, REFUSE)
    apply(lambda x: x.expand(5, -1, -1, -1), d, t, "x.expand(5, -1, -1, -1) on shape (2, 3, 4)", (d, t), LEADING)
    c_d, c_t = counting(dd, (3, 1))
    for sizes in [(1, 4), (4, 1), (2, 4), (3,), (1,)]:
        what = f"x.expand({args_text(sizes)}) on shape (3, 1)"
        dc.check_raises(lambda: c_d.expand(*sizes), lambda: c_t.expand(*sizes), what, REFUSE)
    z_d, z_t = dc.pair(dd, [[], []])
    for sizes in [(2, 0), (3, 2, 0), (2, -1)]:
        apply(lambda x: x.expand(*sizes), z_d, z_t, f"x.expand({args_text(sizes)}) on shape (2, 0)", (z_d, z_t), STRETCH)
    for sizes in [(2, 1), (2, 3)]:
        what = f"x.expand({args_text(sizes)}) on shape (2, 0): 0 is not 1"
        dc.check_raises(lambda: z_d.expand(*sizes), lambda: z_t.expand(*sizes), what, REFUSE)
    s_d, _ = dc.pair(dd, 5.0)
    # PyTorch 2.15 on Windows accepts -1 on new leading axes of a 0-d tensor; dyad rejects it.
    check.raises(RuntimeError, lambda: s_d.expand(-1), label="x.expand(-1) on a 0-d tensor")
    check.raises(RuntimeError, lambda: s_d.expand(-1, 3), label="x.expand(-1, 3) on a 0-d tensor")


@case("broadcast_to and broadcast_tensors return views with the root as `_base`; errors", public=True)
def tensors(ctx):
    dd = ctx.solution
    rng = random.Random(ctx.seed)
    d, t = counting(dd, (3, 1))
    for size in [(3, 4), [2, 3, 4], (3, 1), (2, 3, 0)]:
        what = f"dd.broadcast_to(x, {size}) on shape (3, 1)"
        result = dc.both(lambda: dd.broadcast_to(d, size), lambda: torch.broadcast_to(t, size), what, STRETCH)
        dc.check_new_view(result[0], d, what)
        compare(*result, what, (d, t), STRETCH)
    dc.check_raises(
        lambda: dd.broadcast_to(d, (2, 4)), lambda: torch.broadcast_to(t, (2, 4)),
        "dd.broadcast_to(x, (2, 4)) on shape (3, 1)", REFUSE,
    )  # fmt: skip
    a, ta = dc.random_pair(dd, rng, (3, 1))
    (b, tb), root_b = strided(dd, rng, (2, 1, 4))
    c, tc = dc.pair(dd, 7, "int64")
    groups = [
        ([(a, ta, (a, ta)), (b, tb, root_b), (c, tc, (c, tc))], "a of shape (3, 1), b of shape (2, 1, 4), c of shape ()"),
        ([(b, tb, root_b), (a, ta, (a, ta))], "b of shape (2, 1, 4), a of shape (3, 1)"),
        ([(a, ta, (a, ta)), (a[:, :0], ta[:, :0], (a, ta))], "a of shape (3, 1), a[:, :0] of shape (3, 0)"),
        ([(c, tc, (c, tc)), (c, tc, (c, tc))], "c of shape (), twice"),
        ([(a, ta, (a, ta))], "a of shape (3, 1) alone"),
    ]
    for group, name in groups:
        what = f"broadcast_tensors of {name}"
        got, want = broadcast(dd, [g[0] for g in group], [g[1] for g in group], what)
        check.that(
            type(got) is tuple and len(got) == len(want),
            f"{what}: expected a tuple of {len(want)} tensors, got {type(got).__name__}; {TENSORS}",
        )
        for k, (one, one_t, (source, _, root)) in enumerate(zip(got, want, group, strict=True)):
            dc.check_new_view(one, source, f"result {k} of {what}")
            compare(one, one_t, f"result {k} of {what}", root, TENSORS)
    got, _ = broadcast(dd, (), (), "broadcast_tensors()")
    check.that(got == (), f"broadcast_tensors(): expected (), got {got!r}; {TENSORS}")
    bad, tbad = dc.random_pair(dd, rng, (5,))
    for group, name in [
        ([(b, tb), (bad, tbad)], "(2, 1, 4) and (5,)"),
        ([(a, ta), (b, tb), (bad, tbad)], "(3, 1), (2, 1, 4), and (5,): the third disagrees with the second"),
        ([(a, ta), (bad, tbad), (b, tb)], "(3, 1), (5,), and (2, 1, 4): the third disagrees with the second"),
    ]:
        dc.check_raises(
            lambda: dd.broadcast_tensors(*[g[0] for g in group]),
            lambda: torch.broadcast_tensors(*[g[1] for g in group]),
            f"broadcast_tensors of shapes {name}",
            "shapes that do not broadcast raise RuntimeError; " + ALIGN,
        )


@case("a write to one element of an expanded axis is read at every index of that axis", public=True)
def writes(ctx):
    dd = ctx.solution
    r_d, r_t = dc.pair(dd, [10, 20, 30], "int64")
    e_d, e_t = apply(lambda x: x.expand(2, 3), r_d, r_t, "r.expand(2, 3) on shape (3,)", (r_d, r_t), STRETCH)
    e_d[0, 1], e_t[0, 1] = 99, 99
    what = "e = r.expand(2, 3); e[0, 1] = 99"
    got = e_d.tolist()
    check.that(
        got == [[10, 99, 30], [10, 99, 30]],
        f"e.tolist() after {what}: expected [[10, 99, 30], [10, 99, 30]], got {got}; {SHARED}",
    )
    compare(e_d, e_t, f"{what}, read through e", (r_d, r_t), SHARED)
    dc.check_view(r_d, r_t, f"{what}, read through r", rule=SHARED)
    check.that(
        r_d._storage.size == 3,
        f"cells in the storage after {what}: expected 3, got {r_d._storage.size}; {VIEW}",
    )
    s_d, s_t = dc.pair(dd, [7.5])
    f_d, f_t = apply(lambda x: x.expand(4), s_d, s_t, "s.expand(4) on shape (1,)", (s_d, s_t), STRETCH)
    s_d[0], s_t[0] = -1.0, -1.0
    compare(f_d, f_t, "f = s.expand(4); s[0] = -1.0, read through f", (s_d, s_t), SHARED)


@case("broadcast_shapes on seeded random groups of shapes")
def random_shapes(ctx):
    dd = ctx.solution
    rng = random.Random(ctx.seed)
    for _ in range(400):
        group = []
        target = [rng.choice([1, 2, 3, 4, 0]) for _ in range(rng.randint(0, 4))]
        for _ in range(rng.randint(1, 4)):
            if rng.random() < 0.75:  # a shape that broadcasts to `target`, mostly
                shape = [n if rng.random() < 0.6 else 1 for n in target[rng.randint(0, len(target)) :]]
            else:
                shape = [rng.choice([0, 1, 1, 2, 3]) for _ in range(rng.randint(0, 3))]
            r = rng.random()
            group.append(shape if r < 0.3 else tuple(shape))
            if len(shape) == 1 and r > 0.8:
                group[-1] = shape[0]
        check_shapes(dd, group)


@case("expand with seeded random sizes on views with unusual strides and offsets")
def random_expand(ctx):
    dd = ctx.solution
    rng = random.Random(ctx.seed)
    for _ in range(40):
        for shape in SHAPES:
            (d, t), root = strided(dd, rng, shape)
            sizes = random_sizes(rng, shape)
            if not sizes:
                sizes = [()]  # a 0-d tensor: expand(())
            elif rng.random() < 0.3:
                sizes = [tuple(sizes)]
            what = f"{record_name(t)}.expand({args_text(sizes)})"
            rule = LEADING if count(sizes) > len(shape) else STRETCH
            apply(lambda x: x.expand(*sizes), d, t, what, root, rule)
    for _ in range(150):  # records laid directly over a storage, strides of 0 included
        shape = [rng.choice([1, 1, 2, 3]) for _ in range(rng.randint(0, 3))]
        strides = [rng.randint(0, 5) for _ in shape]
        offset = rng.randint(0, 4)
        reach = offset + sum((n - 1) * s for n, s in zip(shape, strides, strict=True))
        d, t = dc.raw_pair(dd, dc.values(rng, reach + rng.randint(1, 3)), shape, strides, offset)
        sizes = random_sizes(rng, shape)
        if not sizes:
            continue
        what = f"{record_name(t)}.expand({args_text(sizes)})"
        lead = len(sizes) > len(shape)
        apply(lambda x: x.expand(*sizes), d, t, what, (d, t), LEADING if lead else STRETCH)


@case("broadcast_tensors on seeded random groups, then indexing and permute on the results")
def random_tensors(ctx):
    dd = ctx.solution
    rng = random.Random(ctx.seed)
    for _ in range(120):
        target = [rng.choice([1, 2, 3, 4]) for _ in range(rng.randint(0, 3))]
        group = []
        for _ in range(rng.randint(1, 3)):
            shape = [n if rng.random() < 0.6 else 1 for n in target[rng.randint(0, len(target)) :]]
            if rng.random() < 0.1:
                shape = [rng.choice([1, 2, 3]) for _ in range(rng.randint(0, 3))]
            group.append(strided(dd, rng, tuple(shape)))
        names = ", ".join(str(tuple(g[0][1].shape)) for g in group)
        what = f"broadcast_tensors of shapes {names}"
        result = broadcast(dd, [g[0][0] for g in group], [g[0][1] for g in group], what)
        if result is None:
            continue
        for k, (one, one_t, (_, root)) in enumerate(zip(*result, group, strict=True)):
            compare(one, one_t, f"result {k} of {what}", root, TENSORS)
            if one_t.dim() >= 2:  # the views of the earlier lessons read an expanded tensor like any other
                dims = list(range(one_t.dim()))
                rng.shuffle(dims)
                index = (slice(None, None, 2), -1)
                compare(
                    one.permute(dims)[index], one_t.permute(dims)[index],
                    f"result {k} of {what}, then .permute({dims})[::2, -1]", root,
                    "a view of an expanded tensor is computed from its record like any other: a stride of 0 stays 0",
                )  # fmt: skip


@case("expand on a device with opaque buffers: broadcasting never looks inside a buffer")
def opaque(ctx):
    dd = ctx.solution
    device = dc.opaque_device(dd)
    rng = random.Random(ctx.seed)
    rule = STRETCH + "; expand is arithmetic on the record and never looks inside a buffer"
    for shape in SHAPES:
        d, t = dc.random_pair(dd, rng, shape, "float32", device)
        for _ in range(4):
            sizes = random_sizes(rng, shape) or [()]
            what = f"x.expand({args_text(sizes)}) on shape {shape}"
            apply(lambda x: x.expand(*sizes), d, t, what, (d, t), rule)
    a, ta = dc.random_pair(dd, rng, (3, 1), "float32", device)
    b, tb = dc.random_pair(dd, rng, (2, 1, 4), "int64", device)
    what = "broadcast_tensors of shapes (3, 1) and (2, 1, 4)"
    for k, (one, one_t) in enumerate(zip(*broadcast(dd, (a, b), (ta, tb), what), strict=True)):
        compare(one, one_t, f"result {k} of {what}", ((a, ta), (b, tb))[k], rule)

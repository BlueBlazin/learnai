"""Tests for dyad-view-reshape, a lesson of the chain `dyad` (the shape group).

Every result of `view`, `reshape`, `flatten`, and `unflatten` is compared with PyTorch
on its record (shape, strides, offset), contiguity, values, whether it shares the
storage of the tensor it came from, and `_base`. `view` must raise exactly where
PyTorch's `view` raises, and `reshape` must return a view exactly where PyTorch's
`reshape` returns one. A copy must own a contiguous storage of exactly its elements.

Only the four methods are called. The helpers `_infer_size` and `_view_strides` of the
starter are a suggested split and are never called by a test.

Sizes are ints (and -1), given as separate arguments or as one tuple or list. `flatten`
on a 0-d tensor is called only with axes 0 and -1: the statement defines nothing else.

Which case is written for which mutant:
    view_requires_contiguous, view_never_refuses         worked_example, view_rule
    strides_as_if_contiguous                             worked_example, view_rule
    size_one_axis_ends_chunk, leading_ones_refused       size_one
    minus_one_not_dividing                               shapes
    reshape_always_copies, reshape_copy_is_a_view        worked_example, reshape
    reshape_copy_keeps_layout                            reshape
    empty_tensor_refused                                 empty_and_scalar
    flatten_one_axis_new_view                            flatten
    view_unchanged_is_self                               shapes
"""

# ruff: noqa: B023
# The lambdas below close over loop variables on purpose: `dc.both` calls each at once,
# before the loop moves on.

import itertools
import random

from learnai.judge import case, check
from learnai.kit import dyadcheck as dc

VIEW = "view returns a view: the same offset and a new shape and strides over the same storage"
ROOT = "`_base` is the tensor that owns the storage (the root), not the view it was made from"
RULE = (
    "a view exists when every chunk of old axes (a run of elements evenly spaced in storage) "
    "is used up exactly by new axes: a new axis may split a chunk and may not span two; a new "
    "axis cut from a chunk has stride covered * base"
)
ONES = (
    "an old axis of size 1 never ends a chunk, whatever its stride, and a new axis of size 1 "
    "is taken into the chunk at its right with stride covered * base; " + RULE
)
SHAPE = (
    "one size may be -1 and is replaced by numel divided by the product of the others; "
    "RuntimeError for two -1, for a size below -1, for a -1 that has no whole answer or "
    "stands beside a size of 0, and for a shape that does not hold numel() elements"
)
RESHAPE = (
    "reshape returns the view when view would succeed, and otherwise a copy: a new contiguous "
    "tensor of the new shape that owns its storage, with `_base` None"
)
FLATTEN = (
    "flatten(start_dim, end_dim) merges those axes as reshape does; when both name one axis "
    "the result is the tensor itself, and a 0-d tensor gives shape (1,)"
)
UNFLATTEN = (
    "unflatten(dim, sizes) is the view with axis dim replaced by axes of the given sizes; "
    "RuntimeError when they do not multiply to the size of the axis"
)
EMPTY = (
    "a tensor with no elements can always be viewed: with the same shape it keeps its strides, "
    "and with another shape it gets the contiguous strides of that shape"
)
NEW = "view returns a new tensor object whose `_base` is the root, also when the shape does not change"
COST = "a view runs no kernel, and the copy of a reshape is one call of the `copy` kernel"

# Every axis has its own size, and a size of 1 appears in every position.
SHAPES = [(), (4,), (1,), (3, 5), (1, 5), (3, 1), (2, 3, 4), (1, 3, 4), (2, 1, 4), (2, 3, 1)]
SHAPES_4D = [(2, 3, 4, 5), (1, 3, 4, 5), (2, 3, 1, 5), (2, 3, 4, 1)]


def args_text(args):
    return ", ".join(map(str, args))


def record_name(t, name="x"):
    return f"{name} (shape {tuple(t.shape)}, strides {tuple(t.stride())}, offset {t.storage_offset()})"


def counting(dd, shape):
    """An int64 tensor whose element is its storage position, built without `view`."""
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


def is_view(d, t, what, root, rule):
    """`d` is a view of the root's storage with PyTorch's record, values, and `_base`."""
    root_d = root[0]
    check.that(
        isinstance(d, type(root_d)) and d._storage is root_d._storage,
        f"shared storage after {what}: expected a view of the same storage, got a tensor "
        f"with a storage of its own; {rule}",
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


def view(call, d, t, what, root, rule=RULE):
    """`view`, `unflatten`: a new view object with PyTorch's record, or both raise."""
    result = dc.both(lambda: call(d), lambda: call(t), what, rule)
    if result is not None:
        dc.check_new_view(result[0], d, what)
        is_view(*result, what, root, rule)
    return result


def reshape(call, d, t, what, root, rule=RESHAPE):
    """`reshape`, `flatten`: the view PyTorch returns, or a copy where PyTorch copies."""
    result = dc.both(lambda: call(d), lambda: call(t), what, rule)
    if result is None:
        return None
    got, want = result
    if dc.same_storage(want, t):
        check.that(
            (got is d) == (want is t),
            f"the result after {what}: expected {'the tensor itself' if want is t else 'a new tensor object'}; {rule}",
            f"{what}\n  torch  {dc.describe(want)}\n",
        )
        is_view(got, want, what, root, rule)
    else:
        check.that(
            got._storage is not d._storage,
            f"shared storage after {what}: expected a copy with a storage of its own, got a "
            f"view of the same storage; no strides show these elements in this shape; {rule}",
            f"{what}\n  dyad   {dc.describe(got)}\n  torch  {dc.describe(want)}\n",
        )
        dc.check(got, want, what, exact=True, rule=rule)
        dc.check_fresh(got, what, rule)
    return result


def factor(rng, n):
    """A random shape with `n` elements, sometimes with a -1 and sometimes wrong."""
    if n == 0:
        shape = [rng.choice([0, 1, 2, 3]) for _ in range(rng.randint(1, 3))]
        if 0 not in shape:
            shape[rng.randrange(len(shape))] = 0
    else:
        shape, rest = [], n
        for p in (2, 2, 2, 3, 3, 5, 7):
            if rest % p == 0 and rng.random() < 0.6:
                if shape and rng.random() < 0.5:
                    shape[-1] *= p
                else:
                    shape.append(p)
                rest //= p
        shape.append(rest)
        rng.shuffle(shape)
        for _ in range(rng.choice([0, 0, 1, 2])):
            shape.insert(rng.randint(0, len(shape)), 1)
    r = rng.random()
    if r < 0.2 and shape:
        shape[rng.randrange(len(shape))] = -1
    elif r < 0.25 and shape:
        shape[rng.randrange(len(shape))] += 1
    return shape


@case("the statement's example: views of a transposed and of a stepped tensor, and reshape", public=True)
def worked_example(ctx):
    dd = ctx.solution
    base_d, base_t = counting(dd, (24,))
    a_d, a_t = base_d.view(2, 3, 4), base_t.view(2, 3, 4)
    is_view(a_d, a_t, "x.view(2, 3, 4) on shape (24,)", (base_d, base_t), RULE)
    root = (base_d, base_t)
    s_d, s_t = a_d.transpose(0, 1), a_t.transpose(0, 1)
    name = "t (shape (3, 2, 4), strides (4, 12, 1))"
    dc.check_raises(lambda: s_d.view(3, 8), lambda: s_t.view(3, 8), f"{name}.view(3, 8)", RULE)
    view(lambda x: x.view(3, 2, 2, 2), s_d, s_t, f"{name}.view(3, 2, 2, 2)", root)
    dc.check_raises(lambda: s_d.view(6, 4), lambda: s_t.view(6, 4), f"{name}.view(6, 4)", RULE)
    reshape(lambda x: x.reshape(3, 8), s_d, s_t, f"{name}.reshape(3, 8)", root)
    reshape(lambda x: x.reshape(3, 2, 2, 2), s_d, s_t, f"{name}.reshape(3, 2, 2, 2)", root)
    got = s_d.reshape(3, 8)[0].tolist()
    check.that(
        got == [0, 1, 2, 3, 12, 13, 14, 15],
        f"{name}.reshape(3, 8)[0]: expected [0, 1, 2, 3, 12, 13, 14, 15], got {got}; {RESHAPE}",
    )
    x_d, x_t = counting(dd, (3, 4))
    for index, text in [((slice(None), slice(None, None, 2)), "x[:, ::2]"), ((slice(None), slice(None, 2)), "x[:, :2]")]:
        what = f"{text}.view(6) on x of shape (3, 4)"
        view(lambda x: x.view(6), x_d[index], x_t[index], what, (x_d, x_t))
    for index, text, calls in [
        ((..., slice(None, None, 2)), "x[:, :, ::2]", [(6, 2), (12,)]),
        ((slice(None), slice(None, None, 2)), "x[:, ::2]", [(2, 8), (2, 2, 2, 2)]),
    ]:
        for shape in calls:
            what = f"{text}.view({args_text(shape)}) on x of shape (2, 3, 4)"
            view(lambda x: x.view(*shape), a_d[index], a_t[index], what, root)
    reshape(lambda x: x.flatten(1, 2), s_d, s_t, f"{name}.flatten(1, 2)", root, FLATTEN)
    m_d, m_t = counting(dd, (2, 3))
    p_d, p_t = m_d.permute(1, 0), m_t.permute(1, 0)
    for shape in [(3, 2, 1), (6,), (1, 3, 2), (2, 3)]:
        what = f"m (shape (3, 2), strides (1, 3)).view({args_text(shape)})"
        view(lambda x: x.view(*shape), p_d, p_t, what, (m_d, m_t), ONES)
    check.that(
        base_d._storage.tolist() == list(range(24)),
        "storage of x after these calls: a view changes the record and never a cell",
    )


@case("view: -1, the forms of the shape, a new object for the same shape, errors of the shape", public=True)
def shapes(ctx):
    dd = ctx.solution
    d, t = counting(dd, (24,))
    for shape in [
        (24,), (2, 12), (4, 6), (2, 3, 4), (4, 3, 2), (2, 2, 2, 3), (-1,), (2, -1), (-1, 6), (2, -1, 4),
        ([2, 12],), ((4, -1),), ([-1],), (1, 24), (24, 1), (24, 1, -1), (1, -1, 1), (2, 1, 3, 1, 4),
    ]:  # fmt: skip
        what = f"x.view({args_text(shape)}) on shape (24,)"
        view(lambda x: x.view(*shape), d, t, what, (d, t), SHAPE)
        reshape(lambda x: x.reshape(*shape), d, t, f"x.reshape({args_text(shape)}) on shape (24,)", (d, t))
    for shape in [(5, 5), (25,), (2, 3), (-1, -1), (2, -1, -1), (5, -1), (7, -1), (-1, 48), (0, -1), (-2, 12), (-2, -12), (2, -3, 4), (0,), (24, 0)]:
        what = f"x.view({args_text(shape)}) on shape (24,)"
        dc.check_raises(lambda: d.view(*shape), lambda: t.view(*shape), what, SHAPE)
        what = f"x.reshape({args_text(shape)}) on shape (24,)"
        dc.check_raises(lambda: d.reshape(*shape), lambda: t.reshape(*shape), what, SHAPE)
    # A view with the shape the tensor already has is still a new view.
    a_d, a_t = counting(dd, (2, 3, 4))
    for source_d, source_t, name in [(a_d, a_t, "x"), (a_d[1:, ::2], a_t[1:, ::2], "x[1:, ::2]")]:
        shape = tuple(source_d.shape)
        for method in ("view", "reshape"):
            what = f"{name}.{method}({args_text(shape)})"
            got, _ = view(lambda x: getattr(x, method)(*shape), source_d, source_t, what, (a_d, a_t))
            check.that(got is not source_d, f"{what}: expected a new tensor object; {NEW}")
            check.that(got._base is a_d, f"`_base` after {what}: expected x, the root; {NEW}")


@case("the view rule on tensors that are not contiguous: transposed, stepped, sliced, expanded", public=True)
def view_rule(ctx):
    dd = ctx.solution
    a_d, a_t = counting(dd, (2, 3, 4))
    root = (a_d, a_t)
    for make, name, new_shapes in [
        (lambda x: x.transpose(0, 1), "x.transpose(0, 1)", [(3, 2, 4), (3, 2, 2, 2), (3, 8), (6, 4), (24,), (3, 2, 4, 1), (3, 1, 2, 4)]),
        (lambda x: x.transpose(1, 2), "x.transpose(1, 2)", [(2, 4, 3), (2, 12), (8, 3), (2, 2, 2, 3), (4, 2, 3)]),
        (lambda x: x.permute(2, 0, 1), "x.permute(2, 0, 1)", [(4, 6), (4, 2, 3), (8, 3), (2, 2, 6), (24,)]),
        (lambda x: x[:, :, ::2], "x[:, :, ::2]", [(6, 2), (12,), (2, 6), (3, 4), (2, 3, 2, 1)]),
        (lambda x: x[:, ::2], "x[:, ::2]", [(2, 8), (2, 2, 2, 2), (4, 4), (16,), (2, 2, 4)]),
        (lambda x: x[::1, 1:], "x[:, 1:]", [(2, 8), (4, 4), (2, 2, 4), (2, 2, 2, 2), (16,)]),
        (lambda x: x[:, :, 1:3], "x[:, :, 1:3]", [(6, 2), (12,), (2, 6), (2, 3, 2)]),
        (lambda x: x[1], "x[1]", [(12,), (4, 3), (2, 6)]),  # contiguous at an offset
        (lambda x: x[:, 1], "x[:, 1]", [(8,), (2, 2, 2), (4, 2)]),
        (lambda x: x[..., 2], "x[..., 2]", [(6,), (3, 2), (2, 3, 1)]),  # strides (12, 4): one chunk
        (lambda x: x[:, 0, ::3], "x[:, 0, ::3]", [(4,), (2, 2), (1, 4)]),
    ]:
        d, t = make(a_d), make(a_t)
        for shape in new_shapes:
            what = f"{name}.view({args_text(shape)}) on x of shape (2, 3, 4): {record_name(t, 'the tensor')}"
            view(lambda x: x.view(*shape), d, t, what, root)
            what = f"{name}.reshape({args_text(shape)}) on x of shape (2, 3, 4): {record_name(t, 'the tensor')}"
            reshape(lambda x: x.reshape(*shape), d, t, what, root)
    # Stride 0: an expanded axis merges with its neighbor only when the product rule holds.
    r_d, r_t = counting(dd, (3,))
    e_d, e_t = r_d.expand(2, 3), r_t.expand(2, 3)
    for shape in [(6,), (2, 3, 1), (1, 2, 3), (3, 2)]:
        what = f"r.expand(2, 3).view({args_text(shape)}): strides (0, 1)"
        view(lambda x: x.view(*shape), e_d, e_t, what, (r_d, r_t))
    one_d, one_t = dc.pair(dd, [[7]], "int64")
    f_d, f_t = one_d.expand(2, 3), one_t.expand(2, 3)
    for shape in [(6,), (3, 2), (1, 6)]:
        what = f"dd.tensor([[7]]).expand(2, 3).view({args_text(shape)}): strides (0, 0)"
        view(lambda x: x.view(*shape), f_d, f_t, what, (one_d, one_t))
    # Records laid directly over a storage.
    for shape, strides, offset, new_shapes in [
        ((3, 2), (4, 2), 1, [(6,), (2, 3), (3, 2, 1)]),  # one chunk, spaced 2 apart
        ((3, 2), (5, 2), 0, [(6,), (2, 3), (3, 1, 2)]),  # two chunks
        ((2, 3, 2), (12, 4, 2), 3, [(12,), (4, 3), (6, 2), (2, 6)]),
        ((2, 3, 2), (13, 4, 2), 0, [(12,), (4, 3), (2, 6), (2, 3, 2), (2, 2, 3)]),
        ((2, 3, 2), (12, 5, 2), 0, [(12,), (6, 2), (2, 6), (2, 3, 2)]),
    ]:
        d, t = dc.raw_pair(dd, list(range(40)), shape, strides, offset, "int64")
        for new_shape in new_shapes:
            what = f"{record_name(t)}.view({args_text(new_shape)})"
            view(lambda x: x.view(*new_shape), d, t, what, (d, t))


@case("axes of size 1: old ones never end a chunk, new ones take the stride covered * base", public=True)
def size_one(ctx):
    dd = ctx.solution
    for shape, strides, offset, new_shapes in [
        ((3, 1, 2), (4, 7, 2), 1, [(6,), (3, 2), (1, 6, 1), (2, 3), (3, 1, 1, 2)]),
        ((1, 3, 2), (7, 4, 2), 1, [(6,), (2, 3), (3, 2), (1, 1, 6)]),
        ((3, 2, 1), (4, 2, 9), 1, [(6,), (2, 3), (6, 1), (3, 2)]),
        ((2, 1, 3), (5, 1, 1), 0, [(6,), (2, 3), (2, 3, 1), (1, 2, 1, 3, 1), (3, 2)]),
        ((1, 1, 4), (0, 9, 3), 2, [(4,), (2, 2), (4, 1), (1, 4)]),
        ((2, 2), (3, 2), 0, [(2, 2, 1), (2, 1, 2), (1, 2, 2), (1, 2, 1, 2, 1), (4,), (4, 1), (1, 4)]),
    ]:
        d, t = dc.raw_pair(dd, list(range(30)), shape, strides, offset, "int64")
        for new_shape in new_shapes:
            what = f"{record_name(t)}.view({args_text(new_shape)})"
            view(lambda x: x.view(*new_shape), d, t, what, (d, t), ONES)
            what = f"{record_name(t)}.reshape({args_text(new_shape)})"
            reshape(lambda x: x.reshape(*new_shape), d, t, what, (d, t), ONES + "; " + RESHAPE)
    a_d, a_t = counting(dd, (2, 3, 4))
    for make, name, new_shapes in [
        (lambda x: x[:, 1:2], "x[:, 1:2]", [(8,), (2, 4), (2, 2, 2), (1, 2, 4)]),
        (lambda x: x[:, :1].transpose(0, 1), "x[:, :1].transpose(0, 1)", [(8,), (2, 4), (2, 1, 4, 1)]),
        (lambda x: x[:, 1:2].permute(1, 2, 0), "x[:, 1:2].permute(1, 2, 0)", [(8,), (4, 2), (2, 2, 2), (1, 4, 1, 2)]),
        (lambda x: x[1:, :, 2:3], "x[1:, :, 2:3]", [(3,), (3, 1), (1, 3)]),
    ]:
        d, t = make(a_d), make(a_t)
        for new_shape in new_shapes:
            what = f"{name}.view({args_text(new_shape)}) on x of shape (2, 3, 4): {record_name(t, 'the tensor')}"
            view(lambda x: x.view(*new_shape), d, t, what, (a_d, a_t), ONES)


@case("reshape: a view where one exists, else a copy that owns its storage; writes; kernel calls", public=True)
def reshape_case(ctx):
    dd = ctx.solution
    rng = random.Random(ctx.seed)
    a_d, a_t = dc.random_pair(dd, rng, (2, 3, 4))
    s_d, s_t = a_d.transpose(0, 1), a_t.transpose(0, 1)
    copy_d, copy_t = s_d.reshape(3, 8), s_t.reshape(3, 8)
    what = "c = x.transpose(0, 1).reshape(3, 8) on x of shape (2, 3, 4)"
    check.that(
        copy_d._base is None and copy_d._storage is not a_d._storage,
        f"{what}: expected a copy that owns its storage, with `_base` None; {RESHAPE}",
    )
    copy_d[0, 4], copy_t[0, 4] = 50.0, 50.0
    dc.check_view(a_d, a_t, f"{what}; c[0, 4] = 50.0, read through x", rule="a write to a copy does not reach the tensor it was copied from; " + RESHAPE)
    view_d, view_t = s_d.reshape(3, 2, 2, 2), s_t.reshape(3, 2, 2, 2)
    view_d[2, 1, 0, 1], view_t[2, 1, 0, 1] = -7.0, -7.0
    what = "v = x.transpose(0, 1).reshape(3, 2, 2, 2); v[2, 1, 0, 1] = -7.0"
    dc.check_view(a_d, a_t, f"{what}, read through x", rule="a reshape that is a view writes into the storage of x; " + RESHAPE)
    # A copy is laid out in row-major order whatever the layout of the source.
    for shape in [(2, 3, 4), (3, 1, 4), (2, 5)]:
        (d, t), root = strided(dd, rng, shape)
        n = t.numel()
        for new_shape in [(n,), (-1, 2), (2, -1), tuple(reversed(shape)), (*shape, 1)]:
            what = f"{record_name(t)}.reshape({args_text(new_shape)})"
            reshape(lambda x: x.reshape(*new_shape), d, t, what, root)
    # Kernel calls, on a device that counts them.
    device = dc.counting_device(dd)
    c_d, c_t = dc.random_pair(dd, rng, (2, 3, 4), "float32", device)
    t_d, t_t = c_d.transpose(0, 1), c_t.transpose(0, 1)
    view(lambda x: x.view(3, 2, 2, 2), t_d, t_t, "x.transpose(0, 1).view(3, 2, 2, 2) on shape (2, 3, 4)", (c_d, c_t))
    reshape(lambda x: x.reshape(3, 8), t_d, t_t, "x.transpose(0, 1).reshape(3, 8) on shape (2, 3, 4)", (c_d, c_t))
    device.reset()
    c_d.view(4, 6), c_d.reshape(-1), t_d.view(3, 2, 2, 2), t_d.reshape(3, 2, 4), c_d.flatten(1), c_d.unflatten(2, (2, 2))
    dc.check_calls(device, {}, "views of a tensor of shape (2, 3, 4): view, reshape, flatten, unflatten", COST)
    device.reset()
    t_d.reshape(3, 8)
    dc.check_calls(device, {"copy": 1}, "x.transpose(0, 1).reshape(3, 8), which has to copy", COST)


@case("flatten and unflatten: every pair of axes, the tensor itself for one axis, errors", public=True)
def flatten(ctx):
    dd = ctx.solution
    rng = random.Random(ctx.seed)
    for shape in [(2, 3, 4), (3, 1, 4), (5,)]:
        d, t = counting(dd, shape)
        layouts = [(d, t, (d, t), f"x of shape {shape}")]
        if len(shape) > 1:
            dims = list(range(len(shape)))[::-1]
            layouts.append((d.permute(dims), t.permute(dims), (d, t), f"x.permute({dims}) on shape {shape}"))
        for source_d, source_t, root, name in layouts:
            axes = range(-len(shape), len(shape) + 1)
            for start, end in itertools.product(axes, axes):
                what = f"flatten({start}, {end}) of {name}"
                reshape(lambda x: x.flatten(start, end), source_d, source_t, what, root, FLATTEN)
            reshape(lambda x: x.flatten(), source_d, source_t, f"flatten() of {name}", root, FLATTEN)
            reshape(lambda x: x.flatten(1) if x.dim() > 1 else x.flatten(0), source_d, source_t, f"flatten(1) of {name}", root, FLATTEN)
            reshape(lambda x: x.flatten(end_dim=-2) if x.dim() > 1 else x.flatten(0), source_d, source_t, f"flatten(end_dim=-2) of {name}", root, FLATTEN)
    z_d, z_t = dc.pair(dd, 5.0)
    for args in [(), (0,), (0, 0), (0, -1), (-1, 0), (-1, -1)]:
        reshape(lambda x: x.flatten(*args), z_d, z_t, f"flatten({args_text(args)}) of a 0-d tensor", (z_d, z_t), FLATTEN)
    a_d, a_t = counting(dd, (2, 3, 4))
    (s_d, s_t), s_root = strided(dd, rng, (4, 6))
    for source_d, source_t, root, name, calls in [
        (a_d, a_t, (a_d, a_t), "x of shape (2, 3, 4)", [
            (2, (2, 2)), (2, [2, -1]), (-1, (4,)), (1, (1, 3, 1)), (0, (2, 1)), (1, (-1,)), (-3, (1, 1, 2)),
            (2, (3, 2)), (2, (-1, 3)), (2, (-1, -1)), (2, (-2, -2)), (2, (0, -1)), (2, (2, 2, 2)), (3, (2, 2)), (-4, (2,)),
        ]),
        (a_d.transpose(0, 2), a_t.transpose(0, 2), (a_d, a_t), "x.transpose(0, 2) on shape (2, 3, 4)", [(0, (2, 2)), (1, (3, 1)), (2, (1, 2)), (0, (3, -1))]),
        (s_d, s_t, s_root, record_name(s_t), [(0, (2, 2)), (1, (2, 3)), (1, (3, -1)), (-1, (1, 6, 1)), (0, (3, 2))]),
    ]:  # fmt: skip
        for dim, sizes in calls:
            what = f"unflatten({dim}, {sizes}) of {name}"
            view(lambda x: x.unflatten(dim, sizes), source_d, source_t, what, root, UNFLATTEN)
    dc.check_raises(lambda: z_d.unflatten(0, (1,)), lambda: z_t.unflatten(0, (1,)), "unflatten(0, (1,)) of a 0-d tensor", "a 0-d tensor has no axis to split: RuntimeError")
    no_sizes = "empty sizes raise RuntimeError, also on an axis of size 1: unflatten never removes an axis"
    o_d, o_t = counting(dd, (2, 1, 4))
    for source_d, source_t, name, dim, sizes in [
        (o_d, o_t, "x of shape (2, 1, 4)", 1, ()),
        (o_d, o_t, "x of shape (2, 1, 4)", 1, []),
        (o_d, o_t, "x of shape (2, 1, 4)", -2, ()),
        (o_d, o_t, "x of shape (2, 1, 4)", 0, ()),
        (o_d[:, :, :1], o_t[:, :, :1], "x[:, :, :1] of shape (2, 1, 1)", 2, ()),
        (z_d, z_t, "a 0-d tensor", 0, ()),
    ]:
        what = f"unflatten({dim}, {sizes}) of {name}"
        dc.check_raises(lambda: source_d.unflatten(dim, sizes), lambda: source_t.unflatten(dim, sizes), what, no_sizes)
    view(lambda x: x.unflatten(1, (1,)), o_d, o_t, "unflatten(1, (1,)) of x of shape (2, 1, 4)", (o_d, o_t), UNFLATTEN)


@case("tensors with no elements and 0-d tensors", public=True)
def empty_and_scalar(ctx):
    dd = ctx.solution
    z_d, z_t = dc.pair(dd, [[], []])  # shape (2, 0)
    sources = [
        (z_d, z_t, "x of shape (2, 0)"),
        (z_d.permute(1, 0), z_t.permute(1, 0), "x.permute(1, 0) of shape (0, 2)"),
        (z_d[:, None], z_t[:, None], "x[:, None] of shape (2, 1, 0)"),
    ]
    for source_d, source_t, name in sources:
        for shape in [(2, 0), (0, 2), (0,), (3, 0), (0, 5, 2), (1, 0), (-1, 3), (0, -1), (-1, 0), (2, -1), (2,), (0, 0)]:
            what = f"view({args_text(shape)}) of {name}"
            view(lambda x: x.view(*shape), source_d, source_t, what, (z_d, z_t), EMPTY)
            what = f"reshape({args_text(shape)}) of {name}"
            reshape(lambda x: x.reshape(*shape), source_d, source_t, what, (z_d, z_t), EMPTY)
        reshape(lambda x: x.flatten(), source_d, source_t, f"flatten() of {name}", (z_d, z_t), EMPTY)
    e_d, e_t = dc.raw_pair(dd, list(range(6)), (0, 3), (5, 2), 1)
    for shape in [(0, 3), (3, 0), (0,)]:
        what = f"{record_name(e_t)}.view({args_text(shape)})"
        view(lambda x: x.view(*shape), e_d, e_t, what, (e_d, e_t), EMPTY)
    s_d, s_t = dc.pair(dd, 5.0)
    zero = "a 0-d tensor has one element: every new axis has size 1 and gets stride 1"
    for shape in [((),), (1,), (1, 1), (-1,), (1, -1), (2,), (0,)]:
        what = f"view({args_text(shape)}) of a 0-d tensor"
        view(lambda x: x.view(*shape), s_d, s_t, what, (s_d, s_t), zero)
        reshape(lambda x: x.reshape(*shape), s_d, s_t, f"reshape({args_text(shape)}) of a 0-d tensor", (s_d, s_t), zero)
    v_d, v_t = counting(dd, (3,))
    view(lambda x: x.view(()), v_d[1:2], v_t[1:2], "x[1:2].view(()) on shape (3,): one element to a 0-d view", (v_d, v_t), zero)


@case("view and reshape with seeded random shapes on random chains of view operations")
def random_layouts(ctx):
    dd = ctx.solution
    rng = random.Random(ctx.seed)
    refused = viewed = 0
    for _ in range(350):
        shape = rng.choice(SHAPES + SHAPES_4D)
        d, t = dc.random_pair(dd, rng, shape, rng.choice(["float32", "int64"]))
        root = (d, t)
        name = f"x (shape {shape})"
        for _ in range(rng.randint(0, 3)):  # earlier view operations, applied to both
            ndim = t.dim()
            r = rng.random()
            if r < 0.3 and ndim:
                dims = list(range(ndim))
                rng.shuffle(dims)
                d, t, name = d.permute(dims), t.permute(dims), name + f".permute({dims})"
            elif r < 0.6 and ndim:
                index = tuple(
                    slice(rng.randint(0, 1), None, rng.choice([1, 1, 2])) if rng.random() < 0.6 else slice(None)
                    for _ in range(ndim)
                )
                text = ", ".join(f"{s.start or ''}:{'' if s.step in (None, 1) else ':' + str(s.step)}" for s in index)
                d, t, name = d[index], t[index], name + f"[{text}]"
            elif r < 0.75:
                dim = rng.randint(0, ndim)
                d, t, name = d.unsqueeze(dim), t.unsqueeze(dim), name + f".unsqueeze({dim})"
            elif r < 0.9 and 1 in t.shape and t.dim() < 5:
                sizes = [rng.choice([2, 3]) if n == 1 else n for n in t.shape]
                d, t, name = d.expand(sizes), t.expand(sizes), name + f".expand({sizes})"
            elif ndim >= 2:
                d, t, name = d.transpose(0, -1), t.transpose(0, -1), name + ".transpose(0, -1)"
        new_shape = factor(rng, t.numel())
        if rng.random() < 0.3:
            new_shape = [tuple(new_shape)]
        described = record_name(t, name)
        result = view(lambda x: x.view(*new_shape), d, t, f"{described}.view({args_text(new_shape)})", root)
        refused += result is None
        viewed += result is not None
        reshape(lambda x: x.reshape(*new_shape), d, t, f"{described}.reshape({args_text(new_shape)})", root)
    ctx.metric("views compared with PyTorch", viewed)
    ctx.metric("views that both libraries refused", refused)


@case("view and reshape on seeded random records laid directly over a storage")
def random_records(ctx):
    dd = ctx.solution
    rng = random.Random(ctx.seed)
    for _ in range(400):
        shape = [rng.choice([1, 2, 2, 3, 3, 4]) for _ in range(rng.randint(0, 4))]
        # Strides that are often, and not always, the product of what lies to the right.
        strides, span = [], rng.choice([1, 1, 2, 3, 0])
        for n in reversed(shape):
            strides.append(span if rng.random() < 0.75 else rng.randint(0, 9))
            span = strides[-1] * n
        strides.reverse()
        offset = rng.randint(0, 3)
        reach = offset + sum((n - 1) * s for n, s in zip(shape, strides, strict=True))
        d, t = dc.raw_pair(dd, dc.values(rng, reach + rng.randint(1, 3), "int64"), shape, strides, offset, "int64")
        for _ in range(3):
            new_shape = factor(rng, t.numel())
            view(lambda x: x.view(*new_shape), d, t, f"{record_name(t)}.view({args_text(new_shape)})", (d, t))
            reshape(lambda x: x.reshape(*new_shape), d, t, f"{record_name(t)}.reshape({args_text(new_shape)})", (d, t))


@case("flatten and unflatten on views with unusual strides, four axes, sizes of 1")
def random_flatten(ctx):
    dd = ctx.solution
    rng = random.Random(ctx.seed)
    for shape in SHAPES[1:] + SHAPES_4D:
        (d, t), root = strided(dd, rng, shape)
        name = record_name(t)
        axes = range(-len(shape), len(shape))
        for start, end in itertools.product(axes, axes):
            reshape(lambda x: x.flatten(start, end), d, t, f"{name}.flatten({start}, {end})", root, FLATTEN)
        for _ in range(8):
            dim = rng.randint(-len(shape), len(shape) - 1)
            sizes = factor(rng, shape[dim])
            if rng.random() < 0.5:
                sizes = tuple(sizes)
            view(lambda x: x.unflatten(dim, sizes), d, t, f"{name}.unflatten({dim}, {sizes})", root, UNFLATTEN)


@case("view and reshape on a device with opaque buffers: only the copy touches a buffer, in a kernel")
def opaque(ctx):
    dd = ctx.solution
    device = dc.opaque_device(dd)
    rng = random.Random(ctx.seed)
    rule = "a view is arithmetic on the record, and a copy is made by the device's `copy` kernel; " + RESHAPE
    for shape in SHAPES + SHAPES_4D[:1]:
        d, t = dc.random_pair(dd, rng, shape, "float32", device)
        root = (d, t)
        if len(shape) >= 2:
            d, t = d.transpose(0, -1), t.transpose(0, -1)
        for _ in range(4):
            new_shape = factor(rng, t.numel())
            what = f"{record_name(t)}.view({args_text(new_shape)})"
            view(lambda x: x.view(*new_shape), d, t, what, root, rule)
            what = f"{record_name(t)}.reshape({args_text(new_shape)})"
            reshape(lambda x: x.reshape(*new_shape), d, t, what, root, rule)
        reshape(lambda x: x.flatten(), d, t, f"{record_name(t)}.flatten()", root, rule)

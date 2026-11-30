"""Tests for dyad-inplace, a lesson of the chain `dyad` (the computing group).

Every in-place operation is run on the same tensors in dyad and in PyTorch. Both must
refuse or both must succeed. Afterwards the base of the tensor written to, and views made
before the write, are compared with PyTorch's on dtype, shape, values, and `_version`, and
the record of the tensor written to must be what it was. A refused operation must leave
the cells and `_version` alone.

Tolerances. Everything is compared exactly: in-place `+`, `-`, `*`, `/` (a float32
destination with a float64 tensor operand included, which both libraries compute in
float64 and cast once), and `fill_`, `copy_`, and assignment, which store values.

Values stored fit the dtype of the destination, and `copy_` gets a tensor. Where an
assignment is let through although its value shares cells with the view, it is compared
only when the result does not depend on the order of the loop (`x[:] = x[0]`: row 0 is
only ever overwritten with itself).

Which case is written for which mutant:
    cast_not_checked, div_rule_forgotten, bool_sub_allowed   worked_example / arithmetic
    bool_add_stores_two                                      arithmetic
    destination_broadcast                                    shapes
    iadd_rebinds                                             worked_example, augmented
    version_only_for_owner, fill_version_not_raised          worked_example, fill_and_copy
    copy_applies_cast_rule                                   fill_and_copy
    setitem_counts_twice                                     worked_example, assignment
    expanded_write_allowed, fill_refuses_expanded            worked_example, overlaps
    partial_overlap_not_checked, copy_checks_missing         worked_example, overlaps
    copy_checks_the_expanded_source                          worked_example, overlaps
    assignment_is_plain_copy                                 worked_example, assignment
    assignment_keeps_leading_ones                            assignment
    fill_with_a_tensor_unchecked                             overlaps
    wider_operand_cast_first                                 arithmetic, kernel_calls
    inplace_through_a_temporary                              kernel_calls
"""

import itertools
import operator
import random

import torch

from learnai.judge import case, check
from learnai.kit import dyadcheck as dc

NAMES = ("float32", "float64", "int64", "bool")

PATH = (
    "an in-place operation casts the other operand to the dtype of the tensor, broadcasts "
    "it to the tensor's shape, and writes the result into the tensor's own cells with one "
    "binary kernel call whose destination is also its left operand"
)
WIDER = (
    "when the result type is wider than the tensor (float64 for a float32 tensor and a "
    "float64 tensor operand) the result is computed out of place in the result type, by "
    "_binary_op(op, t, other), and one copy casts it into the tensor"
)
CAST = (
    "the result type of an in-place operation (float32 for div of non-floats) must not "
    "have a higher category than the dtype of the tensor written to: RuntimeError otherwise"
)
BOOL = (
    "a bool cell holds 0 or 1: add_ on a bool tensor runs the kernel operation logical_or, "
    "and sub_ with a bool operand raises RuntimeError"
)
SHAPE = (
    "the other operand is broadcast to the shape of the tensor written to, which is never "
    "broadcast itself: a broadcast shape that is not the tensor's shape raises RuntimeError"
)
SELF = "an in-place operation returns the tensor it was called on, with its record and dtype unchanged"
IADD = (
    "`x += y` calls x.__iadd__(y) and binds x to what it returns, which must be x itself; "
    "the same holds for -=, *=, and /="
)
VERSION = (
    "each in-place operation raises the storage's `_version` by exactly 1, through "
    "whichever tensor it was made, and a refused operation leaves it alone"
)
REFUSED = "an operation that raises does so before anything is written"
FILL = (
    "fill_(value) casts a number, or the element of a 0-d tensor, to the dtype of the "
    "tensor and stores it in every cell the tensor covers; a tensor with axes raises "
    "RuntimeError"
)
COPY = (
    "copy_(src) broadcasts src to the shape of the tensor and casts it to the tensor's "
    "dtype, from any dtype to any dtype, with no rule about result types"
)
ASSIGN = (
    "x[index] = value makes the view x[index] and then writes a tensor value into it "
    "with _copy_to, or fills it with a number (fill_)"
)
COPY_TO = (
    "_copy_to(dst, src): equal shapes are dst.copy_(src); otherwise a 0-d src fills, "
    "dst.fill_(src); otherwise the leading axes of size 1 are dropped from src, the rest "
    "is expanded to the shape of dst, and dst.copy_ gets that view, so the overlap check "
    "sees the stretched view"
)
INTERNAL = (
    "add_, sub_, mul_, div_, copy_, fill_ with a tensor, and assignment of a tensor refuse "
    "a destination with stride 0 on an axis of 2 or more (_check_no_internal_overlap); "
    "fill_ with a number, zero_, and assignment of a number do not check"
)
PARTIAL = (
    "an operand that partly overlaps the destination is refused by "
    "_check_no_partial_overlap(destination, operand) before anything is written; copy_ "
    "checks its source as it was passed, before it is broadcast"
)
LATER = (
    "an index that holds a list or a tensor raises NotImplementedError in __setitem__, "
    "with nothing written, until the lesson Writing with Index Tensors"
)
COST = (
    "an in-place operation allocates no result: x.add_(y) is one binary kernel call, plus "
    "one copy when a tensor y is cast (a float64 y into a float32 x is the exception: two "
    "copies and one binary); fill_ with a number is one fill; copy_ and x[index] = tensor "
    "are one copy"
)

OPS = {
    "add_": lambda x, y: x.add_(y),
    "sub_": lambda x, y: x.sub_(y),
    "mul_": lambda x, y: x.mul_(y),
    "div_": lambda x, y: x.div_(y),
}


def text(x):
    """An operand as a message names it."""
    if isinstance(x, torch.Tensor):
        name = str(x.dtype).removeprefix("torch.")
        if x.dim() == 0:
            return f"a 0-d {name} tensor"
        return f"({name}, shape {tuple(x.shape)}, strides {tuple(x.stride())}, offset {x.storage_offset()})"
    return f"the Python {type(x).__name__} {x!r}"


def cells(t):
    """The set of storage positions a torch tensor covers."""
    shape, strides, offset = tuple(t.shape), tuple(t.stride()), t.storage_offset()
    return {
        offset + sum(i * s for i, s in zip(index, strides, strict=True))
        for index in itertools.product(*map(range, shape))
    }


def inplace(dd, what, call, target, root, rule=PATH, *, exact=True, views=(), returns_self=True, values=True):
    """Run `call(0)` in dyad and `call(1)` in PyTorch and compare what they left behind.

    `target` and `root` are (dyad, torch) pairs: the tensor written to and its base.
    Returns True when the operation ran and False when both libraries refused it.
    """
    before = repr(root[0].tolist()), root[0]._version
    layout = target[0].shape, target[0].stride(), target[0].storage_offset(), target[0].dtype
    result = dc.both(lambda: call(0), lambda: call(1), what, rule)
    if result is None:
        after = repr(root[0].tolist()), root[0]._version
        check.that(
            after == before,
            f"cells and `_version` after {what}, which raises: expected both unchanged "
            f"(`_version` {before[1]}), got `_version` {after[1]} and "
            f"{'the same' if after[0] == before[0] else 'other'} values; {REFUSED}",
            f"before\n  {before[0]}\nafter\n  {after[0]}\n",
        )
    elif returns_self:
        check.that(
            result[0] is target[0],
            f"the result of {what}: expected the tensor itself (`result is x`), got "
            f"{'another tensor' if isinstance(result[0], dd.Tensor) else repr(result[0])}; {SELF}",
        )
    now = target[0].shape, target[0].stride(), target[0].storage_offset(), target[0].dtype
    check.that(
        now == layout,
        f"the record of the tensor after {what}: expected shape, strides, offset, and dtype "
        f"unchanged {layout}, got {now}; {SELF}",
    )
    for d, t in (root, *views):
        name = "the base" if d is root[0] else "a view made before the write"
        if values:
            dc.check(d, t, f"{what} (comparing {name})", dd=dd, exact=exact, rule=rule)
        check.that(
            d._version == t._version,
            f"`_version` of {name} after {what}: expected {t._version}, got {d._version}; {VERSION}",
        )
    return result is not None


def expect(error, call, what, rule):
    """`call` raises `error` (a class). A stub's NotImplementedError is passed on."""
    try:
        got = call()
    except NotImplementedError:
        raise
    except error:
        return
    except Exception as other:  # noqa: BLE001
        check.that(False, f"{what}: expected {error.__name__}, got {type(other).__name__}: {other}; {rule}")
    shown = got.tolist() if hasattr(got, "tolist") else got
    check.that(False, f"{what}: expected {error.__name__}, got {shown!r}; {rule}")


def store(x, index, value):
    x[index] = value


def show(index):
    """An index as a learner writes it: `1:, ::2` for (slice(1, None), slice(None, None, 2))."""

    def one(item):
        if isinstance(item, slice):
            parts = ["" if p is None else str(p) for p in (item.start, item.stop, item.step)]
            return ":".join(parts[:2]) + (f":{parts[2]}" if parts[2] else "")
        return "..." if item is Ellipsis else repr(item)

    return ", ".join(one(item) for item in (index if isinstance(index, tuple) else (index,)))


def view_pair(dd, rng, dtype, device=None):
    """A (3, 4) view with strides and an offset, and its (7, 9) base: ((d, t), (root_d, root_t))."""
    root = dc.random_pair(dd, rng, (7, 9), dtype, device)
    return (root[0][1::2, 1::2], root[1][1::2, 1::2]), root


@case("the statement's example: add_ through a view, +=, assignment, fill_, and two refusals", public=True)
def worked_example(ctx):
    dd = ctx.solution
    x = (dd.arange(12.0).view(3, 4), torch.arange(12.0).view(3, 4))
    root = (x[0]._base, x[1]._base)
    col = (x[0][:, 1], x[1][:, 1])
    row = dc.pair(dd, [10, 20, 30, 40], "int64")
    names = "with x = dd.arange(12.0).view(3, 4), col = x[:, 1], row = dd.tensor([10, 20, 30, 40])"
    tail = (x[0][1:], x[1][1:])
    inplace(dd, f"x[1:].add_(row) {names}", lambda k: tail[k].add_(row[k]), tail, root, views=[x, col])
    for k in (0, 1):
        alias = x[k]
        alias += 1
        if k == 0:
            check.that(alias is x[0], f"`x += 1` {names}: expected x to stay the same object, got a new tensor; {IADD}")
    dc.check(col[0], col[1], f"col after `x += 1` {names}", exact=True, rule=IADD)
    check.that(col[0]._version == 2, f"`_version` after x[1:].add_(row) and `x += 1`: expected 2, got {col[0]._version}; {VERSION}")
    inplace(dd, f"`x[0] = 7` {names}", lambda k: store(x[k], 0, 7), x, root, ASSIGN, views=[col], returns_self=False)
    value = dc.pair(dd, [[1.5], [2.5], [3.5]])
    what = f"`x[:, ::3] = dd.tensor([[1.5], [2.5], [3.5]])` {names}"
    inplace(dd, what, lambda k: store(x[k], (slice(None), slice(None, None, 3)), value[k]), x, root, ASSIGN, views=[col], returns_self=False)
    inplace(dd, f"col.fill_(0) {names}", lambda k: col[k].fill_(0), col, root, FILL, views=[x])
    ran = inplace(dd, f"x[1:].add_(x[:-1]) {names}", lambda k: x[k][1:].add_(x[k][:-1]), x, root, PARTIAL, views=[col], returns_self=False)
    check.that(not ran, "the test is wrong: PyTorch allows x[1:].add_(x[:-1])")
    ran = inplace(dd, f"x.copy_(x[0]) {names}", lambda k: x[k].copy_(x[k][0]), x, root, PARTIAL, views=[col])
    check.that(not ran, "the test is wrong: PyTorch allows x.copy_(x[0])")
    ran = inplace(dd, f"`x[:] = x[0]` {names}", lambda k: store(x[k], slice(None), x[k][0]), x, root, COPY_TO, views=[col], returns_self=False)
    check.that(ran, "the test is wrong: PyTorch refuses x[:] = x[0]")
    e = (x[0][0].expand(2, 4), x[1][0].expand(2, 4))
    ran = inplace(dd, f"x[0].expand(2, 4).mul_(2) {names}", lambda k: e[k].mul_(2), e, root, INTERNAL, views=[x])
    check.that(not ran, "the test is wrong: PyTorch allows mul_ on an expanded tensor")
    ran = inplace(dd, f"x[0].expand(2, 4).fill_(1) {names}", lambda k: e[k].fill_(1), e, root, INTERNAL, views=[x])
    check.that(ran, "the test is wrong: PyTorch refuses fill_ on an expanded tensor")
    i = dc.pair(dd, [1, 2, 3], "int64")
    for name, call in [
        ("x.add_(True)", lambda k: i[k].add_(True)),
        ("x.mul_(2.0)", lambda k: i[k].mul_(2.0)),
        ("x.div_(1)", lambda k: i[k].div_(1)),
        ("x.copy_(dd.tensor([1.5, 2.5, 3.5]))", lambda k: i[k].copy_((dd.tensor, torch.tensor)[k]([1.5, 2.5, 3.5]))),
    ]:
        inplace(dd, f"{name} with the int64 tensor x = [1, 2, 3]", call, i, i, COPY if "copy_" in name else CAST)


@case("add_, sub_, mul_, div_: every pair of dtypes, tensors and Python numbers, through a view", public=True)
def arithmetic(ctx):
    dd = ctx.solution
    rng = random.Random(ctx.seed)
    for name, op in OPS.items():
        for left, right in itertools.product(NAMES, repeat=2):
            rule = BOOL if "bool" in (left, right) and name in ("add_", "sub_") else CAST
            for shape in [(3, 4), (4,), (1,), ()]:
                x, root = view_pair(dd, rng, left)
                y = dc.strided_pair(dd, rng, shape, right)
                what = f"x.{name}(y) with x = {text(x[1])} and y = {text(y[1])}"
                if left == "float32" and right == "float64" and shape:
                    rule = WIDER
                inplace(dd, what, lambda k, x=x, y=y, op=op: op(x[k], y[k]), x, root, rule)
                if left == "bool":
                    dc.check(root[0].long(), root[1].long(), f"x.long() after {what}", exact=True, rule=BOOL)
        for left in NAMES:
            for number in (2, 1.5, True, -3, 0.5):
                x, root = view_pair(dd, rng, left)
                what = f"x.{name}({number!r}) with x = {text(x[1])}"
                inplace(dd, what, lambda k, x=x, n=number, op=op: op(x[k], n), x, root, CAST)
    x = dc.random_pair(dd, rng, (2, 3))
    for bad in (None, "a", [1.0, 2.0, 3.0]):
        what = f"x.add_({bad!r}) with a float32 tensor x"
        expect(TypeError, lambda bad=bad: x[0].add_(bad), what, "an operand that is not a tensor, a bool, an int, or a float raises TypeError, as in result_type")
    check.that(x[0]._version == 0, f"`_version` after three refused add_ calls: expected 0, got {x[0]._version}; {VERSION}")


@case("the destination is never broadcast: shapes that fit it and shapes that do not", public=True)
def shapes(ctx):
    dd = ctx.solution
    rng = random.Random(ctx.seed)
    fits = [((2, 3), (3,)), ((2, 3), (1,)), ((2, 3), ()), ((2, 3), (2, 1)), ((2, 3), (1, 1)), ((2, 1, 3), (1, 3)),
            ((1,), ()), ((), ()), ((1, 3), (3,)), ((0, 3), (3,)), ((2, 0), (1,)), ((0,), ())]  # fmt: skip
    fits_not = [((3,), (2, 3)), ((3,), (1, 3)), ((2, 3), (2,)), ((2, 1), (2, 3)), ((), (1,)), ((1,), (3,)),
                ((2, 3), (1, 1, 3)), ((1, 3), (2, 1)), ((2, 3), (0, 3)), ((3,), (0,))]  # fmt: skip
    calls = {**OPS, "copy_": lambda x, y: x.copy_(y)}
    for (shape, other), wanted in [(p, True) for p in fits] + [(p, False) for p in fits_not]:
        for name, op in calls.items():
            x = dc.random_pair(dd, rng, shape) if 0 not in shape else (dd.zeros(shape), torch.zeros(shape))
            y = dc.random_pair(dd, rng, other) if 0 not in other else (dd.zeros(other), torch.zeros(other))
            what = f"x.{name}(y) with x of shape {shape} and y of shape {other}"
            ran = inplace(dd, what, lambda k, x=x, y=y, op=op: op(x[k], y[k]), x, x, SHAPE)
            check.that(ran is wanted, f"the test is wrong about {what}")


@case("+=, -=, *=, /= keep the tensor: the same object, seen through every view", public=True)
def augmented(ctx):
    dd = ctx.solution
    rng = random.Random(ctx.seed)
    for symbol, op in [("+=", operator.iadd), ("-=", operator.isub), ("*=", operator.imul), ("/=", operator.itruediv)]:
        for other_shape in [(3, 4), (4,), None]:
            x, root = view_pair(dd, rng, "float32")
            row = (x[0][1], x[1][1])
            y = (2.5, 2.5) if other_shape is None else dc.random_pair(dd, rng, other_shape)
            what = f"`x {symbol} y` with x = {text(x[1])} and y = {text(y[1])}"
            result = op(x[0], y[0])
            op(x[1], y[1])
            check.that(
                result is x[0],
                f"{what}: expected the name x to stay bound to the same tensor, got "
                f"{'a new tensor' if isinstance(result, dd.Tensor) else repr(result)}; {IADD}",
            )
            for d, t, name in [(root[0], root[1], "the base"), (row[0], row[1], "the view x[1], made before")]:
                dc.check(d, t, f"{what} (comparing {name})", dd=dd, exact=True, rule=IADD)
                check.that(d._version == 1, f"`_version` of {name} after {what}: expected 1, got {d._version}; {VERSION}")
    i = dc.pair(dd, [1, 2, 3], "int64")
    for symbol, op in [("+=", operator.iadd), ("/=", operator.itruediv)]:
        what = f"`x {symbol} 1.5` with an int64 tensor x"
        dc.check_raises(lambda op=op: op(i[0], 1.5), lambda op=op: op(i[1], 1.5), what, CAST)
    dc.check(i[0], i[1], "an int64 tensor after two refused augmented assignments", exact=True, rule=REFUSED)


@case("fill_, zero_, and copy_: every dtype, the cast, broadcasting, the version", public=True)
def fill_and_copy(ctx):
    dd = ctx.solution
    rng = random.Random(ctx.seed)
    for dtype in NAMES:
        x, root = view_pair(dd, rng, dtype)
        column = (x[0][:, 2], x[1][:, 2])
        for value in (2.7, -3, True, 0, -0.5):
            inplace(dd, f"x.fill_({value!r}) with x = {text(x[1])}", lambda k, x=x, v=value: x[k].fill_(v), x, root, FILL, views=[column])
        inplace(dd, f"x.zero_() with x = {text(x[1])}", lambda k, x=x: x[k].zero_(), x, root, FILL, views=[column])
        for kind in NAMES:
            scalar = dc.pair(dd, 3, kind) if kind != "float32" else dc.pair(dd, 2.7, kind)
            what = f"x.fill_(value) with x = {text(x[1])} and value = {text(scalar[1])}"
            inplace(dd, what, lambda k, x=x, s=scalar: x[k].fill_(s[k]), x, root, FILL)
        inside = (x[0][1, 2], x[1][1, 2])
        inplace(dd, f"x.fill_(x[1, 2]) with x = {text(x[1])}", lambda k, x=x, inside=inside: x[k].fill_(inside[k]), x, root, FILL)
        for shape in [(1,), (4,), (1, 1)]:
            bad = dc.random_pair(dd, rng, shape, dtype)
            what = f"x.fill_(value) with a value tensor of shape {shape}"
            ran = inplace(dd, what, lambda k, x=x, b=bad: x[k].fill_(b[k]), x, root, FILL)
            check.that(not ran, f"the test is wrong about {what}")
        for kind in NAMES:
            for shape in [(3, 4), (4,), (3, 1), (1,), ()]:
                x, root = view_pair(dd, rng, dtype)
                src = dc.strided_pair(dd, rng, shape, kind)
                what = f"x.copy_(src) with x = {text(x[1])} and src = {text(src[1])}"
                inplace(dd, what, lambda k, x=x, s=src: x[k].copy_(s[k]), x, root, COPY, views=[(x[0][2], x[1][2])])
    # A tensor with no elements, a 0-d tensor, and one element with axes.
    for shape in [(0, 3), (2, 0), (), (1,), (1, 1)]:
        x = dc.random_pair(dd, rng, shape) if 0 not in shape else (dd.zeros(shape), torch.zeros(shape))
        inplace(dd, f"x.fill_(4) with x of shape {shape}", lambda k, x=x: x[k].fill_(4), x, x, FILL)
        src = dc.random_pair(dd, rng, shape[-1:], "int64") if 0 not in shape[-1:] else (dd.zeros(0), torch.zeros(0))
        inplace(dd, f"x.copy_(src) with x of shape {shape} and src of shape {shape[-1:]}", lambda k, x=x, s=src: x[k].copy_(s[k]), x, x, COPY)


def random_index(rng, shape):
    """A basic index for `shape`: integers, slices with steps, and sometimes `...` or None."""
    items = []
    for size in shape:
        kind = rng.random()
        if kind < 0.3:
            items.append(rng.randrange(-size, size))
        elif kind < 0.8:
            start = rng.randrange(0, size)
            items.append(slice(start, rng.randint(start, size), rng.choice([1, 1, 2])))
        else:
            items.append(slice(None))
    cut = rng.randint(0, len(items))
    kind = rng.random()
    if kind < 0.3:
        return (*items[:cut], Ellipsis)
    if kind < 0.4:
        return (*items[:cut], None, *items[cut:])
    return tuple(items) if rng.random() < 0.8 or not items else items[0]


@case("x[index] = value: tensors and numbers into slices, through views, with broadcasting", public=True)
def assignment(ctx):
    dd = ctx.solution
    rng = random.Random(ctx.seed)
    full = slice(None)
    for dtype in NAMES:
        for index, value_shape in [
            (0, (4,)), (0, ()), ((full, 1), (3,)), ((full, 1), (1,)), ((slice(1, None), slice(None, None, 2)), (2, 2)),
            ((slice(1, None), slice(None, None, 2)), (2,)), ((slice(1, None), slice(None, None, 2)), (2, 1)),
            ((0, 1), ()), ((0, 1), None), (full, (3, 4)), (full, None), (Ellipsis, (4,)), ((Ellipsis, 0), None),
            ((None, 1), (1, 4)), ((slice(0, 0),), (4,)), ((slice(0, 0),), None), ((2, slice(1, 3)), None),
            ((full, slice(3, None)), (3, 1)), (-1, None),
        ]:  # fmt: skip
            x, root = view_pair(dd, rng, dtype)
            if value_shape is None:
                value = (rng.choice([2.7, -3, True, 0]),) * 2
            else:
                value = dc.strided_pair(dd, rng, value_shape, rng.choice(NAMES))
            what = f"`x[{show(index)}] = value` with x = {text(x[1])} and value = {text(value[1])}"
            ran = inplace(dd, what, lambda k, x=x, i=index, v=value: store(x[k], i, v[k]), x, root, ASSIGN, returns_self=False,
                          views=[(x[0][:, 1], x[1][:, 1])])  # fmt: skip
            check.that(ran, f"the test is wrong about {what}")
            check.that(
                root[0]._version == 1,
                f"`_version` after one assignment, {what}: expected 1, got {root[0]._version}; {VERSION}",
            )
    # What assignment refuses: a value that does not broadcast to the view, a bad index.
    x = dc.random_pair(dd, rng, (3, 4))
    for index, shape in [(0, (3,)), ((full, 1), (4,)), (full, (4, 3)), ((0, 1), (2,)), (5, (4,)), ((0, 0, 0), ())]:
        value = dc.random_pair(dd, rng, shape)
        what = f"`x[{show(index)}] = value` with x of shape (3, 4) and value of shape {shape}"
        ran = inplace(dd, what, lambda k, i=index, v=value: store(x[k], i, v[k]), x, x, ASSIGN, returns_self=False)
        check.that(not ran, f"the test is wrong about {what}")
    # Leading axes of size 1 are dropped from the value, and what is left is expanded to the view.
    for index, shape, wanted in [
        (0, (1, 4), True), ((0, 1), (1,), True), ((0, 1), (1, 1), True), ((full, 1), (1, 1, 3), True),
        (0, (1, 1, 4), True), (0, (1, 1), True), (full, (1, 4), True), (full, (1, 3, 1), True),
        (full, (1,), True), (slice(0, 1), (4,), True), ((full, slice(0, 1)), (1, 1, 1), True),
        (0, (1, 3), False), (0, (2, 4), False), (0, (4, 1), False), ((0, 1), (1, 2), False),
        (full, (1, 4, 1), False),
    ]:  # fmt: skip
        for dtype in ("float32", "int64"):
            x = dc.random_pair(dd, rng, (3, 4))
            value = dc.random_pair(dd, rng, shape, dtype)
            what = f"`x[{show(index)}] = value` with x of shape (3, 4) and value of shape {shape}"
            ran = inplace(dd, what, lambda k, x=x, i=index, v=value: store(x[k], i, v[k]), x, x, COPY_TO, returns_self=False)
            check.that(ran is wanted, f"the test is wrong about {what}")
    # _copy_to called directly, as __setitem__ calls it.
    x = dc.random_pair(dd, rng, (3, 4))
    for shape in [(3, 4), (4,), (1, 1, 4), (3, 1), (), (1,)]:
        value = dc.random_pair(dd, rng, shape)
        before = x[0]._version
        dd._copy_to(x[0], value[0])
        x[1][:] = value[1]
        dc.check(x[0], x[1], f"_copy_to(x, value) with x of shape (3, 4) and value of shape {shape}", exact=True, rule=COPY_TO)
        check.that(x[0]._version == before + 1, f"`_version` after _copy_to(x, value): expected {before + 1}, got {x[0]._version}; {VERSION}")


@case("an index with a list or a tensor: NotImplementedError until Writing with Index Tensors", public=True)
def later_paths(ctx):
    dd = ctx.solution
    for name, index, t_index in [
        ("[0, 2]", [0, 2], [0, 2]),
        ("dd.tensor([2, 0])", dd.tensor([2, 0]), torch.tensor([2, 0])),
        ("(slice(None), [1, 3])", (slice(None), [1, 3]), (slice(None), [1, 3])),
        ("dd.tensor([True, False, True])", dd.tensor([True, False, True]), torch.tensor([True, False, True])),
    ]:
        for value in (1.5, None):
            x = (dd.arange(12.0).view(3, 4), torch.arange(12.0).view(3, 4))
            v = (value, value) if value is not None else dc.pair(dd, 9.0)
            what = f"`x[{name}] = {'1.5' if value is not None else 'dd.tensor(9.0)'}` with x = dd.arange(12.0).view(3, 4)"
            before = repr(x[0].tolist()), x[0]._version
            try:
                store(x[0], index, v[0])
            except NotImplementedError:
                after = repr(x[0].tolist()), x[0]._version
                check.that(after == before, f"x after {what}, which raises: expected x and `_version` unchanged; {LATER}")
                continue
            except Exception as error:  # noqa: BLE001
                check.that(False, f"{what}: expected NotImplementedError (or, in a later lesson, PyTorch's result), got {type(error).__name__}: {error}; {LATER}")
            try:
                store(x[1], t_index, v[1])
            except Exception as error:  # noqa: BLE001
                check.that(False, f"{what}: expected NotImplementedError or {type(error).__name__} as in PyTorch, got a result; {LATER}")
            dc.check(x[0], x[1], what, exact=True, rule=LATER)


@case("overlap: what add_, copy_, and assignment refuse, and what fill_ allows", public=True)
def overlaps(ctx):
    dd = ctx.solution

    def fresh():
        x = (dd.arange(12.0).view(3, 4) + 1, torch.arange(12.0).view(3, 4) + 1)
        y = (dd.tensor([10.0, 20.0, 30.0, 40.0]), torch.tensor([10.0, 20.0, 30.0, 40.0]))
        return x, y

    names = "with x = dd.arange(12.0).view(3, 4) + 1 and y = dd.tensor([10.0, 20.0, 30.0, 40.0])"
    # A destination whose elements share cells.
    writes = [
        ("e.add_(1)", lambda e, y: e.add_(1), False),
        ("e.sub_(y)", lambda e, y: e.sub_(y), False),
        ("e.mul_(y)", lambda e, y: e.mul_(y), False),
        ("e.div_(2)", lambda e, y: e.div_(2), False),
        ("e.copy_(y)", lambda e, y: e.copy_(y), False),
        ("`e[:] = y`", lambda e, y: store(e, slice(None), y), False),
        ("`e[:, 1:] = y[1:]`", lambda e, y: store(e, (slice(None), slice(1, None)), y[1:]), False),
        ("e.fill_(5)", lambda e, y: e.fill_(5), True),
        ("e.zero_()", lambda e, y: e.zero_(), True),
        ("`e[0] = 5.0`", lambda e, y: store(e, 0, 5.0), True),
        ("`e[0, 2] = 5.0`", lambda e, y: store(e, (0, 2), 5.0), True),
        ("`e[0, 2] = y[0]`", lambda e, y: store(e, (0, 2), y[0]), True),
        # A 0-d tensor fills, and fill_ with a tensor is a copy_ in PyTorch: it checks.
        ("e.fill_(y[0])", lambda e, y: e.fill_(y[0]), False),
        ("`e[:] = y[0]`", lambda e, y: store(e, slice(None), y[0]), False),
        ("`e[...] = y[1]`", lambda e, y: store(e, Ellipsis, y[1]), False),
    ]
    layouts = [
        ("x[1].expand(2, 4)", lambda t: t[1].expand(2, 4), True),
        ("x[:, 2:3].expand(3, 4)", lambda t: t[:, 2:3].expand(3, 4), True),
        # An axis of size 1 shares nothing, whatever its stride: every write is allowed.
        ("x[1:2].expand(1, 4)", lambda t: t[1:2].expand(1, 4), False),
        ("x[1].unsqueeze(0)", lambda t: t[1].unsqueeze(0), False),
    ]
    for expanded, pick, shares in layouts:
        for name, call, allowed in writes:
            x, y = fresh()
            e = (pick(x[0]), pick(x[1]))
            what = f"{name} with e = {expanded}, strides {tuple(e[1].stride())} ({names})"
            ran = inplace(dd, what, lambda k, e=e, y=y, call=call: call(e[k], y[k]), e, x, INTERNAL,
                          returns_self=not name.startswith("`"))  # fmt: skip
            check.that(ran is (allowed or not shares), f"the test is wrong about {what}")
    # A tensor with no elements shares nothing, whatever its strides are: every write is allowed.
    for name, call in [
        ("e.add_(1)", lambda e, y: e.add_(1)),
        ("e.mul_(y)", lambda e, y: e.mul_(y)),
        ("e.copy_(y)", lambda e, y: e.copy_(y)),
        ("`e[:] = y`", lambda e, y: store(e, slice(None), y)),
        ("e.fill_(y[0])", lambda e, y: e.fill_(y[0])),
        ("e.zero_()", lambda e, y: e.zero_()),
    ]:
        x, y = fresh()
        e = (x[0][:1].expand(0, 4), x[1][:1].expand(0, 4))
        what = f"{name} with e = x[:1].expand(0, 4), strides (0, 1) and no elements ({names})"
        ran = inplace(dd, what, lambda k, e=e, y=y, call=call: call(e[k], y[k]), e, x, INTERNAL,
                      returns_self=not name.startswith("`"))  # fmt: skip
        check.that(ran, f"the test is wrong about {what}")
    # Overlapping windows are too hard to decide and are let through. What add_ leaves in
    # the shared cells depends on the order of the loop, so only fill_ is compared.
    for name, call, compare in [
        ("w.add_(1)", lambda w: w.add_(1), False),
        ("w.mul_(2)", lambda w: w.mul_(2), False),
        ("w.fill_(5)", lambda w: w.fill_(5), True),
    ]:
        x, _ = fresh()
        w = (x[0][1].unfold(0, 2, 1), x[1][1].unfold(0, 2, 1))
        what = f"{name} with w = x[1].unfold(0, 2, 1), strides (1, 1) ({names})"
        ran = inplace(dd, what, lambda k, w=w, call=call: call(w[k]), w, x, INTERNAL, values=compare)
        check.that(ran, f"the test is wrong about {what}")
    # An operand that shares cells with the destination.
    v6 = "with v = dd.arange(6.0) + 1"
    for name, call, wanted, compare in [
        ("v[1:].add_(v[:-1])", lambda v: v[1:].add_(v[:-1]), False, True),
        ("v[:-1].mul_(v[1:])", lambda v: v[:-1].mul_(v[1:]), False, True),
        ("v[1:].copy_(v[:-1])", lambda v: v[1:].copy_(v[:-1]), False, True),
        ("`v[1:] = v[:-1]`", lambda v: store(v, slice(1, None), v[:-1]), False, True),
        ("v.add_(v[2])", lambda v: v.add_(v[2]), False, True),
        # copy_ checks the source as it was passed: a 0-d view of v is a block inside v.
        ("v.copy_(v[2])", lambda v: v.copy_(v[2]), False, True),
        ("v[2:].copy_(v[3])", lambda v: v[2:].copy_(v[3]), False, True),
        ("v[2:].copy_(v[:1])", lambda v: v[2:].copy_(v[:1]), True, True),
        ("v.sub_(v)", lambda v: v.sub_(v), True, True),
        ("v.add_(v[:])", lambda v: v.add_(v[:]), True, True),
        ("v.copy_(v[:])", lambda v: v.copy_(v[:]), True, True),
        ("v[:3].add_(v[3:])", lambda v: v[:3].add_(v[3:]), True, True),
        ("v[::2].mul_(v[1::2])", lambda v: v[::2].mul_(v[1::2]), True, True),
        ("`v[::2] = v[1::2]`", lambda v: store(v, slice(None, None, 2), v[1::2]), True, True),
        ("v[2:4].add_(v[4:6])", lambda v: v[2:4].add_(v[4:6]), True, True),
        ("v[2:].add_(v[:1].expand(4))", lambda v: v[2:].add_(v[:1].expand(4)), True, True),
        # Let through as too hard although cells are shared: the values depend on the loop order.
        ("v.add_(v[:1].expand(6))", lambda v: v.add_(v[:1].expand(6)), True, False),
        ("v[2::2].add_(v[:-2:2])", lambda v: v[2::2].add_(v[:-2:2]), True, False),
    ]:
        v = (dd.arange(6.0) + 1, torch.arange(6.0) + 1)
        ran = inplace(dd, f"{name} {v6}", lambda k, call=call, v=v: call(v[k]), v, v, PARTIAL, returns_self=False, values=compare)
        check.that(ran is wanted, f"the test is wrong about {name}")
    # Assignment expands the value before copy_ checks it, and a stretched view is too hard
    # to decide: what copy_ refuses, assignment lets through.
    x34 = "with x = dd.arange(12.0).view(3, 4) + 1 and v = dd.arange(6.0) + 1"
    for name, call, wanted in [
        ("`x[:] = x[0]`", lambda x, v: store(x, slice(None), x[0]), True),
        ("x.copy_(x[0])", lambda x, v: x.copy_(x[0]), False),
        ("`x[0:1] = x[0]`", lambda x, v: store(x, slice(0, 1), x[0]), True),
        ("x[0:1].copy_(x[0])", lambda x, v: x[0:1].copy_(x[0]), False),
        ("`x[1:] = x[0]`", lambda x, v: store(x, slice(1, None), x[0]), True),
        ("`x[:] = x[1]`", lambda x, v: store(x, slice(None), x[1]), True),
        ("`x[:, 1:] = x[:, :1]`", lambda x, v: store(x, (slice(None), slice(1, None)), x[:, :1]), True),
        ("`x[0] = x[:1]`", lambda x, v: store(x, 0, x[:1]), True),
        ("x[0].copy_(x[:1])", lambda x, v: x[0].copy_(x[:1]), False),
        ("`v[:] = v[2]`", lambda x, v: store(v, slice(None), v[2]), True),
        ("`x[:] = x[1, 2]`", lambda x, v: store(x, slice(None), x[1, 2]), True),
        ("`x[:] = x`", lambda x, v: store(x, slice(None), x), True),
        # Equal shapes: nothing is expanded, and copy_ refuses as usual.
        ("`x[1:] = x[:-1]`", lambda x, v: store(x, slice(1, None), x[:-1]), False),
        ("`v[1:] = v[:-1]`", lambda x, v: store(v, slice(1, None), v[:-1]), False),
    ]:
        x = (dd.arange(12.0).view(3, 4) + 1, torch.arange(12.0).view(3, 4) + 1)
        v = (dd.arange(6.0) + 1, torch.arange(6.0) + 1)
        target = v if "v[" in name else x
        ran = inplace(dd, f"{name} {x34}", lambda k, call=call, x=x, v=v: call(x[k], v[k]), target, target, COPY_TO if name.startswith("`") else PARTIAL, returns_self=False)
        check.that(ran is wanted, f"the test is wrong about {name}")
    m = "with m = dd.arange(9.0).view(3, 3)"
    for name, call, wanted in [
        ("m.add_(m.mT)", lambda t: t.add_(t.mT), False),
        ("m.copy_(m.mT)", lambda t: t.copy_(t.mT), False),
        ("`m[:] = m.mT`", lambda t: store(t, slice(None), t.mT), False),
        ("m.mT.mul_(m.mT)", lambda t: t.mT.mul_(t.mT), True),
        ("m[0].add_(m[1])", lambda t: t[0].add_(t[1]), True),
        ("m[0].add_(m[:, 0])", lambda t: t[0].add_(t[:, 0]), None),
        ("m[1:].sub_(m[:2])", lambda t: t[1:].sub_(t[:2]), False),
    ]:
        t = (dd.arange(9.0).view(3, 3), torch.arange(9.0).view(3, 3))
        root = (t[0]._base, t[1]._base)
        ran = inplace(dd, f"{name} {m}", lambda k, call=call, t=t: call(t[k]), t, root, PARTIAL, returns_self=False, values=wanted is not None)
        check.that(wanted is None or ran is wanted, f"the test is wrong about {name}")


@case("on a device that counts calls: one kernel call per operation and no result allocated")
def kernel_calls(ctx):
    dd = ctx.solution
    device = dc.counting_device(dd)
    x = dc.pair(dd, dc.nest([float(v) for v in range(1, 13)], (3, 4)), "float32", device)
    y = dc.pair(dd, [10.0, 20.0, 30.0, 40.0], "float32", device)
    i = dc.pair(dd, [1, 2, 3, 4], "int64", device)
    wide = dc.pair(dd, [0.5, 0.25, 2.0, 4.0], "float64", device)
    scalar = dc.pair(dd, 3.0, "float32", device)
    part = (x[0][1:, ::2], x[1][1:, ::2])
    # (what, the call, kernel calls, buffers made: the 0-d tensor of a number, or a cast operand)
    for what, call, expected, buffers in [
        ("x.add_(2.5)", lambda k: x[k].add_(2.5), {"binary": 1}, 1),
        ("x.mul_(y) (both float32)", lambda k: x[k].mul_(y[k]), {"binary": 1}, 0),
        ("x.sub_(i) (int64 into float32)", lambda k: x[k].sub_(i[k]), {"copy": 1, "binary": 1}, 1),
        ("x.div_(wide) (float64 into float32: computed in float64 and cast back)", lambda k: x[k].div_(wide[k]), {"copy": 2, "binary": 1}, 2),
        ("x[1:, ::2].add_(x[0, :2])", lambda k: part[k].add_(x[k][0, :2]), {"binary": 1}, 0),
        ("`x += y`", lambda k: x[k].__iadd__(y[k]), {"binary": 1}, 0),
        ("x.fill_(7)", lambda k: x[k].fill_(7), {"fill": 1}, 0),
        ("x[1:, ::2].zero_()", lambda k: part[k].zero_(), {"fill": 1}, 0),
        ("x.fill_(a 0-d tensor)", lambda k: x[k].fill_(scalar[k]), {"fill": 1, "read": 1}, 0),
        ("x.copy_(y)", lambda k: x[k].copy_(y[k]), {"copy": 1}, 0),
        ("x.copy_(i) (int64 into float32)", lambda k: x[k].copy_(i[k]), {"copy": 1}, 0),
        ("`x[1:] = y`", lambda k: store(x[k], slice(1, None), y[k]), {"copy": 1}, 0),
        ("`x[:] = x[0]`", lambda k: store(x[k], slice(None), x[k][0]), {"copy": 1}, 0),
        ("`x[1] = scalar` (a 0-d tensor fills)", lambda k: store(x[k], 1, scalar[k]), {"fill": 1, "read": 1}, 0),
        ("`x[:, 1] = 2.0`", lambda k: store(x[k], (slice(None), 1), 2.0), {"fill": 1}, 0),
        ("`x[0, 1] = 2.0`", lambda k: store(x[k], (0, 1), 2.0), {"write": 1}, 0),
    ]:
        device.reset()
        call(0)
        dc.check_calls(device, expected, what, COST)
        made = device.calls["allocate"] + device.calls["upload"]
        check.that(
            made <= buffers,
            f"buffers made during {what}: expected at most {buffers}, got {made}; {COST}",
            f"{what}\n  all calls  {dict(device.calls)}\n",
        )
        call(1)
        dc.check(x[0], x[1], f"{what} on the counting device", exact=True, rule=PATH)


@case("in-place operations on a device with opaque buffers")
def devices(ctx):
    dd = ctx.solution
    device = dc.opaque_device(dd)
    rng = random.Random(ctx.seed)
    for dtype, other in [("float32", "int64"), ("float64", "float32"), ("int64", "bool"), ("bool", "bool")]:
        x, root = view_pair(dd, rng, dtype, device)
        y = dc.strided_pair(dd, rng, (4,), other, device)
        for name, call in [
            ("x.add_(y)", lambda k, x=x, y=y: x[k].add_(y[k])),
            ("x.mul_(2)", lambda k, x=x: x[k].mul_(2)),
            ("x.copy_(y)", lambda k, x=x, y=y: x[k].copy_(y[k])),
            ("x.fill_(1)", lambda k, x=x: x[k].fill_(1)),
            ("x.zero_()", lambda k, x=x: x[k].zero_()),
        ]:
            inplace(dd, f"{name} with x = {text(x[1])} and y = {text(y[1])}, on the opaque device", call, x, root)
        inplace(dd, "`x[1:, 1] = y[:2]` on the opaque device", lambda k, x=x, y=y: store(x[k], (slice(1, None), 1), y[k][:2]), x, root, ASSIGN, returns_self=False)
        inplace(dd, "`x[0] = 3` on the opaque device", lambda k, x=x: store(x[k], 0, 3), x, root, ASSIGN, returns_self=False)
        elsewhere = dc.random_pair(dd, rng, (4,), dtype)
        expect(RuntimeError, lambda x=x, e=elsewhere: x[0].add_(e[0]), "x.add_(y) with x on the opaque device and y on the python device", "tensors on two devices raise RuntimeError")
        expect(RuntimeError, lambda x=x, e=elsewhere: x[0].copy_(e[0]), "x.copy_(y) with x on the opaque device and y on the python device", "tensors on two devices raise RuntimeError")
        check.that(root[0]._version == root[1]._version, f"`_version` after two refused operations: expected {root[1]._version}, got {root[0]._version}; {VERSION}")


@case("seeded random assignments and in-place operations between views of one storage")
def random_cases(ctx):
    dd = ctx.solution
    rng = random.Random(ctx.seed)
    shapes = [(4,), (1,), (3, 5), (1, 5), (3, 1), (2, 3, 4), (1, 3, 4), (2, 1, 4), (2, 3, 1)]
    for _ in range(120):
        dtype = rng.choice(NAMES)
        root = dc.random_pair(dd, rng, rng.choice(shapes), dtype)
        index = random_index(rng, root[1].shape)
        target = root[1][index]
        if rng.random() < 0.3:
            value = (rng.choice([2, 1.5, True, -4]),) * 2
        else:
            shape = tuple(target.shape[rng.randint(0, target.dim()) :])
            shape = tuple(1 if rng.random() < 0.2 else n for n in shape)
            if rng.random() < 0.25:
                shape = (1,) * rng.randint(1, 2) + shape  # leading axes of size 1 are dropped
            value = dc.random_pair(dd, rng, shape, rng.choice(NAMES))
        what = f"`x[{show(index)}] = value` with x = {text(root[1])} and value = {text(value[1])}"
        ran = inplace(dd, what, lambda k, i=index, v=value, root=root: store(root[k], i, v[k]), root, root, ASSIGN, returns_self=False)
        check.that(ran, f"the test is wrong about {what}")
    refused = 0
    for _ in range(120):
        root = dc.random_pair(dd, rng, (6, 6))
        views = []
        for _ in range(2):
            if rng.random() < 0.6:  # a dense block of nine cells
                k = rng.randint(0, 27)
                d, t = root[0].view(36)[k : k + 9].view(3, 3), root[1].view(36)[k : k + 9].view(3, 3)
            else:  # a 3 by 3 window of the tensor, or every other row: not dense
                i, j = rng.randint(0, 3), rng.randint(0, 3)
                index = (slice(i, i + 3), slice(j, j + 3))
                if rng.random() < 0.4:
                    index = (slice(i % 2, i % 2 + 6, 2), slice(j, j + 3))
                d, t = root[0][index], root[1][index]
            views.append((d.mT, t.mT) if rng.random() < 0.3 else (d, t))
        a, b = views
        if rng.random() < 0.2:
            a, b = root, (root[0].mT, root[1].mT)
        name = rng.choice(["add_", "mul_", "copy_"])
        op = OPS.get(name, lambda x, y: x.copy_(y))
        same = a[1].stride() == b[1].stride() and a[1].storage_offset() == b[1].storage_offset()
        compare = same or cells(a[1]).isdisjoint(cells(b[1]))
        what = (
            f"dst.{name}(src) for two views of one 6 by 6 tensor: dst {text(a[1])}, src {text(b[1])}"
        )
        ran = inplace(dd, what, lambda k, a=a, b=b, op=op: op(a[k], b[k]), a, root, PARTIAL, values=compare)
        refused += not ran
    check.that(20 < refused < 100, f"the test is wrong: {refused} of 120 random pairs were refused")


REFUSED = (
    "fill_ calls the given _check_number(value, self.dtype) for a number: a nan, an "
    "infinity, or a float out of range into int64 and a finite float beyond float32 into "
    "float32 raise RuntimeError, as in PyTorch, and the tensor and its version stay as they were"
)


@case("fill_ and x[index] = number with a number that PyTorch refuses to store")
def refused_numbers(ctx):
    dd = ctx.solution
    nan, inf = float("nan"), float("inf")
    for dtype, values in [("int64", [nan, inf, -inf, 1e30]), ("float32", [1e40, -1e39]), ("bool", ["a"])]:
        for value in values:
            for label, op in [
                ("x.fill_({!r})", lambda x, v: x.fill_(v)),
                ("x[0] = {!r}", lambda x, v: x.__setitem__(0, v)),
                ("x[:, 1:] = {!r}", lambda x, v: x.__setitem__((slice(None), slice(1, None)), v)),
                ("x[1, 2] = {!r}", lambda x, v: x.__setitem__((1, 2), v)),
            ]:
                d, t = dc.pair(dd, [[1, 0, 1], [0, 1, 1]], dtype)
                before = d.tolist()
                what = f"{label.format(value)} with x of dtype {dtype}"
                dc.check_raises(lambda: op(d, value), lambda: op(t, value), what, REFUSED)  # noqa: B023
                check.that(
                    d.tolist() == before and d._storage._version == 0,
                    f"x after the refused {what}: expected the same values and `_version` 0; {REFUSED}",
                )
    for dtype, values in [("int64", [2.7, True]), ("float32", [nan, inf, 3.0e38]), ("bool", [nan, 0.0])]:
        for value in values:
            d, t = dc.pair(dd, [[1, 0, 1], [0, 1, 1]], dtype)
            d.fill_(value)
            t.fill_(value)
            dc.check(d, t, f"x after x.fill_({value!r}) with x of dtype {dtype}", dd=dd, exact=True, rule=REFUSED)
    # The element of a 0-d tensor that int64 cannot hold: PyTorch stores an unspecified integer, dyad raises.
    unspecified = "fill_ with a 0-d tensor whose element int64 cannot hold raises RuntimeError in dyad, where PyTorch stores an unspecified integer"
    for value in (nan, inf):
        d = dd.tensor([1, 2, 3])
        what = f"x.fill_(dd.tensor({value!r})) with an int64 x"
        try:
            d.fill_(dd.tensor(value))
        except NotImplementedError:
            raise
        except RuntimeError:
            pass
        except Exception as error:  # noqa: BLE001
            check.that(False, f"{what}: expected RuntimeError, got {type(error).__name__}: {error}; {unspecified}")
        else:
            check.that(False, f"{what}: expected RuntimeError, got {d.tolist()}; {unspecified}")
        check.that(d.tolist() == [1, 2, 3] and d._storage._version == 0, f"x after the refused {what}: expected x unchanged; {unspecified}")

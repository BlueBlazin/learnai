"""Tests for dyad-comparisons, a lesson of the chain `dyad` (the computing group).

Comparisons, the logical operations, and `&`, `|`, `^`, `~` are run on the same operands
in dyad and in PyTorch and compared on shape, dtype, and values. Every result is bool or
int64, so every comparison is exact. A result must own a contiguous storage of exactly
its elements on the device of the operands. Errors are compared with PyTorch's too: the
RuntimeError of `&`, `|`, `^` with a float operand (PyTorch's is a NotImplementedError,
which is one), the TypeError of `~` on floats, and the TypeError of `logical_and`,
`logical_or`, and `logical_xor` for an argument that is not a tensor.

Which case is written for which mutant:
    comparison_casts_to_bool, logical_is_bitwise           worked_example
    comparison_returns_numbers                             worked_example, comparisons
    lt_is_le                                               worked_example, comparisons
    logical_not_keeps_dtype                                logical
    and_is_logical_on_integers, mask_dtype_from_left_only  worked_example, mask_operators
    mask_refuses_python_numbers                            worked_example, mask_operators
    mask_bitwise_on_bools                                  worked_example, mask_operators
    mask_takes_floats                                      worked_example, mask_operators
    logical_and_takes_numbers                              worked_example, logical
    eq_raises_on_other_types                               other_types
    logical_not_by_comparison                              kernel_calls
"""

import itertools
import random

import torch

from learnai.judge import case, check
from learnai.kit import dyadcheck as dc

NAMES = ("float32", "float64", "int64", "bool")

COMPARE = (
    "a comparison casts its operands to result_type(a, b), as arithmetic does, and "
    "allocates its result as bool"
)
LOGICAL = (
    "a logical operation casts both operands to bool first (anything nonzero is True, nan "
    "included) and its result is bool"
)
NOT = "logical_not() casts the tensor to bool and runs the unary kernel operation logical_not"
MASK = (
    "&, |, ^, and ~ follow result_type of their operands: bool runs the logical operation, "
    "int64 runs the bitwise kernel operation that _BITWISE names, and a float raises"
)
TENSOR_ONLY = (
    "logical_and, logical_or, and logical_xor take a tensor: a Python number or any other "
    "argument raises TypeError, as in PyTorch"
)
OTHER = (
    "== and != return NotImplemented for an operand that is not a tensor or a number, so "
    "Python answers False and True; an ordering comparison then raises TypeError"
)
FRESH = (
    "a comparison returns a new contiguous bool tensor that owns a storage of exactly its "
    "elements, on the device of its operands"
)
COST = (
    "an operation is one binary or unary kernel call plus one copy for each tensor that is "
    "cast: to result_type for a comparison and for &, |, ^, to bool for a logical operation"
)

# name -> (how a learner writes it, the operation)
COMPARISONS = {
    "eq": ("x == y", lambda a, b: a == b),
    "ne": ("x != y", lambda a, b: a != b),
    "lt": ("x < y", lambda a, b: a < b),
    "le": ("x <= y", lambda a, b: a <= b),
    "gt": ("x > y", lambda a, b: a > b),
    "ge": ("x >= y", lambda a, b: a >= b),
}
LOGICALS = {
    "logical_and": ("x.logical_and(y)", lambda a, b: a.logical_and(b)),
    "logical_or": ("x.logical_or(y)", lambda a, b: a.logical_or(b)),
    "logical_xor": ("x.logical_xor(y)", lambda a, b: a.logical_xor(b)),
}
MASKS = {
    "and": ("x & y", lambda a, b: a & b),
    "or": ("x | y", lambda a, b: a | b),
    "xor": ("x ^ y", lambda a, b: a ^ b),
}
BROADCASTS = [
    ((3, 4), (3, 4)),
    ((2, 3, 4), (4,)),
    ((3, 1), (1, 4)),
    ((2, 1, 4), (3, 1)),
    ((), (3,)),
    ((1,), (2, 3, 1)),
    ((), ()),
    ((0, 3), (1,)),
]
EDGES = [0.0, -0.0, 1.0, -1.0, 0.5, float("inf"), float("-inf"), float("nan")]


def text(x):
    """An operand as a message names it."""
    if isinstance(x, torch.Tensor):
        name = str(x.dtype).removeprefix("torch.")
        if x.dim() == 0:
            return f"a 0-d {name} tensor"
        return f"({name}, shape {tuple(x.shape)}, strides {tuple(x.stride())}, offset {x.storage_offset()})"
    return f"the Python {type(x).__name__} {x!r}"


def check_result(dd, got, want, what, rule, sources=()):
    dc.check(got, want, what, dd=dd, exact=True, rule=rule)
    dc.check_fresh(got, what, FRESH)
    for source in sources:
        if isinstance(source, dd.Tensor):
            check.that(
                got._storage is not source._storage,
                f"shared storage after {what}: expected a new storage, got the storage of an operand; {FRESH}",
            )
            home = source._storage.device
            check.that(
                got._storage.device is home,
                f"device after {what}: expected the device of the operands ({home.name}), got "
                f"{got._storage.device.name}; {FRESH}",
            )


def run(dd, entry, x, y, rule, what=None):
    """One two-operand operation on (dyad, torch) pairs. Both may refuse."""
    expr, op = entry
    what = what or f"{expr} with x = {text(x[1])} and y = {text(y[1])}"
    result = dc.both(lambda: op(x[0], y[0]), lambda: op(x[1], y[1]), what, rule)
    if result is not None:
        check_result(dd, *result, what, rule, sources=(x[0], y[0]))
    return result


def run_one(dd, expr, op, x, rule, what=None):
    what = what or f"{expr} with x = {text(x[1])}"
    result = dc.both(lambda: op(x[0]), lambda: op(x[1]), what, rule)
    if result is not None:
        check_result(dd, *result, what, rule, sources=(x[0],))
    return result


def layouts(dd, rng, shape, dtype, device=None):
    """The same shape twice: contiguous, and a permuted, stepped view with an offset."""
    return [dc.random_pair(dd, rng, shape, dtype, device), dc.strided_pair(dd, rng, shape, dtype, device)]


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


def answer(call, expected, what, rule):
    """`call` returns exactly the Python value `expected`."""
    try:
        got = call()
    except NotImplementedError:
        raise
    except Exception as error:  # noqa: BLE001
        check.that(False, f"{what}: expected {expected!r}, got {type(error).__name__}: {error}; {rule}")
    shown = "a tensor" if hasattr(got, "tolist") else repr(got)
    check.that(got is expected, f"{what}: expected {expected!r}, got {shown}; {rule}")


@case("the statement's example: x == t and x.logical_and(t), and comparisons with numbers", public=True)
def worked_example(ctx):
    dd = ctx.solution
    x = dc.pair(dd, [2, 0, 1], "int64")
    t = dc.pair(dd, [True, True, True], "bool")
    where = "with x = dd.tensor([2, 0, 1]) and t = dd.tensor([True, True, True])"
    run(dd, COMPARISONS["eq"], x, t, COMPARE, f"x == t {where}")
    run(dd, LOGICALS["logical_and"], x, t, LOGICAL, f"x.logical_and(t) {where}")
    f = dc.pair(dd, [0.5, 0.0, float("nan"), -2.0], "float32")
    g = dc.pair(dd, [0.5, 1.0, float("nan"), -3.0], "float32")
    shown = "with f = dd.tensor([0.5, 0.0, nan, -2.0]) and g = dd.tensor([0.5, 1.0, nan, -3.0])"
    for entry in COMPARISONS.values():
        run(dd, entry, f, g, COMPARE, f"{entry[0].replace('x', 'f').replace('y', 'g')} {shown}")
    run_one(dd, "f.logical_not()", lambda a: a.logical_not(), f, NOT, "f.logical_not() with f = dd.tensor([0.5, 0.0, nan, -2.0])")
    run(dd, LOGICALS["logical_xor"], f, g, LOGICAL, f"f.logical_xor(g) {shown}")
    run(dd, COMPARISONS["eq"], x, (2.5, 2.5), COMPARE, "x == 2.5 with x = dd.tensor([2, 0, 1])")
    run(dd, COMPARISONS["lt"], x, (0.5, 0.5), COMPARE, "x < 0.5 with x = dd.tensor([2, 0, 1])")
    run(dd, COMPARISONS["gt"], (2, 2), x, COMPARE, "2 > x with x = dd.tensor([2, 0, 1])")
    run(dd, COMPARISONS["ge"], x, (1.5, 1.5), COMPARE, "x >= 1.5 with x = dd.tensor([2, 0, 1])")
    between = (lambda a: (a > 0) & (a < 2))
    run_one(dd, "(x > 0) & (x < 2)", between, x, MASK, "(x > 0) & (x < 2) with x = dd.tensor([2, 0, 1])")
    run(dd, MASKS["and"], x, (1, 1), MASK, "x & 1 with x = dd.tensor([2, 0, 1])")
    run_one(dd, "~x", lambda a: ~a, x, MASK, "~x with x = dd.tensor([2, 0, 1])")
    run_one(dd, "(x > 0) ^ 2", lambda a: (a > 0) ^ 2, x, MASK, "(x > 0) ^ 2 with x = dd.tensor([2, 0, 1])")
    dc.check_raises(lambda: f[0] & g[0], lambda: f[1] & g[1], f"f & g {shown}", MASK)
    run_one(dd, "True ^ (x > 0)", lambda a: True ^ (a > 0), x, MASK, "True ^ (x > 0) with x = dd.tensor([2, 0, 1])")
    dc.check_raises(lambda: x[0].logical_and(1), lambda: x[1].logical_and(1), "x.logical_and(1) with x = dd.tensor([2, 0, 1])", TENSOR_ONLY)
    b = dc.pair(dd, [True, True, False], "bool")
    c = dc.pair(dd, [True, False, False], "bool")
    for entry in MASKS.values():
        run(dd, entry, b, c, MASK)
    run_one(dd, "~x", lambda a: ~a, b, MASK)


@case("== != < <= > >= on every pair of dtypes, contiguous and strided, broadcast", public=True)
def comparisons(ctx):
    dd = ctx.solution
    rng = random.Random(ctx.seed)
    for entry in COMPARISONS.values():
        for left, right in itertools.product(NAMES, repeat=2):
            for x, y in zip(layouts(dd, rng, (2, 1, 4), left), reversed(layouts(dd, rng, (3, 1), right)), strict=True):
                run(dd, entry, x, y, COMPARE)
        for left, right in BROADCASTS:
            x = dc.strided_pair(dd, rng, left, "int64")
            y = dc.strided_pair(dd, rng, right, "int64")
            run(dd, entry, x, y, COMPARE)
            run(dd, entry, y, x, COMPARE)
    fits_not = "shapes that do not broadcast raise RuntimeError"
    x, y = dc.random_pair(dd, rng, (2, 3)), dc.random_pair(dd, rng, (3, 2))
    for entry in COMPARISONS.values():
        result = run(dd, entry, x, y, fits_not)
        check.that(result is None, "the test is wrong: shapes (2, 3) and (3, 2) broadcast")
    for entry in LOGICALS.values():
        run(dd, entry, x, y, fits_not)


@case("comparisons with Python numbers on either side: x < 2, 2 < x, x == 1.5, True != x", public=True)
def scalars(ctx):
    dd = ctx.solution
    rng = random.Random(ctx.seed)
    for dtype in NAMES:
        for x in layouts(dd, rng, (3, 5), dtype) + [dc.random_pair(dd, rng, (), dtype)]:
            for value in (2, 1.5, True, -1, 0, 0.0):
                for entry in COMPARISONS.values():
                    run(dd, entry, x, (value, value), COMPARE)
                    run(
                        dd, entry, (value, value), x, COMPARE,
                        f"{entry[0].replace('x', repr(value), 1).replace('y', 'x')} with x = {text(x[1])}",
                    )  # fmt: skip
    # The operands are compared in the promoted dtype: an int64 tensor against 2.5 in float32.
    i = dc.pair(dd, [2, 3, -2, 0], "int64")
    for value in (2.5, 2.0, -2.5, 0.5):
        for entry in COMPARISONS.values():
            run(dd, entry, i, (value, value), COMPARE)


@case("logical_and, logical_or, logical_xor, logical_not on every dtype: nonzero is True", public=True)
def logical(ctx):
    dd = ctx.solution
    rng = random.Random(ctx.seed)
    for entry in LOGICALS.values():
        for left, right in itertools.product(NAMES, repeat=2):
            for x, y in zip(layouts(dd, rng, (2, 1, 4), left), reversed(layouts(dd, rng, (3, 1), right)), strict=True):
                run(dd, entry, x, y, LOGICAL)
        # 2 and 1 are both true, and bitwise 2 & 1 is 0; 0.5 is true, and int(0.5) is 0.
        twos = dc.pair(dd, [2, 2, 0, 0, 4], "int64")
        ones = dc.pair(dd, [1, 0, 1, 0, 3], "int64")
        halves = dc.pair(dd, [0.5, 0.0, -0.5, float("nan"), 0.25], "float32")
        for x, y in itertools.permutations([twos, ones, halves], 2):
            run(dd, entry, x, y, LOGICAL)
        for left, right in BROADCASTS:
            x = dc.strided_pair(dd, rng, left, "float32")
            y = dc.strided_pair(dd, rng, right, "int64")
            run(dd, entry, x, y, LOGICAL)
    # The three methods take a tensor and nothing else.
    x = dc.random_pair(dd, rng, (3,), "float32")
    for expr, op in LOGICALS.values():
        for other in (2, 2.5, True, None):
            dc.check_raises(lambda: op(x[0], other), lambda: op(x[1], other), f"{expr} with a tensor x and y = {other!r}", TENSOR_ONLY)  # noqa: B023
    for dtype in NAMES:
        for x in layouts(dd, rng, (2, 3, 4), dtype) + [dc.random_pair(dd, rng, (), dtype), dc.pair(dd, [[], []], dtype)]:
            run_one(dd, "x.logical_not()", lambda a: a.logical_not(), x, NOT)
    for dtype in ("float32", "float64"):
        run_one(dd, "x.logical_not()", lambda a: a.logical_not(), dc.pair(dd, EDGES, dtype), NOT)


@case("& | ^ ~: logical on bools, bitwise on int64, an error for floats", public=True)
def mask_operators(ctx):
    dd = ctx.solution
    rng = random.Random(ctx.seed)
    for left, right in BROADCASTS:
        for ldtype, rdtype in itertools.product(("bool", "int64"), repeat=2):
            x = dc.strided_pair(dd, rng, left, ldtype)
            y = dc.strided_pair(dd, rng, right, rdtype)
            for entry in MASKS.values():
                run(dd, entry, x, y, MASK)
        run_one(dd, "~x", lambda a: ~a, x, MASK)
        run_one(dd, "~x", lambda a: ~a, y, MASK)
    # Bits, not truth values: 6 & 3 is 2, 6 | 3 is 7, 6 ^ 3 is 5, and ~6 is -7.
    six = dc.pair(dd, [6, 0, -3, 2**63 - 1, -(2**63)], "int64")
    three = dc.pair(dd, [3, 5, -1, -(2**63), -1], "int64")
    flags = dc.pair(dd, [True, False, True, True, False], "bool")
    for entry in MASKS.values():
        run(dd, entry, six, three, MASK)
        run(dd, entry, six, flags, MASK)
        run(dd, entry, flags, six, MASK)
    run_one(dd, "~x", lambda a: ~a, six, MASK)
    run_one(dd, "~x", lambda a: ~a, flags, MASK)
    # A Python bool or int on either side: result_type decides, so `mask & 1` is int64.
    for dtype in ("bool", "int64"):
        for shape in [(3, 5), (1, 4), ()]:
            x = dc.strided_pair(dd, rng, shape, dtype)
            for value in (True, False, 3, -2, 0):
                for expr, op in MASKS.values():
                    run(dd, (expr, op), x, (value, value), MASK)
                    run(dd, (expr, op), (value, value), x, MASK, f"{expr.replace('x', repr(value)).replace('y', 'x')} with x = {text(x[1])}")
    # A float on either side: PyTorch has no bitwise kernel for floats and raises.
    b = dc.pair(dd, [True, False, True], "bool")
    i = dc.pair(dd, [1, 0, 2], "int64")
    floats = [dc.pair(dd, [1.0, 0.0, 1.0], "float32"), dc.pair(dd, [1.0, 0.0, 1.0], "float64"), (1.0, 1.0)]
    refuses = "&, |, and ^ raise for a float operand (PyTorch's NotImplementedError, a kind of RuntimeError), and ~ raises TypeError"
    for expr, op in MASKS.values():
        for other in floats:
            for x in (b, i, floats[0]):
                what = f"{expr} with x = {text(x[1])} and y = {text(other[1])}"
                dc.check_raises(lambda: op(x[0], other[0]), lambda: op(x[1], other[1]), what, refuses)  # noqa: B023
                what = f"{expr} with x = {text(other[1])} and y = {text(x[1])}"
                dc.check_raises(lambda: op(other[0], x[0]), lambda: op(other[1], x[1]), what, refuses)  # noqa: B023
    for x in floats[:2]:
        dc.check_raises(lambda: ~x[0], lambda: ~x[1], f"~x with x = {text(x[1])}", refuses)  # noqa: B023
    # An operand that is not a tensor or a number: NotImplemented, so Python raises TypeError.
    declines = "_mask_op returns NotImplemented for an operand that is not a tensor or a number, and Python raises TypeError"
    for expr, op in MASKS.values():
        for x in (b, i):
            dc.check_raises(lambda: op(x[0], None), lambda: op(x[1], None), f"{expr} with x = {text(x[1])} and y = None", declines)  # noqa: B023
            dc.check_raises(lambda: op("a", x[0]), lambda: op("a", x[1]), f"{expr} with x = 'a' and y = {text(x[1])}", declines)  # noqa: B023
    # The logical methods read integers as truth values, where the operators read bits.
    c = dc.pair(dd, [True, False, False], "bool")
    run(dd, LOGICALS["logical_and"], i, c, LOGICAL)
    run(dd, LOGICALS["logical_and"], six, three, LOGICAL)


@case("x == None is False, x != None is True, x < None raises TypeError, and a tensor is hashable", public=True)
def other_types(ctx):
    dd = ctx.solution
    x = dd.tensor([1.0, 2.0, 3.0, 4.0])
    for other, shown in [(None, "None"), ("a", "'a'"), ([1.0, 2.0, 3.0, 4.0], "[1.0, 2.0, 3.0, 4.0]"), ((), "()")]:
        answer(lambda: x == other, False, f"x == {shown} for a tensor x", OTHER)  # noqa: B023
        answer(lambda: x != other, True, f"x != {shown} for a tensor x", OTHER)  # noqa: B023
        answer(lambda: other == x, False, f"{shown} == x for a tensor x", OTHER)  # noqa: B023
        for expr, op in [("<", lambda a, b: a < b), ("<=", lambda a, b: a <= b), (">", lambda a, b: a > b), (">=", lambda a, b: a >= b)]:
            expect(TypeError, lambda: op(x, other), f"x {expr} {shown} for a tensor x", OTHER)  # noqa: B023
    same = "a tensor hashes by identity (the given __hash__), so it can be a key although == is elementwise"
    try:
        table = {x: "first"}
        found = table[x]
        distinct = len({x, dd.tensor([1.0, 2.0, 3.0, 4.0])})
    except NotImplementedError:
        raise
    except Exception as error:  # noqa: BLE001
        check.that(False, f"a tensor as a dict key: raised {type(error).__name__}: {error}; {same}")
    check.that(found == "first" and distinct == 2, f"a tensor as a dict key and in a set: expected identity; {same}")
    check.that(hash(x) == hash(x), f"hash(x) twice: expected one value; {same}")


@case("comparisons at the edges: nan, infinities, signed zeros, and ints that float32 cannot hold")
def edges(ctx):
    dd = ctx.solution
    nan_rule = "a nan compares unequal to everything, itself included: only != is True"
    for dtype in ("float32", "float64"):
        x = dc.pair(dd, EDGES, dtype)
        column = (x[0].view(-1, 1), x[1].view(-1, 1))
        for entry in COMPARISONS.values():
            run(dd, entry, x, column, nan_rule)
        for entry in LOGICALS.values():
            run(dd, entry, x, column, LOGICAL)
    big = dc.pair(dd, [16777217, 16777216, -16777217], "int64")
    single = dc.pair(dd, [16777216.0, 16777216.0, -16777216.0], "float32")
    for entry in COMPARISONS.values():
        run(dd, entry, big, single, COMPARE)
        run(dd, entry, big, (16777216.0, 16777216.0), COMPARE)
    tenth = dc.pair(dd, [0.1, 0.5], "float32")
    wide = dc.pair(dd, 0.1, "float64")
    run(dd, COMPARISONS["eq"], tenth, (0.1, 0.1), COMPARE)
    run(dd, COMPARISONS["eq"], tenth, wide, COMPARE)
    run(dd, COMPARISONS["eq"], dc.pair(dd, [0.1, 0.5], "float64"), (0.1, 0.1), COMPARE)


@case("on a device that counts calls: one kernel call per comparison, a copy only for a cast")
def kernel_calls(ctx):
    dd = ctx.solution
    device = dc.counting_device(dd)
    p = dc.pair(dd, [[1.0, 2.0, 3.0], [4.0, 0.0, 6.0]], "float32", device)
    row = dc.pair(dd, [0.5, 2.0, 0.0], "float32", device)
    q = dc.pair(dd, [1, 0, 3], "int64", device)
    b = dc.pair(dd, [True, False, True], "bool", device)
    c = dc.pair(dd, [False, False, True], "bool", device)
    for what, op, operands, expected in [
        ("p < row (both float32)", lambda x, y: x < y, (p, row), {"binary": 1}),
        ("p == p.mT.mT", lambda x: x == x.mT.mT, (p,), {"binary": 1}),
        ("p >= q (float32 with int64)", lambda x, y: x >= y, (p, q), {"copy": 1, "binary": 1}),
        ("q != 2.5 (int64 with a Python float)", lambda x: x != 2.5, (q,), {"copy": 1, "binary": 1}),
        ("p > 1", lambda x: x > 1, (p,), {"binary": 1}),
        ("b.logical_and(c) (both bool)", lambda x, y: x.logical_and(y), (b, c), {"binary": 1}),
        ("p.logical_or(q) (float32 with int64)", lambda x, y: x.logical_or(y), (p, q), {"copy": 2, "binary": 1}),
        ("q.logical_xor(b) (int64 with bool)", lambda x, y: x.logical_xor(y), (q, b), {"copy": 1, "binary": 1}),
        ("b.logical_not()", lambda x: x.logical_not(), (b,), {"unary": 1}),
        ("p.logical_not() (float32)", lambda x: x.logical_not(), (p,), {"copy": 1, "unary": 1}),
        ("b & c", lambda x, y: x & y, (b, c), {"binary": 1}),
        ("b ^ c", lambda x, y: x ^ y, (b, c), {"binary": 1}),
        ("~b", lambda x: ~x, (b,), {"unary": 1}),
        ("q & q (both int64)", lambda x: x & x, (q,), {"binary": 1}),
        ("q ^ 3 (int64 with a Python int)", lambda x: x ^ 3, (q,), {"binary": 1}),
        ("b | q (bool with int64)", lambda x, y: x | y, (b, q), {"copy": 1, "binary": 1}),
        ("~q (int64)", lambda x: ~x, (q,), {"unary": 1}),
    ]:
        device.reset()
        got = op(*[pair[0] for pair in operands])
        dc.check_calls(device, expected, what, COST)
        check.that(
            isinstance(got, dd.Tensor) and got._storage.device is device,
            f"device after {what}: expected the device of the operands (counting); {FRESH}",
        )
        dc.check(got, op(*[pair[1] for pair in operands]), f"{what} on the counting device", exact=True)


@case("comparisons and logical operations on a device with opaque buffers")
def devices(ctx):
    dd = ctx.solution
    device = dc.opaque_device(dd)
    rng = random.Random(ctx.seed)
    for left, right in [("float32", "int64"), ("int64", "bool"), ("float64", "float32"), ("bool", "bool")]:
        x = dc.strided_pair(dd, rng, (2, 1, 4), left, device)
        y = dc.strided_pair(dd, rng, (3, 1), right, device)
        for entry in COMPARISONS.values():
            run(dd, entry, x, y, COMPARE)
            run(dd, entry, x, (1, 1), COMPARE)
        for entry in LOGICALS.values():
            run(dd, entry, x, y, LOGICAL)
        run_one(dd, "x.logical_not()", lambda a: a.logical_not(), x, NOT)
        if "float" not in left + right:
            for entry in MASKS.values():
                run(dd, entry, x, y, MASK)
            run_one(dd, "~x", lambda a: ~a, x, MASK)


@case("seeded random comparisons and logical operations on strided and expanded operands")
def random_cases(ctx):
    dd = ctx.solution
    rng = random.Random(ctx.seed)
    table = {**COMPARISONS, **LOGICALS}
    for _ in range(150):
        left, right = rng.choice(BROADCASTS[:6])
        if rng.random() < 0.5:
            left, right = right, left
        x = dc.strided_pair(dd, rng, left, rng.choice(NAMES))
        y = dc.strided_pair(dd, rng, right, rng.choice(NAMES))
        if rng.random() < 0.3:
            x = (x[0].expand(2, *left), x[1].expand(2, *left))
        name = rng.choice(list(table))
        run(dd, table[name], x, y, COMPARE if name in COMPARISONS else LOGICAL)
    for _ in range(30):
        shape = rng.choice([(4,), (1,), (3, 5), (1, 5), (3, 1), (2, 3, 4), (2, 1, 4)])
        x = dc.strided_pair(dd, rng, shape, rng.choice(NAMES))
        run_one(dd, "x.logical_not()", lambda a: a.logical_not(), x, NOT)
        b = dc.strided_pair(dd, rng, shape, rng.choice(["bool", "int64"]))
        c = dc.strided_pair(dd, rng, shape, rng.choice(["bool", "int64"]))
        run(dd, MASKS[rng.choice(list(MASKS))], b, c, MASK)
        run_one(dd, "~x", lambda a: ~a, b, MASK)

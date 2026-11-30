"""Tests for dyad-factories, a lesson of the chain `dyad`.

Every factory result is compared with PyTorch on shape, dtype, and values, and with
dyad's own rule for the layout (`dc.check_fresh`): a new storage of exactly the
elements, offset 0, contiguous strides, `_base` None.

A float `arange` is compared with PyTorch within the tolerance of the dtype
(`dc.tolerance`), not exactly: PyTorch 2.15 differs from the statement's
`start + i * step` in the last bit (`arange(0, 2, 0.1)` at indices 9, 13, and 14). The
number of elements is compared exactly.

No case passes an input whose result the statement does not define. In particular the
arguments of `arange` are ints and floats, never bools.

Which case is written for which mutant:
    full_always_float32, arange_floors_count                    factories
    arange_dtype_from_start, arange_counts_by_adding            factories
    negative_size_by_product                                    factories
    arange_int64_casts_elements                                 arange_arguments
    full_writes_each_element, zeros_fills                       kernel_calls
"""

# ruff: noqa: B023
# The lambdas below close over loop variables on purpose: `dc.both` calls each at once,
# before the loop moves on.

import random

import torch

from learnai.judge import case, check
from learnai.kit import dyadcheck as dc

FACTORY = (
    "a factory returns a tensor that owns a new storage of exactly its elements, in "
    "row-major order: offset 0, contiguous strides, `_base` None"
)
DTYPE = (
    "zeros and ones are float32 unless dtype is given; full takes the dtype of its Python "
    "scalar; arange is int64 when start, end, and step are all ints and float32 otherwise"
)
COUNT = (
    "arange has ceil((end - start) / step) elements, with the division done once in Python "
    "floats; adding step until end is reached counts differently, because the sum collects "
    "rounding errors"
)
NEGATIVE = "a negative size raises RuntimeError, whatever the other sizes are"
INT64 = (
    "with dtype=dd.int64 the count comes from start, end, and step as given, and then start "
    "and step are truncated to ints before the elements are computed"
)
KERNEL = (
    "full and ones set their elements with one call of the fill kernel, zeros runs no "
    "kernel because a new buffer is already zero, and the front end reads and writes no "
    "single element"
)
UPLOAD = (
    "arange runs no kernel and writes no single element: it computes its elements as Python "
    "numbers and uploads them as one list, as dd.tensor does"
)
WRONG_SIDE = (
    "an end on the wrong side of start for the sign of step raises RuntimeError, with ints "
    "and with floats: the result is an error and not an empty tensor"
)
FLOAT_DTYPE = (
    "arange with dtype=dd.float32 or dd.float64 has the count and the elements it has "
    "without dtype=, cast to that dtype"
)
OPERAND = (
    "the given Tensor._operand() is the View of a tensor: the buffer of its storage and its "
    "own offset, shape, and strides"
)

DTYPES = ("float32", "float64", "int64", "bool")

FACTORIES = [
    ("zeros(2, 3)", lambda m: m.zeros(2, 3)),
    ("zeros((3, 1))", lambda m: m.zeros((3, 1))),
    ("zeros([1, 4])", lambda m: m.zeros([1, 4])),
    ("zeros(())", lambda m: m.zeros(())),
    ("zeros(5)", lambda m: m.zeros(5)),
    ("zeros(0, 3)", lambda m: m.zeros(0, 3)),
    ("zeros(2, 3, 4, 1)", lambda m: m.zeros(2, 3, 4, 1)),
    ("ones(4)", lambda m: m.ones(4)),
    ("ones((2, 1, 3))", lambda m: m.ones((2, 1, 3))),
    ("ones(())", lambda m: m.ones(())),
    ("ones(3, 0)", lambda m: m.ones(3, 0)),
    ("full((2, 3), 3)", lambda m: m.full((2, 3), 3)),
    ("full((2,), 3.5)", lambda m: m.full((2,), 3.5)),
    ("full((2,), True)", lambda m: m.full((2,), True)),
    ("full((3, 1), False)", lambda m: m.full((3, 1), False)),
    ("full((), 7)", lambda m: m.full((), 7)),
    ("full([2, 1], -1)", lambda m: m.full([2, 1], -1)),
    ("full((0, 2), 1.5)", lambda m: m.full((0, 2), 1.5)),
    ("full((2,), 0.1)", lambda m: m.full((2,), 0.1)),
    ("arange(5)", lambda m: m.arange(5)),
    ("arange(1, 4)", lambda m: m.arange(1, 4)),
    ("arange(0, 5, 2)", lambda m: m.arange(0, 5, 2)),
    ("arange(1, 8, 3)", lambda m: m.arange(1, 8, 3)),
    ("arange(1, 7, 3)", lambda m: m.arange(1, 7, 3)),
    ("arange(5, 0, -2)", lambda m: m.arange(5, 0, -2)),
    ("arange(4, -1, -1)", lambda m: m.arange(4, -1, -1)),
    ("arange(-3, 3)", lambda m: m.arange(-3, 3)),
    ("arange(2, 2)", lambda m: m.arange(2, 2)),
    ("arange(0)", lambda m: m.arange(0)),
    ("arange(1, 2.5, 0.5)", lambda m: m.arange(1, 2.5, 0.5)),
    ("arange(0, 5, 2.0)", lambda m: m.arange(0, 5, 2.0)),
    ("arange(5.0)", lambda m: m.arange(5.0)),
    ("arange(0, 2.5)", lambda m: m.arange(0, 2.5)),
    ("arange(0.5, 3)", lambda m: m.arange(0.5, 3)),
    ("arange(0, 1, 0.25)", lambda m: m.arange(0, 1, 0.25)),
    ("arange(1, 0, -0.25)", lambda m: m.arange(1, 0, -0.25)),
    ("arange(0, 1, 0.3)", lambda m: m.arange(0, 1, 0.3)),
    ("arange(0, 6, step=2)", lambda m: m.arange(0, 6, step=2)),
]
# Ranges whose count shows how it was computed: (end - start) / step is a whole number,
# or just beside one, and a sum of steps lands on the other side of `end`.
COUNTED = [
    ((0, 1, 0.1), 10),
    ((1, 1.3, 0.1), 4),
    ((0, 0.3, 0.1), 3),
    ((0, 2, 0.1), 20),
    ((1, 0, -0.1), 10),
    ((0, 0.7, 0.1), 7),
    ((0, 1.1, 0.1), 11),
]
REFUSED = [
    ("zeros(-1)", lambda m: m.zeros(-1), "a negative size raises RuntimeError"),
    ("zeros(2, -3)", lambda m: m.zeros(2, -3), "a negative size raises RuntimeError"),
    ("ones((2, -1))", lambda m: m.ones((2, -1)), "a negative size raises RuntimeError"),
    ("full((-1,), 2)", lambda m: m.full((-1,), 2), "a negative size raises RuntimeError"),
    ("zeros(-2, -3)", lambda m: m.zeros(-2, -3), NEGATIVE),
    ("zeros(-1, 0)", lambda m: m.zeros(-1, 0), NEGATIVE),
    ("ones(0, -1)", lambda m: m.ones(0, -1), NEGATIVE),
    ("full((-2, -3), 1)", lambda m: m.full((-2, -3), 1), NEGATIVE),
    ("zeros()", lambda m: m.zeros(), "zeros and ones need a size and raise TypeError without one"),
    ("ones()", lambda m: m.ones(), "zeros and ones need a size and raise TypeError without one"),
    ("full(2, 3)", lambda m: m.full(2, 3), "the size of full is a tuple or a list, and anything else raises TypeError"),
    ("arange(0, 5, 0)", lambda m: m.arange(0, 5, 0), "a step of 0 raises RuntimeError"),
    ("arange(5, 0)", lambda m: m.arange(5, 0), WRONG_SIDE),
    ("arange(0, 5, -1)", lambda m: m.arange(0, 5, -1), WRONG_SIDE),
    ("arange(-3)", lambda m: m.arange(-3), WRONG_SIDE),
    ("arange(2.5, 0)", lambda m: m.arange(2.5, 0), WRONG_SIDE),
    ("arange(0, 2.5, -0.5)", lambda m: m.arange(0, 2.5, -0.5), WRONG_SIDE),
    ("arange(0.5, 0.2)", lambda m: m.arange(0.5, 0.2), WRONG_SIDE),
]  # fmt: skip


def check_count(dd, args, count, dtype=None):
    """The number of elements of an `arange`, with the quotient the count comes from."""
    start, end, step = args
    what = f"arange({start}, {end}, {step}" + (f", dtype=dd.{dtype})" if dtype else ")")
    d = dd.arange(*args, dtype=dc.dyad_dtype(dd, dtype)) if dtype else dd.arange(*args)
    got = tuple(d.shape) if isinstance(d, dd.Tensor) else type(d).__name__
    check.that(
        got == (count,),
        f"shape after {what}: expected ({count},), got {got}; {COUNT}",
        f"{what}\n  (end - start) / step in Python floats: {(end - start) / step!r}\n",
    )


def check_factory(dd, d, t, what):
    dc.check(d, t, what, dd=dd, rule=DTYPE)
    dc.check_fresh(d, what, FACTORY)
    check.that(
        d._storage.device is dd._find_device(None),
        f"{what}: without device=, the tensor is on the default device",
    )


@case("zeros, ones, full, arange: elements, shapes, dtypes, and refusals", public=True)
def factories(ctx):
    dd = ctx.solution
    # The counts first, so that a wrong count is reported with the rule about counting.
    for args, count in [((0, 5, 2), 3), ((1, 7, 3), 2), ((5, 0, -2), 3), *COUNTED]:
        check_count(dd, args, count)
    for what, make in FACTORIES:
        check_factory(dd, make(dd), make(torch), what)
    for args, _ in COUNTED:
        what = f"arange({', '.join(map(str, args))})"
        check_factory(dd, dd.arange(*args), torch.arange(*args), what)
    for what, make, rule in REFUSED:
        dc.check_raises(lambda: make(dd), lambda: make(torch), what, rule)
    named = "device= takes None, a registered name, or a Device (`_find_device`)"
    for what, made in [
        ('zeros(2, device="python")', dd.zeros(2, device="python")),
        ('ones(2, device="python")', dd.ones(2, device="python")),
        ('full((2,), 1, device="python")', dd.full((2,), 1, device="python")),
        ('arange(2, device="python")', dd.arange(2, device="python")),
    ]:
        check.that(made._storage.device is dd._find_device("python"), f"{what}: wrong device; {named}")


@case("the factories with dtype=: every dtype, and the cast of the fill value", public=True)
def factory_dtypes(ctx):
    dd = ctx.solution
    cast = "with dtype=, the elements are cast to it: full((2,), 2.7, dtype=dd.int64) holds 2"
    for name in DTYPES:
        mine, theirs = dc.dyad_dtype(dd, name), dc.torch_dtype(name)
        for what, make in [
            ("zeros(2, 3, dtype=dd.{})", lambda m, dt: m.zeros(2, 3, dtype=dt)),
            ("zeros((), dtype=dd.{})", lambda m, dt: m.zeros((), dtype=dt)),
            ("ones((3, 1), dtype=dd.{})", lambda m, dt: m.ones((3, 1), dtype=dt)),
            ("full((2,), 2.7, dtype=dd.{})", lambda m, dt: m.full((2,), 2.7, dtype=dt)),
            ("full((2, 2), -2.7, dtype=dd.{})", lambda m, dt: m.full((2, 2), -2.7, dtype=dt)),
            ("full((3,), 0, dtype=dd.{})", lambda m, dt: m.full((3,), 0, dtype=dt)),
            ("full((1,), True, dtype=dd.{})", lambda m, dt: m.full((1,), True, dtype=dt)),
        ]:
            what = what.format(name)
            d, t = make(dd, mine), make(torch, theirs)
            dc.check(d, t, what, dd=dd, rule=cast)
            dc.check_fresh(d, what, FACTORY)
    for name in ("float32", "float64", "int64"):
        mine, theirs = dc.dyad_dtype(dd, name), dc.torch_dtype(name)
        for what, make in [
            ("arange(4, dtype=dd.{})", lambda m, dt: m.arange(4, dtype=dt)),
            ("arange(6, 1, -2, dtype=dd.{})", lambda m, dt: m.arange(6, 1, -2, dtype=dt)),
            ("arange(3, 3, dtype=dd.{})", lambda m, dt: m.arange(3, 3, dtype=dt)),
        ]:
            what = what.format(name)
            rule = cast if name == "int64" else FLOAT_DTYPE
            dc.check(make(dd, mine), make(torch, theirs), what, dd=dd, rule=rule)
    d = dd.arange(0, 1, 0.125, dtype=dd.float64)
    what = "arange(0, 1, 0.125, dtype=dd.float64)"
    dc.check(d, torch.arange(0, 1, 0.125, dtype=torch.float64), what, dd=dd, rule=FLOAT_DTYPE)
    for args, count in COUNTED:
        check_count(dd, args, count, "float64")
        what = f"arange({', '.join(map(str, args))}, dtype=dd.float64)"
        want = torch.arange(*args, dtype=torch.float64)
        dc.check(dd.arange(*args, dtype=dd.float64), want, what, dd=dd, rule=FLOAT_DTYPE)
    for what, make in [
        ("arange(2.5, 0, dtype=dd.float64)", lambda m, dt: m.arange(2.5, 0, dtype=dt)),
        ("arange(0, 2.5, -0.5, dtype=dd.float64)", lambda m, dt: m.arange(0, 2.5, -0.5, dtype=dt)),
    ]:
        dc.check_raises(lambda: make(dd, dd.float64), lambda: make(torch, torch.float64), what, WRONG_SIDE)


@case(
    "arange: dtype=dd.int64 with float arguments, dtype=dd.bool, and a step without an end",
    public=True,
)
def arange_arguments(ctx):
    dd = ctx.solution
    for args in [(0.5, 3, 0.7), (1.5, 6.2, 1.7), (-1.5, 6.2, 2.7), (6.9, -1.5, -2.7), (2.5,), (0, 2.5)]:
        what = f"arange({', '.join(map(str, args))}, dtype=dd.int64)"
        d, t = dd.arange(*args, dtype=dd.int64), torch.arange(*args, dtype=torch.int64)
        dc.check(d, t, what, dd=dd, exact=True, rule=INT64)
        dc.check_fresh(d, what, FACTORY)
    no_bool = "arange has no bool version: dtype=dd.bool raises RuntimeError"
    for args in [(4,), (0,), (1, 3)]:
        what = f"arange({', '.join(map(str, args))}, dtype=dd.bool)"
        dc.check_raises(
            lambda: dd.arange(*args, dtype=dd.bool), lambda: torch.arange(*args, dtype=torch.bool), what, no_bool
        )
    lone = "a step without an end raises TypeError: arange(6, step=2) is not arange(0, 6, 2)"
    for what, make in [
        ("arange(6, step=2)", lambda m: m.arange(6, step=2)),
        ("arange(6, step=1)", lambda m: m.arange(6, step=1)),
        ("arange(2.5, step=0.5)", lambda m: m.arange(2.5, step=0.5)),
    ]:
        dc.check_raises(lambda: make(dd), lambda: make(torch), what, lone)


@case("the given Tensor._operand(): the View a kernel takes for a tensor")
def operand_record(ctx):
    dd = ctx.solution
    d, _ = dc.pair(dd, dc.nest(list(range(12)), (3, 4)), "int64")
    for name, view, want in [
        ("x", d, (0, (3, 4), (4, 1))),
        ("x[:, 1::2].permute(1, 0)", d[:, 1::2].permute(1, 0), (1, (2, 3), (2, 4))),
        ("x[2, 3]", d[2, 3], (11, (), ())),
    ]:
        got = view._operand()
        check.that(
            isinstance(got, dd.View)
            and (got.offset, tuple(got.shape), tuple(got.strides)) == want
            and got.buffer is d._storage.buffer,
            f"{name}._operand(): expected View(buffer of x, {want[0]}, {want[1]}, {want[2]}), "
            f"got {got!r}; {OPERAND}",
        )


@case("arange on seeded random ranges: the number of elements, and the elements")
def random_ranges(ctx):
    dd = ctx.solution
    rng = random.Random(ctx.seed)
    steps = [0.1, 0.2, 0.3, 0.7, 0.25, 0.01, 0.05, 1.5, 1, 2, 3]
    for _ in range(200):
        step = rng.choice(steps)
        start = rng.choice([0, 1, -3, round(rng.uniform(-5, 5), 1)])
        end = round(start + rng.randint(0, 40) * step, 2)
        if rng.random() < 0.3:
            start, end, step = end, start, -step
        t = torch.arange(start, end, step)
        check_count(dd, (start, end, step), t.numel())
        dc.check(dd.arange(start, end, step), t, f"arange({start}, {end}, {step})", dd=dd, rule=DTYPE)


@case(
    "on a device that counts calls: full and ones are one fill, zeros and arange no kernel call",
    public=True,
)
def kernel_calls(ctx):
    dd = ctx.solution
    device = dc.counting_device(dd)
    for what, call, expected in [
        ("zeros(2, 3, device=device)", lambda: dd.zeros(2, 3, device=device), {}),
        ("zeros((), device=device)", lambda: dd.zeros((), device=device), {}),
        ("full((2, 3), 1.5, device=device)", lambda: dd.full((2, 3), 1.5, device=device), {"fill": 1}),
        ("full((4,), 0, device=device)", lambda: dd.full((4,), 0, device=device), {"fill": 1}),
        ("ones(4, device=device)", lambda: dd.ones(4, device=device), {"fill": 1}),
        ("ones((2, 1, 3), dtype=dd.int64, device=device)", lambda: dd.ones((2, 1, 3), dtype=dd.int64, device=device), {"fill": 1}),
    ]:  # fmt: skip
        device.reset()
        result = call()
        dc.check_calls(device, expected, what, KERNEL)
        check.that(
            result._storage.device is device, f"{what}: the result must be on the device of device="
        )
    dc.check(dd.full((2, 3), 1.5, device=device), torch.full((2, 3), 1.5), "full((2, 3), 1.5) on the counting device", dd=dd, rule=KERNEL)
    for args in [(1, 7, 2), (0, 1, 0.25), (3, 3)]:
        what = f"arange({', '.join(map(str, args))}, device=device)"
        device.reset()
        made = dd.arange(*args, device=device)
        dc.check_calls(device, {}, what, UPLOAD)
        check.that(made._storage.device is device, f"{what}: the result must be on the device of device=")
        dc.check(made, torch.arange(*args), what, dd=dd, rule=UPLOAD)


@case("on a device with opaque buffers: a factory never looks inside a buffer")
def opaque_buffers(ctx):
    dd = ctx.solution
    device = dc.opaque_device(dd)
    for what, make in [
        ("zeros(2, 3, device=device)", lambda m, **k: m.zeros(2, 3, **k)),
        ("ones((3, 1), device=device)", lambda m, **k: m.ones((3, 1), **k)),
        ("full((2, 2), 7, device=device)", lambda m, **k: m.full((2, 2), 7, **k)),
        ("full((), 0.5, device=device)", lambda m, **k: m.full((), 0.5, **k)),
        ("arange(1, 2.5, 0.5, device=device)", lambda m, **k: m.arange(1, 2.5, 0.5, **k)),
        ("arange(6, device=device)", lambda m, **k: m.arange(6, **k)),
    ]:
        made = make(dd, device=device)
        dc.check(made, make(torch), what, dd=dd, rule=DTYPE)
        dc.check_fresh(made, what, FACTORY)
        check.that(made._storage.device is device, f"{what}: the tensor must be on that device")


NUMBERS = (
    "full calls the given _check_number(fill_value, dtype) with the dtype of the result: a "
    "nan, an infinity, or a float out of range into int64 and a finite float beyond float32 "
    "into float32 raise RuntimeError, and a fill value that is not a number raises TypeError"
)


@case("full with a fill value that PyTorch refuses to store, and bool arange")
def refused_numbers(ctx):
    dd = ctx.solution
    nan, inf = float("nan"), float("inf")
    for dtype, values in [("int64", [nan, inf, -inf, 1e30]), ("float32", [1e40, -1e39]), ("bool", ["a"]), (None, [1e40, "a", None])]:
        for value in values:
            kwargs_d = {} if dtype is None else {"dtype": dc.dyad_dtype(dd, dtype)}
            kwargs_t = {} if dtype is None else {"dtype": dc.torch_dtype(dtype)}
            what = f"full((2, 3), {value!r}" + (")" if dtype is None else f", dtype=dd.{dtype})")
            dc.check_raises(lambda: dd.full((2, 3), value, **kwargs_d), lambda: torch.full((2, 3), value, **kwargs_t), what, NUMBERS)
    for dtype, values in [("int64", [2.7, -2.7, True]), ("float32", [nan, inf, 3.0e38]), ("float64", [1e40]), ("bool", [nan, 0.0])]:
        for value in values:
            got = dd.full((2, 3), value, dtype=dc.dyad_dtype(dd, dtype))
            want = torch.full((2, 3), value, dtype=dc.torch_dtype(dtype))
            dc.check(got, want, f"full((2, 3), {value!r}, dtype=dd.{dtype})", dd=dd, exact=True, rule=NUMBERS)
    bool_rule = "arange with dtype=dd.bool raises NotImplementedError with a message, as PyTorch does (any RuntimeError is accepted)"
    dc.check_raises(lambda: dd.arange(3, dtype=dd.bool), lambda: torch.arange(3, dtype=torch.bool), "arange(3, dtype=dd.bool)", bool_rule)

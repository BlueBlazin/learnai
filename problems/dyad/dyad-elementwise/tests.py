"""Tests for dyad-elementwise, a lesson of the chain `dyad` (the computing group).

Every operator is run on the same operands in dyad and in PyTorch and compared on shape,
dtype, and values, and the result must own a contiguous storage of exactly its elements
on the device of the operands. Strides are not compared with PyTorch's: dyad lays every
new tensor out in row-major order (the statement says so).

Tolerances. `+`, `-`, `*`, `/`, negation, `abs`, `maximum`, and `minimum` are
compared exactly: for these, a double result stored as float32 is the correctly rounded
float32 result. `exp`, `log`, `sqrt`, `tanh`, `**`, and a number divided by a tensor
(`2 / x`, which PyTorch computes as `x.reciprocal() * 2`) are compared within
`dc.tolerance` (2e-6 relative for float32, 1e-12 for float64): measured against PyTorch
2.15 across arm64 and x86_64 they differ by at most one unit in the last place (double
rounding of `math.sqrt` through float64 can differ by 1 ULP from x86_64 `sqrtf`).
Integer and bool results are exact.

The two kernels are also called directly with `View` records over buffers of the python
device. The whole destination buffer is compared, so a write outside `dst` shows.

Operands are tensors and Python bools, ints, and floats, and other types only where the
statement says what happens (`NotImplemented`, so Python raises `TypeError`). `maximum`
and `minimum` get tensors only. An int64 result outside the range of int64 wraps around
modulo 2**64, as PyTorch's does, and is compared exactly like every other integer result.

Which case is written for which mutant:
    result_typed_as_left, scalar_keeps_its_dtype          worked_example, dtypes
    rsub_swapped                                          worked_example, scalars
    kernel_reads_row_major, kernel_shares_one_walk        kernels, worked_example
    kernel_writes_row_major                               kernels
    bool_add_stores_two, negative_int_power_allowed       edges
    int64_overflow_raises                                 edges
    other_types_crash                                     edges
    floating_gives_float64                                unary_functions
    comparison_path_answered                              later_paths
    broadcast_by_copy                                     kernel_calls
    result_on_default_device                              devices
"""

import itertools
import random

import torch

from learnai.judge import case, check
from learnai.kit import dyadcheck as dc

NAMES = ("float32", "float64", "int64", "bool")

PATH = (
    "a binary operator casts both operands to result_type(a, b), broadcasts them to one "
    "shape, and fills a new tensor of that shape and dtype with one binary kernel call"
)
REFLECTED = (
    "a reflected operator keeps the order of the operands: `2 - x` is _binary_op('sub', 2, x), "
    "and a Python number is cast to the dtype the operation computes in"
)
DIVISION = "true division computes in float32 when the result type is not floating point"
FLOATING = (
    "exp, log, sqrt, and tanh cast a tensor that is not floating point to float32 first; "
    "negation and abs keep the dtype"
)
FRESH = (
    "an operator returns a new contiguous tensor that owns a storage of exactly its "
    "elements, on the device of its operands"
)
KERNEL = (
    "a kernel walks every view by its own offset and strides (strided_positions of each), "
    "writes only the cells that dst covers, and returns None"
)
BOOL = (
    "a bool cell holds 0 or 1: bool + bool runs the kernel operation logical_or, and "
    "subtraction and negation of bools raise RuntimeError"
)
POWER = "a negative Python int as the exponent of a tensor that is not floating point raises RuntimeError"
OTHER = (
    "_binary_op returns NotImplemented for an operand that is not a tensor, a bool, an int, "
    "or a float, and Python then raises TypeError"
)
LATER = (
    "an op in _COMPARISONS or _LOGICAL raises NotImplementedError in _binary_op until lesson "
    "dyad-comparisons replaces that line, and then gives the bool result PyTorch gives"
)
COST = (
    "an operator is one binary or unary kernel call, plus one copy call for each tensor "
    "operand whose dtype is not the dtype the operation computes in; broadcasting copies "
    "nothing and the front end reads no element"
)
DEVICE = (
    "the result, and the 0-d tensor made from a Python number, are allocated on the device "
    "of the operands, and only a kernel looks inside a buffer"
)
WRAP = (
    "an int64 result that int64 cannot hold wraps around, as in PyTorch: the kernel stores "
    "_wrap_int64(value), which is value modulo 2**64 taken from the signed range"
)

# name -> (how a learner writes it, the operation, compared exactly)
BINARY = {
    "add": ("x + y", lambda a, b: a + b, True),
    "sub": ("x - y", lambda a, b: a - b, True),
    "mul": ("x * y", lambda a, b: a * b, True),
    "div": ("x / y", lambda a, b: a / b, True),
    "pow": ("x ** y", lambda a, b: a**b, False),
    "maximum": ("x.maximum(y)", lambda a, b: a.maximum(b), True),
    "minimum": ("x.minimum(y)", lambda a, b: a.minimum(b), True),
}
UNARY = {
    "neg": ("-x", lambda a: -a, True),
    "abs": ("x.abs()", lambda a: a.abs(), True),
    "exp": ("x.exp()", lambda a: a.exp(), False),
    "log": ("x.log()", lambda a: a.log(), False),
    "sqrt": ("x.sqrt()", lambda a: a.sqrt(), False),
    "tanh": ("x.tanh()", lambda a: a.tanh(), False),
}
# Pairs of shapes that broadcast: every axis has its own size, and 1 appears everywhere.
BROADCASTS = [
    ((3, 4), (3, 4)),
    ((2, 3, 4), (4,)),
    ((3, 1), (1, 4)),
    ((2, 1, 4), (3, 1)),
    ((), (3,)),
    ((1,), (2, 3, 1)),
    ((), ()),
    ((0, 3), (1,)),
    ((2, 0, 1), (4,)),
]
EDGES = [0.0, -0.0, 1.0, -1.0, 1000.0, -1000.0, float("inf"), float("-inf"), float("nan"), 0.5]


def text(x):
    """An operand as a message names it."""
    if isinstance(x, torch.Tensor):
        name = str(x.dtype).removeprefix("torch.")
        if x.dim() == 0:
            return f"a 0-d {name} tensor"
        return f"({name}, shape {tuple(x.shape)}, strides {tuple(x.stride())}, offset {x.storage_offset()})"
    return f"the Python {type(x).__name__} {x!r}"


def check_result(dd, got, want, what, rule, exact, sources=()):
    """Shape, dtype, and values against PyTorch, and a storage of its own on the right device."""
    dc.check(got, want, what, dd=dd, exact=exact, rule=rule)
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
                f"{got._storage.device.name}; {DEVICE}",
            )


def binary(dd, name, x, y, rule=PATH, what=None):
    """One binary operator on `x` and `y`, each a (dyad, torch) pair. Both may refuse."""
    expr, op, exact = BINARY[name]
    what = what or f"{expr} with x = {text(x[1])} and y = {text(y[1])}"
    if name == "div" and not isinstance(x[1], torch.Tensor):
        exact = False  # PyTorch computes `number / x` as x.reciprocal() * number
    result = dc.both(lambda: op(x[0], y[0]), lambda: op(x[1], y[1]), what, rule)
    if result is not None:
        check_result(dd, *result, what, rule, exact, sources=(x[0], y[0]))
    return result


def unary(dd, name, x, rule=FLOATING, what=None):
    expr, op, exact = UNARY[name]
    what = what or f"{expr} with x = {text(x[1])}"
    result = dc.both(lambda: op(x[0]), lambda: op(x[1]), what, rule)
    if result is not None:
        check_result(dd, *result, what, rule, exact, sources=(x[0],))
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


# -- the kernels, called directly ---------------------------------------------------------


def record(view):
    return f"(offset {view.offset}, strides {tuple(view.strides)})"


def check_kernel(dd, op, shape, dtype, dst, operands, alias=False):
    """Run `binary` or `unary` on raw views and compare the whole buffer of `dst` with PyTorch.

    `dst` and each operand are (flat values, offset, strides) over `shape`. With `alias`,
    the first operand is the view `dst` itself.
    """
    device = dd.PythonDevice()
    kind = dc.dyad_dtype(dd, dtype)
    shape = tuple(shape)
    out = device.upload(list(dst[0]), kind)
    views = [dd.View(out, dst[1], shape, tuple(dst[2]))]
    t_out = torch.tensor(list(dst[0]), dtype=dc.torch_dtype(dtype))
    torch_views = [t_out.as_strided(shape, tuple(dst[2]), dst[1])]
    buffers = []
    for position, operand in enumerate(operands):
        if alias and position == 0:
            views.append(views[0])
            torch_views.append(torch_views[0])
            continue
        flat, offset, strides = operand
        buffers.append((device.upload(list(flat), kind), list(flat)))
        views.append(dd.View(buffers[-1][0], offset, shape, tuple(strides)))
        t = torch.tensor(list(flat), dtype=dc.torch_dtype(dtype))
        torch_views.append(t.as_strided(shape, tuple(strides), offset))
    names = ["dst", "src"] if len(operands) == 1 else ["dst", "a", "b"]
    kernel = "unary" if len(operands) == 1 else "binary"
    parts = [f"{n} {record(v)}" for n, v in zip(names, views, strict=True)]
    if alias:
        parts[1] = f"{names[1]} the same view as dst"
    what = f"{kernel}('{op}', {', '.join(names)}) on {dtype} views of shape {shape}: {', '.join(parts)}"
    try:
        returned = getattr(device, kernel)(op, *views)
    except NotImplementedError:
        raise
    except Exception as error:  # noqa: BLE001
        check.that(False, f"{what}: raised {type(error).__name__}: {error}; {KERNEL}")
    check.that(returned is None, f"{what}: a kernel returns None, got {returned!r}; {KERNEL}")
    function = {
        "add": torch.add, "sub": torch.sub, "mul": torch.mul, "div": torch.div,
        "maximum": torch.maximum, "minimum": torch.minimum, "neg": torch.neg, "abs": torch.abs,
        "sqrt": torch.sqrt,
    }[op]  # fmt: skip
    torch_views[0].copy_(function(*[v.clone() for v in torch_views[1:]]))
    got, want = device.download(out), t_out.tolist()
    check.that(
        repr(got) == repr(want),
        f"storage of dst after {what}: expected {want}, got {got}; {KERNEL}",
        f"storage of dst before  {list(dst[0])}\n",
    )
    for buffer, flat in buffers:
        check.that(
            device.download(buffer) == torch.tensor(flat, dtype=dc.torch_dtype(dtype)).tolist(),
            f"storage of an operand after {what}: a kernel changes only dst; {KERNEL}",
        )


@case("the statement's example: x.mT * y, promoted, broadcast, and walked by strides", public=True)
def worked_example(ctx):
    dd = ctx.solution
    x = dc.pair(dd, [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    y = dc.pair(dd, [10, 100], "int64")
    a = (x[0].mT, x[1].mT)
    # The kernel call of the example: dst contiguous, a with strides (1, 3), b with strides (0, 1).
    check_kernel(
        dd, "mul", (3, 2), "float32", ([0.0] * 6, 0, (2, 1)),
        [([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 0, (1, 3)), ([10.0, 100.0], 0, (0, 1))],
    )  # fmt: skip
    binary(dd, "mul", a, y, what="x.mT * y with x = [[1., 2., 3.], [4., 5., 6.]] and y = dd.tensor([10, 100])")
    i = dc.pair(dd, [7, -7, 2], "int64")
    binary(dd, "div", i, (2, 2), DIVISION, "i / 2 with i = dd.tensor([7, -7, 2])")
    binary(dd, "mul", i, (0.5, 0.5), what="i * 0.5 with i = dd.tensor([7, -7, 2])")
    binary(dd, "sub", (2, 2), i, REFLECTED, "2 - i with i = dd.tensor([7, -7, 2])")
    binary(dd, "pow", i, (2, 2), what="i ** 2 with i = dd.tensor([7, -7, 2])")
    binary(dd, "pow", (2, 2), i, REFLECTED, "2 ** i with i = dd.tensor([7, -7, 2])")
    binary(dd, "div", i, (0, 0), DIVISION, "i / 0 with i = dd.tensor([7, -7, 2])")
    unary(dd, "neg", i, what="-i with i = dd.tensor([7, -7, 2])")
    unary(dd, "exp", i, what="i.exp() with i = dd.tensor([7, -7, 2])")
    unary(dd, "log", i, what="i.log() with i = dd.tensor([7, -7, 2])")


@case("the kernels binary and unary on views with strides, offsets, and stride 0", public=True)
def kernels(ctx):
    dd = ctx.solution
    cells = [float(p) for p in range(12)]
    blank = [-1.0] * 12
    other = [0.5, 2.0, -3.0, 4.0, 0.25, -6.0, 7.0, 8.0, -9.0, 10.0, 11.0, 12.0]
    # Three different records over one shape.
    check_kernel(dd, "sub", (2, 3), "float32", (blank, 1, (2, 4)), [(cells, 0, (6, 1)), (other, 2, (1, 3))])
    check_kernel(dd, "add", (3, 2), "float64", (blank, 2, (1, 4)), [(cells, 1, (4, 2)), (other, 0, (4, 1))])
    check_kernel(dd, "div", (2, 3), "float32", (blank, 0, (3, 1)), [(cells, 11, (0, 0)), (other, 0, (3, 1))])
    # Stride 0: a broadcast operand is one cell, or one row, read again and again.
    check_kernel(dd, "mul", (3, 2), "float32", ([0.0] * 6, 0, (2, 1)), [(cells, 0, (1, 3)), ([10.0, 100.0], 0, (0, 1))])
    check_kernel(dd, "maximum", (2, 4), "int64", ([0] * 8, 0, (4, 1)), [([3, -1, 5, 2], 0, (0, 1)), ([1, 4], 0, (1, 0))])
    check_kernel(dd, "minimum", (4,), "int64", ([9] * 12, 3, (2,)), [(list(range(12)), 8, (1,)), ([5], 0, (0,))])
    # The unary kernel.
    check_kernel(dd, "neg", (2, 3), "float32", (blank, 1, (2, 4)), [(cells, 0, (1, 4))])
    check_kernel(dd, "abs", (3, 2), "int64", ([7] * 12, 2, (4, 1)), [([-5, 4, -3, 2, -1, 0], 0, (1, 3))])
    check_kernel(dd, "sqrt", (2, 2), "float64", (blank, 5, (1, 3)), [([4.0, 2.0, 9.0], 0, (2, 0))])
    # dst is also the first operand: an in-place operation reads each cell before it writes it.
    check_kernel(dd, "mul", (2, 3), "float32", (cells, 1, (2, 4)), [None, (other, 0, (3, 1))], alias=True)
    check_kernel(dd, "neg", (3,), "int64", (list(range(12)), 2, (4,)), [None], alias=True)
    # One element, and none.
    check_kernel(dd, "add", (), "float32", (blank, 7, ()), [(cells, 3, ()), (other, 5, ())])
    check_kernel(dd, "add", (2, 0), "float32", (blank, 3, (4, 1)), [(cells, 1, (1, 4)), (other, 0, (0, 0))])
    check_kernel(dd, "neg", (0, 3), "float32", (blank, 3, (4, 1)), [(cells, 1, (1, 4))])


@case("every pair of dtypes for + - * / ** maximum minimum, on contiguous and strided operands", public=True)
def dtypes(ctx):
    dd = ctx.solution
    rng = random.Random(ctx.seed)
    for name in BINARY:
        for left, right in itertools.product(NAMES, repeat=2):
            for x, y in zip(layouts(dd, rng, (2, 1, 4), left), reversed(layouts(dd, rng, (3, 1), right)), strict=True):
                binary(dd, name, x, y, DIVISION if name == "div" else PATH)
    # A 0-d tensor does not widen within its category, in an operator as in result_type.
    wide, single = dc.pair(dd, 0.1, "float64"), dc.pair(dd, [0.5, 1.5, -2.5], "float32")
    for name in ("add", "mul", "div"):
        binary(dd, name, single, wide)
        binary(dd, name, wide, single)


@case("broadcasting: shapes that stretch, a 0-d operand, empty tensors, and shapes that do not fit", public=True)
def broadcasting(ctx):
    dd = ctx.solution
    rng = random.Random(ctx.seed)
    for name in ("add", "sub", "mul", "maximum"):
        for left, right in BROADCASTS:
            x = dc.strided_pair(dd, rng, left, "float32")
            y = dc.strided_pair(dd, rng, right, "int64")
            binary(dd, name, x, y)
            binary(dd, name, y, x)
    fits_not = "shapes that do not broadcast raise RuntimeError, from broadcast_tensors"
    for left, right in [((2, 3), (3, 2)), ((4,), (3,)), ((2, 3, 4), (2, 3))]:
        x, y = dc.random_pair(dd, rng, left), dc.random_pair(dd, rng, right)
        for name in BINARY:
            result = binary(dd, name, x, y, fits_not)
            check.that(result is None, f"the test is wrong: shapes {left} and {right} broadcast")


@case("Python numbers on either side: x + 2, 2 - x, x / 2, 2 / x, x ** 2, 2 ** x", public=True)
def scalars(ctx):
    dd = ctx.solution
    rng = random.Random(ctx.seed)
    for dtype in NAMES:
        tensors = layouts(dd, rng, (3, 5), dtype) + [dc.random_pair(dd, rng, (), dtype)]
        for x in tensors:
            for value in (2, 1.5, True, -1, 0, 0.0, 0.1):
                for name in ("add", "sub", "mul", "div", "pow"):
                    expr = BINARY[name][0]
                    rule = {"div": DIVISION, "pow": POWER + "; " + PATH}.get(name, PATH)
                    binary(dd, name, x, (value, value), rule)
                    binary(
                        dd, name, (value, value), x, REFLECTED,
                        f"{expr.replace('x', repr(value), 1).replace('y', 'x')} with x = {text(x[1])}",
                    )  # fmt: skip


@case("negation, abs, exp, log, sqrt, tanh on every dtype and layout, and at the edges of the domain", public=True)
def unary_functions(ctx):
    dd = ctx.solution
    rng = random.Random(ctx.seed)
    for name in UNARY:
        for dtype in NAMES:
            for x in layouts(dd, rng, (2, 3, 4), dtype) + [dc.random_pair(dd, rng, (), dtype)]:
                unary(dd, name, x, BOOL if dtype == "bool" and name in ("neg", "abs") else FLOATING)
        for dtype in ("float32", "float64"):
            unary(dd, name, dc.pair(dd, EDGES, dtype), "the kernel functions follow IEEE arithmetic: log(0) is -inf, log and sqrt of a negative number are nan, exp overflows to inf")
        unary(dd, name, dc.pair(dd, [[], []], "float32"))
        unary(dd, name, dc.pair(dd, [0, 1, 2, 3, -3], "int64"))


@case("division by zero, powers, bools, int64 results that wrap, and operands of other types", public=True)
def edges(ctx):
    dd = ctx.solution
    ieee = "the kernel functions follow IEEE arithmetic: x / 0 is inf, -inf, or nan, and a float result too large for its dtype is inf"
    for dtype in ("float32", "float64"):
        x = dc.pair(dd, EDGES, dtype)
        column = (x[0].view(-1, 1), x[1].view(-1, 1))
        for name in BINARY:
            binary(dd, name, x, column, ieee)
    i = dc.pair(dd, [0, 1, -1, 2, -2], "int64")
    column = (i[0].view(-1, 1), i[1].view(-1, 1))
    binary(dd, "div", i, (0, 0), DIVISION)
    binary(dd, "div", i, column, DIVISION)
    binary(dd, "pow", i, column, "an int64 tensor to a negative int64 tensor power stays int64, as in PyTorch")
    binary(dd, "pow", (2, 2), i, REFLECTED, "2 ** i with i = dd.tensor([0, 1, -1, 2, -2])")
    binary(dd, "pow", (2.0, 2.0), i, REFLECTED, "2.0 ** i with i = dd.tensor([0, 1, -1, 2, -2])")
    binary(dd, "pow", i, (-1.0, -1.0), what="i ** -1.0 with i = dd.tensor([0, 1, -1, 2, -2])")
    for exponent in (-1, -2):
        for dtype in NAMES:
            x = dc.pair(dd, [1, 0, 1, 1], dtype)
            binary(dd, "pow", x, (exponent, exponent), POWER, f"x ** {exponent} with x = {text(x[1])}")
    big = dc.pair(dd, [1e30, -1e30, 3.0], "float32")
    binary(dd, "mul", big, big, ieee)
    binary(dd, "pow", big, (3, 3), ieee)
    # Bools.
    b = dc.pair(dd, [True, False, True, False], "bool")
    c = dc.pair(dd, [True, True, False, False], "bool")
    for name in BINARY:
        binary(dd, name, b, c, BOOL)
        if name in ("maximum", "minimum"):
            continue
        for value in (True, 1, 2.0):
            binary(dd, name, b, (value, value), BOOL)
            binary(dd, name, (value, value), b, BOOL, f"{BINARY[name][0].replace('x', repr(value), 1).replace('y', 'b')} with b = {text(b[1])}")
    binary(dd, "sub", i, (True, True), BOOL)
    # A bool cell must hold 0 or 1 whatever the other bool operand is: a tensor or a Python bool.
    for shown, add in [
        ("(b + c).long() for the bool tensors b and c", lambda m, x, y: x + y),
        ("(b + True).long() for the bool tensor b", lambda m, x, y: x + True),
        ("(True + b).long() for the bool tensor b", lambda m, x, y: True + x),
        ("(b + False).long() for the bool tensor b", lambda m, x, y: x + False),
    ]:
        got, want = add(dd, b[0], c[0]), add(torch, b[1], c[1])
        dc.check(got, want, shown.replace(".long()", ""), exact=True, rule=BOOL)
        dc.check(got.to(dd.int64), want.to(torch.int64), shown, exact=True, rule=BOOL)
    unary(dd, "neg", b, BOOL)
    # int64 results that do not fit wrap around, in both kernels.
    large = dc.pair(dd, [2**62, -(2**62), 3, -(2**63), 2**63 - 1], "int64")
    shown = "with x = dd.tensor([2**62, -2**62, 3, -2**63, 2**63 - 1])"
    column = (large[0].view(-1, 1), large[1].view(-1, 1))
    binary(dd, "add", large, large, WRAP, f"x + x {shown}")
    binary(dd, "mul", large, (4, 4), WRAP, f"x * 4 {shown}")
    binary(dd, "mul", large, column, WRAP, f"x * x.view(-1, 1) {shown}")
    binary(dd, "sub", large, column, WRAP, f"x - x.view(-1, 1) {shown}")
    binary(dd, "sub", (1, 1), large, WRAP, f"1 - x {shown}")
    binary(dd, "pow", large, (3, 3), WRAP, f"x ** 3 {shown}")
    exponent = dc.pair(dd, [62, 63, 64, 65, 2], "int64")
    binary(dd, "pow", (2, 2), exponent, WRAP, "2 ** e with e = dd.tensor([62, 63, 64, 65, 2])")
    unary(dd, "neg", large, WRAP, f"-x {shown}")
    unary(dd, "abs", large, WRAP, f"x.abs() {shown}")
    top = 2**63 - 1
    check_kernel(dd, "add", (2, 2), "int64", ([0] * 4, 0, (2, 1)), [([top, 1, -top, 5], 0, (2, 1)), ([1, -2], 0, (0, 1))])
    check_kernel(dd, "neg", (3,), "int64", ([7] * 3, 0, (1,)), [([-(2**63), top, 0], 0, (1,))])
    # Operands that are not tensors or numbers.
    x = dc.pair(dd, [1.0, 2.0, 3.0, 4.0])
    for name in ("add", "sub", "mul", "div", "pow"):
        for value, shown in [(None, "None"), ([1.0, 2.0, 3.0, 4.0], "a list"), ("a", "'a'")]:
            expr = BINARY[name][0]
            binary(dd, name, x, (value, value), OTHER, f"{expr} with a tensor x and y = {shown}")
        binary(dd, name, (None, None), x, OTHER, f"{expr} with x = None and a tensor y")
    try:
        got = dd._binary_op("add", x[0], None)
    except NotImplementedError:
        raise
    except Exception as error:  # noqa: BLE001
        got = f"{type(error).__name__} raised"
    check.that(got is NotImplemented, f"_binary_op('add', x, None): expected the value NotImplemented, got {got}; {OTHER}")
    for name in ("maximum", "minimum"):
        binary(dd, name, x, (2.0, 2.0), "the given maximum and minimum take a tensor, as in PyTorch")


@case("comparison and logical ops in _binary_op: NotImplementedError, or PyTorch's bool result")
def later_paths(ctx):
    dd = ctx.solution
    rng = random.Random(ctx.seed)
    x, y = dc.random_pair(dd, rng, (3, 4), "float32"), dc.random_pair(dd, rng, (4,), "int64")
    binary(dd, "add", x, y)
    functions = {
        "eq": torch.eq, "ne": torch.ne, "lt": torch.lt, "le": torch.le, "gt": torch.gt, "ge": torch.ge,
        "logical_and": torch.logical_and, "logical_or": torch.logical_or, "logical_xor": torch.logical_xor,
    }  # fmt: skip
    for op, function in functions.items():
        what = f"_binary_op('{op}', x, y) with x = {text(x[1])} and y = {text(y[1])}"
        try:
            got = dd._binary_op(op, x[0], y[0])
        except NotImplementedError:
            continue
        except Exception as error:  # noqa: BLE001
            check.that(False, f"{what}: expected NotImplementedError, got {type(error).__name__}; {LATER}")
        check.that(
            isinstance(got, dd.Tensor) and got.dtype is dd.bool,
            f"{what}: expected NotImplementedError until lesson dyad-comparisons is written, got a "
            f"result that is not a bool tensor; {LATER}",
        )
        dc.check(got, function(x[1], y[1]), what, dd=dd, exact=True, rule=LATER)


@case("on a device that counts calls: one kernel call per operator, a copy only for a cast")
def kernel_calls(ctx):
    dd = ctx.solution
    device = dc.counting_device(dd)
    p = dc.pair(dd, [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], "float32", device)
    q = dc.pair(dd, [10, 100], "int64", device)
    r = dc.pair(dd, [4, 5], "int64", device)
    row = dc.pair(dd, [0.5, 1.5, 2.5], "float32", device)
    column = dc.pair(dd, [[2.0], [4.0]], "float32", device)
    for what, op, operands, expected in [
        ("p + p (float32, shape (2, 3))", lambda a: a + a, (p,), {"binary": 1}),
        ("p + row (shapes (2, 3) and (3,), both float32)", lambda a, b: a + b, (p, row), {"binary": 1}),
        ("column * row (shapes (2, 1) and (3,), both float32)", lambda a, b: a * b, (column, row), {"binary": 1}),
        ("p.mT * q (float32 with int64)", lambda a, b: a.mT * b, (p, q), {"copy": 1, "binary": 1}),
        ("q / r (int64 with int64)", lambda a, b: a / b, (q, r), {"copy": 2, "binary": 1}),
        ("p + 1", lambda a: a + 1, (p,), {"binary": 1}),
        ("1.5 - p", lambda a: 1.5 - a, (p,), {"binary": 1}),
        ("q ** 2", lambda a: a**2, (q,), {"binary": 1}),
        ("p.maximum(column)", lambda a, b: a.maximum(b), (p, column), {"binary": 1}),
        ("-p", lambda a: -a, (p,), {"unary": 1}),
        ("p.mT.exp()", lambda a: a.mT.exp(), (p,), {"unary": 1}),
        ("q.exp() (int64)", lambda a: a.exp(), (q,), {"copy": 1, "unary": 1}),
    ]:
        device.reset()
        got = op(*[pair[0] for pair in operands])
        dc.check_calls(device, expected, what, COST)
        check.that(
            isinstance(got, dd.Tensor) and got._storage.device is device,
            f"device after {what}: expected the device of the operands (counting); {DEVICE}",
        )
        dc.check(got, op(*[pair[1] for pair in operands]), f"{what} on the counting device", rule=PATH)


@case("on a device with opaque buffers, and operands on two devices")
def devices(ctx):
    dd = ctx.solution
    device = dc.opaque_device(dd)
    rng = random.Random(ctx.seed)
    for name in BINARY:
        for left, right in [("float32", "int64"), ("int64", "bool"), ("float64", "float32")]:
            x = dc.strided_pair(dd, rng, (2, 1, 4), left, device)
            y = dc.strided_pair(dd, rng, (3, 1), right, device)
            binary(dd, name, x, y, DEVICE)
        for value in (2, 0.5, True):
            if name in ("maximum", "minimum"):
                continue
            x = dc.strided_pair(dd, rng, (3, 2), "float32", device)
            binary(dd, name, x, (value, value), DEVICE)
            if True:
                binary(dd, name, (value, value), x, DEVICE, f"{BINARY[name][0].replace('x', repr(value), 1).replace('y', 'x')} with x on the opaque device")
    for name in UNARY:
        for dtype in ("float32", "int64"):
            unary(dd, name, dc.strided_pair(dd, rng, (2, 3), dtype, device), DEVICE)
    here = dd.tensor([1.0, 2.0, 3.0])
    there = dd.tensor([1.0, 2.0, 3.0], device=device)
    two = "operands on two devices raise RuntimeError (the given _common_device), before anything is computed"
    expect(RuntimeError, lambda: here + there, "x + y with x on the python device and y on the opaque device", two)
    expect(RuntimeError, lambda: there * here, "y * x with y on the opaque device and x on the python device", two)


@case("seeded random operators on strided and expanded operands of every dtype")
def random_cases(ctx):
    dd = ctx.solution
    rng = random.Random(ctx.seed)
    for _ in range(120):
        left, right = rng.choice(BROADCASTS[:6])
        if rng.random() < 0.5:
            left, right = right, left
        x = dc.strided_pair(dd, rng, left, rng.choice(NAMES))
        y = dc.strided_pair(dd, rng, right, rng.choice(NAMES))
        if rng.random() < 0.3:
            x = (x[0].expand(2, *left), x[1].expand(2, *left))
        name = rng.choice(list(BINARY))
        binary(dd, name, x, y, DIVISION if name == "div" else PATH)
    for _ in range(40):
        shape = rng.choice([(4,), (1,), (3, 5), (1, 5), (3, 1), (2, 3, 4), (2, 1, 4)])
        x = dc.strided_pair(dd, rng, shape, rng.choice(NAMES))
        if rng.random() < 0.3:
            x = (x[0].expand(2, *shape), x[1].expand(2, *shape))
        unary(dd, rng.choice(list(UNARY)), x)

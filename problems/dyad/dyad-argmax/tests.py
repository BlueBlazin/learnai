"""Tests for dyad-argmax, a lesson of the chain `dyad` (the computing group).

`argmax`, `argmin`, `max`, and `min` are run on the same tensor in dyad and in PyTorch and
compared exactly on shape, dtype, and values. Every result tensor must be new and
contiguous and own a storage of exactly its elements, on the device of the tensor.
`max(dim)` and `min(dim)` must return the given `MaxResult` and `MinResult`.

Test values are small integers, or floats that are multiples of 0.5 between -2 and 2, so
that most slices hold their extreme value more than once.

Which case is written for which mutant:
    ties_take_the_last_index                 worked_example, ties
    nan_is_never_a_hit                       nan
    flat_index_is_a_storage_position         worked_example, flat_index
    keepdim_without_dim_stays_0d             flat_index
    argmax_accepts_bool                      errors
    max_of_a_tensor_is_an_axis               three_calls
    dim_by_isinstance_int                    three_calls
    min_returns_the_indices_of_max           worked_example, values_and_indices
    max_returns_a_plain_tuple                values_and_indices
    max_indices_ignore_keepdim               values_and_indices
    max_keepdim_without_dim_accepted         errors
    indices_through_float32                  values_and_indices
    finds_the_index_on_the_host              kernel_calls
"""

import random

import torch

from learnai.judge import case, check
from learnai.kit import dyadcheck as dc

NAMES = ("float32", "float64", "int64", "bool")

INDEX = (
    "argmax(dim) gives, for each result element, the index along dim of the largest of the "
    "elements folded into it, as an int64 tensor shaped like amax(dim, keepdim)"
)
TIES = "among equal extremes the first index wins: the smallest index along dim that holds the extreme value"
NAN = (
    "a nan is the extreme of its elements, for the largest and for the smallest, and the "
    "first nan wins; `t == best` is false at a nan, so a nan has to be marked as a hit"
)
FLAT = (
    "without dim the index counts the elements of the tensor in row-major order (the "
    "order of tolist()), not storage positions; the result is 0-d, or has ndim axes of "
    "size 1 with keepdim=True"
)
PAIR = (
    "max(dim) returns MaxResult(values, indices) and min(dim) MinResult(values, indices): "
    "values is amax or amin over dim, indices is what argmax or argmin gives, both shaped "
    "by keepdim; a bool tensor is accepted; max() with no argument is amax()"
)
EXACT = "the indices of an int64 tensor are found in int64: values above 2**53 that differ by 1 are not equal"
ERRORS = (
    "argmax and argmin raise TypeError for a dim that is not an int and RuntimeError for a "
    "bool tensor (PyTorch's NotImplementedError with a message is one); an axis out of "
    "range, an axis of size 0, and no dim on a tensor with no elements raise IndexError; "
    "max and min raise TypeError for keepdim without dim and for a dim that is not an int"
)
OTHER = (
    "x.max(other) with a tensor and no other argument is the elementwise maximum(x, other), "
    "also when other is a 0-d int64 tensor; x.min(other) is minimum(x, other)"
)
AXIS = (
    "an axis is a Python int that is not a bool, or a 0-d int64 tensor (the given _is_int); "
    "max and min take it as the first argument or as dim=, and anything else raises TypeError"
)
FRESH = (
    "each result is a new contiguous tensor that owns a storage of exactly its elements, "
    "on the device of the tensor"
)
COST = "the index is computed by kernels: no element is read on the host (no read, no download)"

SHAPES = [(4,), (1,), (3, 5), (1, 5), (3, 1), (2, 3, 4), (1, 3, 4), (2, 1, 4), (2, 3, 1)]


def numbers(rng, n, dtype):
    """Test values with many ties: bools, integers from -2 to 2, multiples of 0.5."""
    if dtype == "bool":
        return [rng.random() < 0.5 for _ in range(n)]
    if dtype == "int64":
        return [rng.randint(-2, 2) for _ in range(n)]
    return [rng.randint(-4, 4) / 2 for _ in range(n)]


def make(dd, rng, shape, dtype, device=None, layout="plain"):
    build = dc.random_pair if layout == "plain" else dc.strided_pair
    return build(dd, rng, tuple(shape), dtype, device, draw=numbers)


def text(x):
    name = str(x.dtype).removeprefix("torch.")
    if x.dim() == 0:
        return f"a 0-d {name} tensor"
    return f"({name}, shape {tuple(x.shape)}, strides {tuple(x.stride())}, offset {x.storage_offset()})"


def written(name, args, kwargs):
    parts = [repr(a) for a in args] + [f"{k}={v!r}" for k, v in kwargs.items()]
    return f"x.{name}({', '.join(parts)})"


def check_tensor(dd, got, want, x, what, rule, shape_rule):
    if isinstance(got, dd.Tensor) and tuple(got.shape) != tuple(want.shape):
        rule = shape_rule  # the wrong axes were kept or dropped, whatever the case is about
    dc.check(got, want, what, dd=dd, exact=True, rule=rule)
    check.that(
        got is not x and got._storage is not x._storage,
        f"shared storage after {what}: expected a new storage, got the tensor or the storage of x; {FRESH}",
    )
    dc.check_fresh(got, what, FRESH)
    home = x._storage.device
    check.that(
        got._storage.device is home,
        f"device after {what}: expected the device of x ({home.name}), got {got._storage.device.name}; {FRESH}",
    )


def run(dd, name, x, *args, rule=None, what=None, **kwargs):
    """`x.name(*args, **kwargs)` in both libraries. Returns the pair, or None when both raise."""
    what = what or f"{written(name, args, kwargs)} with x = {text(x[1])}"
    rule = rule or (INDEX if name.startswith("arg") else PAIR)
    result = dc.both(
        lambda: getattr(x[0], name)(*args, **kwargs), lambda: getattr(x[1], name)(*args, **kwargs), what, rule
    )
    if result is None:
        return None
    got, want = result
    absent = kwargs.get("dim", args[0] if args else None) is None
    if name.startswith("arg") or not isinstance(want, tuple):
        check_tensor(dd, got, want, x[0], what, rule, FLAT if name.startswith("arg") and absent else INDEX)
        return result
    record = "MaxResult" if name == "max" else "MinResult"
    check.that(
        isinstance(got, getattr(dd, record)),
        f"type of the result of {what}: expected the given {record}, got {type(got).__name__}; {PAIR}",
    )
    check_tensor(dd, got.values, want.values, x[0], f"the values of {what}", rule, PAIR)
    check_tensor(dd, got.indices, want.indices, x[0], f"the indices of {what}", rule, PAIR)
    check.that(
        got.values._storage is not got.indices._storage,
        f"shared storage after {what}: values and indices are two tensors with a storage each; {FRESH}",
    )
    return result


def every_call(dd, x, shown, rule, names=("argmax", "argmin", "max", "min")):
    """Each of the four methods along every axis, with and without keepdim, and without dim."""
    ndim = x[1].dim()
    for name in names:
        calls = [((), {})]
        if name.startswith("arg"):
            calls.append(((), {"keepdim": True}))
        for dim in range(ndim):
            calls += [((dim,), {}), ((dim - ndim, True), {}), ((), {"dim": dim, "keepdim": True})]
        for args, kwargs in calls:
            run(dd, name, x, *args, rule=rule, what=f"{written(name, args, kwargs)} with x = {shown}", **kwargs)


@case("the statement's example: argmax along an axis, without dim, and max with indices", public=True)
def worked_example(ctx):
    dd = ctx.solution
    data = [[1, 3, 3, 0], [2, 2, 2, 2], [0, -1, -1, 0]]
    x = dc.pair(dd, data, "int64")
    shown = "dd.tensor([[1, 3, 3, 0], [2, 2, 2, 2], [0, -1, -1, 0]])"
    run(dd, "argmax", x, dim=1, rule=TIES, what=f"x.argmax(dim=1) with x = {shown}")
    run(dd, "argmin", x, dim=1, rule=TIES, what=f"x.argmin(dim=1) with x = {shown}")
    run(dd, "argmax", x, 0, rule=TIES, what=f"x.argmax(0) with x = {shown}")
    run(dd, "argmax", x, 1, True, what=f"x.argmax(1, True) with x = {shown}")
    run(dd, "argmax", x, rule=FLAT, what=f"x.argmax() with x = {shown}")
    run(dd, "argmin", x, rule=FLAT, what=f"x.argmin() with x = {shown}")
    run(dd, "argmax", x, keepdim=True, rule=FLAT, what=f"x.argmax(keepdim=True) with x = {shown}")
    turned = (x[0].mT, x[1].mT)
    run(dd, "argmax", turned, rule=FLAT, what=f"x.mT.argmax() with x = {shown}")
    run(dd, "argmin", turned, rule=FLAT, what=f"x.mT.argmin() with x = {shown}")
    run(dd, "max", x, dim=1, what=f"x.max(dim=1) with x = {shown}")
    run(dd, "min", x, dim=0, what=f"x.min(dim=0) with x = {shown}")
    run(dd, "max", x, what=f"x.max() with x = {shown}")
    run(dd, "min", x, what=f"x.min() with x = {shown}")


@case("ties: the first index along the axis wins, on plain, transposed, stepped, and expanded tensors", public=True)
def ties(ctx):
    dd = ctx.solution
    rng = random.Random(ctx.seed)
    data = [[1, 3, 3, 0], [2, 2, 2, 2], [0, -1, -1, 0]]
    shown = "[[1, 3, 3, 0], [2, 2, 2, 2], [0, -1, -1, 0]]"
    for dtype in ("int64", "float32"):
        x = dc.pair(dd, data, dtype)
        every_call(dd, x, f"the {dtype} tensor {shown}", TIES)
        every_call(dd, (x[0].mT, x[1].mT), f"x.mT, for the {dtype} tensor x = {shown}", TIES)
        every_call(dd, (x[0][:, ::2], x[1][:, ::2]), f"x[:, ::2], for the {dtype} tensor x = {shown}", TIES)
    # Every element equal: 0.0 and -0.0 are equal too.
    zeros = dc.pair(dd, [[0.0, -0.0, 0.0], [-0.0, 0.0, -0.0]])
    every_call(dd, zeros, "[[0.0, -0.0, 0.0], [-0.0, 0.0, -0.0]]", TIES)
    # An expanded tensor: every index along the expanded axis is one cell.
    row = make(dd, rng, (4,), "float32")
    e = (row[0].expand(3, 4), row[1].expand(3, 4))
    every_call(dd, e, f"r.expand(3, 4), for r = {row[1].tolist()}", TIES)
    # Bool tensors hold two values, so nearly every slice ties: max and min accept them.
    flags = dc.pair(dd, [[True, False, True], [False, False, False], [True, True, True]], "bool")
    every_call(dd, flags, "the bool tensor [[T, F, T], [F, F, F], [T, T, T]]", TIES, names=("max", "min"))
    for shape in [(3, 5), (2, 3, 4), (2, 1, 4)]:
        for dtype in ("int64", "float64"):
            x = make(dd, rng, shape, dtype, layout="strided")
            every_call(dd, x, text(x[1]), TIES)


@case("nan and inf: a nan is the largest and the smallest of its elements, and the first nan wins", public=True)
def nan(ctx):
    dd = ctx.solution
    nan, inf = float("nan"), float("inf")
    data = [[1.0, nan, 3.0], [nan, 1.0, nan], [1.0, 2.0, 3.0], [inf, nan, inf], [-inf, 2.0, -inf]]
    shown = "[[1, nan, 3], [nan, 1, nan], [1, 2, 3], [inf, nan, inf], [-inf, 2, -inf]]"
    for dtype in ("float32", "float64"):
        x = dc.pair(dd, data, dtype)
        every_call(dd, x, f"the {dtype} tensor {shown}", NAN)
        every_call(dd, (x[0].mT, x[1].mT), f"x.mT, for the {dtype} tensor x = {shown}", NAN)
    late = dc.pair(dd, [[5.0, 5.0, nan], [-inf, inf, inf]])
    every_call(dd, late, "[[5, 5, nan], [-inf, inf, inf]]", NAN)
    alone = dc.pair(dd, [nan, nan])
    every_call(dd, alone, "[nan, nan]", NAN)


@case("without dim: the index counts elements in row-major order, on tensors that are not contiguous", public=True)
def flat_index(ctx):
    dd = ctx.solution
    rng = random.Random(ctx.seed)
    for shape in SHAPES + [()]:
        for dtype in ("float32", "int64"):
            for layout in ("plain", "strided", "strided"):
                x = make(dd, rng, shape, dtype, layout=layout)
                for name in ("argmax", "argmin"):
                    run(dd, name, x, rule=FLAT)
                    run(dd, name, x, keepdim=True, rule=FLAT)
                    run(dd, name, x, None, True, rule=FLAT)
                    run(dd, name, x, dim=None, rule=FLAT)
    # The largest element is unique, and its storage position is not its row-major index.
    cells = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 9.0, 7.0, 8.0, -9.0, 6.0, 5.0]
    for shape, strides, offset in [((2, 3), (1, 4), 1), ((3, 2), (2, 5), 0), ((2, 2, 2), (1, 4, 2), 3), ((4,), (2,), 3)]:
        x = dc.raw_pair(dd, cells, shape, strides, offset)
        for name in ("argmax", "argmin"):
            run(dd, name, x, rule=FLAT)
            run(dd, name, x, keepdim=True, rule=FLAT)


@case("max(dim) and min(dim): values and indices together, keepdim, bool tensors, large integers", public=True)
def values_and_indices(ctx):
    dd = ctx.solution
    rng = random.Random(ctx.seed)
    check.that(
        dd.MaxResult._fields == ("values", "indices") and dd.MinResult._fields == ("values", "indices"),
        "MaxResult and MinResult are given: named tuples with the fields values and indices; keep them as they are",
    )
    for shape in SHAPES:
        for dtype in NAMES:
            x = make(dd, rng, shape, dtype, layout=rng.choice(["plain", "strided"]))
            for name in ("max", "min"):
                run(dd, name, x)
                for dim in range(len(shape)):
                    run(dd, name, x, dim)
                    run(dd, name, x, dim - len(shape), True)
                    run(dd, name, x, dim=dim, keepdim=False)
    # Where the largest and the smallest are in different places.
    x = dc.pair(dd, [[4.0, -1.0, 0.5], [0.0, 2.5, -3.0]])
    shown = "[[4.0, -1.0, 0.5], [0.0, 2.5, -3.0]]"
    for name in ("max", "min", "argmax", "argmin"):
        for args in [(0,), (1,), (1, True)]:
            run(dd, name, x, *args, what=f"{written(name, args, {})} with x = {shown}")
    # Integers that no float tells apart.
    big = 2**53
    wide = dc.pair(dd, [[big, big + 1, big - 1], [-big - 1, -big, -big - 1], [2**62, 2**62 + 1, 2**62 + 1]], "int64")
    shown = "the int64 tensor [[2**53, 2**53 + 1, 2**53 - 1], [-2**53 - 1, -2**53, -2**53 - 1], [2**62, 2**62 + 1, 2**62 + 1]]"
    for name in ("argmax", "argmin", "max", "min"):
        for args in [(1,), (0,), ()]:
            run(dd, name, wide, *args, rule=EXACT, what=f"{written(name, args, {})} with x = {shown}")


@case("max(other) is elementwise, a 0-d int64 tensor is an axis, and a bool or None is not", public=True)
def three_calls(ctx):
    dd = ctx.solution
    rng = random.Random(ctx.seed)
    data = [[1, 3, 3], [4, 2, 4]]
    x = dc.pair(dd, data, "int64")
    shown = "dd.tensor([[1, 3, 3], [4, 2, 4]])"

    def call(name, build, written, rule):
        """`x.name(*build(module))`: the arguments are made in each library."""
        what = f"{written} with x = {shown}"
        d_args, d_kwargs = build(dd)
        t_args, t_kwargs = build(torch)
        result = dc.both(
            lambda: getattr(x[0], name)(*d_args, **d_kwargs), lambda: getattr(x[1], name)(*t_args, **t_kwargs), what, rule
        )
        if result is None:
            return None
        got, want = result
        if not isinstance(want, tuple):
            check_tensor(dd, got, want, x[0], what, rule, rule)
            return result
        record = "MaxResult" if name == "max" else "MinResult"
        check.that(
            isinstance(got, getattr(dd, record)),
            f"type of the result of {what}: expected the given {record}, got {type(got).__name__}; {rule}",
        )
        check_tensor(dd, got.values, want.values, x[0], f"the values of {what}", rule, PAIR)
        check_tensor(dd, got.indices, want.indices, x[0], f"the indices of {what}", rule, PAIR)
        return result

    # The elementwise form: one tensor argument and nothing else.
    others = [
        ("dd.tensor([2, 0, 5])", lambda m: m.tensor([2, 0, 5])),
        ("dd.tensor([[2], [5]])", lambda m: m.tensor([[2], [5]])),
        ("dd.tensor([2.5, 0.0, float('nan')])", lambda m: m.tensor([2.5, 0.0, float("nan")])),
        ("dd.tensor(1)", lambda m: m.tensor(1)),
        ("dd.tensor(3.5)", lambda m: m.tensor(3.5)),
        ("dd.tensor([True, False, True])", lambda m: m.tensor([True, False, True])),
        ("dd.tensor([2, 0])", lambda m: m.tensor([2, 0])),
    ]
    for name in ("max", "min"):
        for text_, make_other in others:
            ran = call(name, lambda m: ((make_other(m),), {}), f"x.{name}({text_})", OTHER)  # noqa: B023
            check.that((ran is None) == (text_ == "dd.tensor([2, 0])"), f"the test is wrong: x.{name}({text_})")
    # A 0-d int64 tensor is an int: with keepdim, or as dim=, it names an axis.
    for name in ("max", "min"):
        ran = [
            call(name, lambda m: ((m.tensor(1), False), {}), f"x.{name}(dd.tensor(1), False)", AXIS),
            call(name, lambda m: ((m.tensor(0), True), {}), f"x.{name}(dd.tensor(0), True)", AXIS),
            call(name, lambda m: ((), {"dim": m.tensor(1)}), f"x.{name}(dim=dd.tensor(1))", AXIS),
            call(name, lambda m: ((), {"dim": m.tensor(-2), "keepdim": True}), f"x.{name}(dim=dd.tensor(-2), keepdim=True)", AXIS),
            call(name, lambda m: ((), {"dim": 1, "keepdim": True}), f"x.{name}(dim=1, keepdim=True)", AXIS),
        ]
        check.that(None not in ran, f"the test is wrong: PyTorch refuses a 0-d int64 tensor as the dim of {name}")
    for name in ("argmax", "argmin"):
        ran = [
            call(name, lambda m: ((m.tensor(1),), {}), f"x.{name}(dd.tensor(1))", AXIS),
            call(name, lambda m: ((), {"dim": m.tensor(0), "keepdim": True}), f"x.{name}(dim=dd.tensor(0), keepdim=True)", AXIS),
            call(name, lambda m: ((m.tensor(-1), True), {}), f"x.{name}(dd.tensor(-1), True)", AXIS),
        ]
        check.that(None not in ran, f"the test is wrong: PyTorch refuses a 0-d int64 tensor as the dim of {name}")
    # What is not an axis.
    refused = [
        ("True", lambda m: ((True,), {})),
        ("False, True", lambda m: ((False, True), {})),
        ("dd.tensor([1])", lambda m: ((m.tensor([1]),), {"keepdim": False})),
        ("dim=dd.tensor([1])", lambda m: ((), {"dim": m.tensor([1])})),
        ("dim=dd.tensor(1.0)", lambda m: ((), {"dim": m.tensor(1.0)})),
        ("dim=dd.tensor(True)", lambda m: ((), {"dim": m.tensor(True)})),
        ("dim=True", lambda m: ((), {"dim": True})),
        ("dim=1.0", lambda m: ((), {"dim": 1.0})),
    ]
    for name in ("argmax", "argmin", "max", "min"):
        for text_, build in refused:
            ran = call(name, build, f"x.{name}({text_})", AXIS)
            check.that(ran is None, f"the test is wrong: PyTorch accepts x.{name}({text_})")
    only_max = [
        ("None", lambda m: ((None,), {})),
        ("dim=None", lambda m: ((), {"dim": None})),
        ("None, True", lambda m: ((None, True), {})),
        ("2.0", lambda m: ((2.0,), {})),
        ("0, dim=0", lambda m: ((0,), {"dim": 0})),
        ("dd.tensor([2, 0, 5]), True", lambda m: ((m.tensor([2, 0, 5]), True), {})),
        ("dd.tensor([2, 0, 5]), dim=0", lambda m: ((m.tensor([2, 0, 5]),), {"dim": 0})),
    ]
    for name in ("max", "min"):
        for text_, build in only_max:
            ran = call(name, build, f"x.{name}({text_})", AXIS)
            check.that(ran is None, f"the test is wrong: PyTorch accepts x.{name}({text_})")
    # The elementwise form on strided operands and on bool tensors.
    for dtype in NAMES:
        a = make(dd, rng, (2, 3, 4), dtype, layout="strided")
        b = make(dd, rng, (3, 1), rng.choice(NAMES), layout="strided")
        for name in ("max", "min"):
            what = f"x.{name}(y) with x = {text(a[1])} and y = {text(b[1])}"
            got, want = dc.both(lambda: getattr(a[0], name)(b[0]), lambda: getattr(a[1], name)(b[1]), what, OTHER)  # noqa: B023
            check_tensor(dd, got, want, a[0], what, OTHER, OTHER)


@case("errors, tensors with no elements, and 0-d tensors", public=True)
def errors(ctx):
    dd = ctx.solution
    rng = random.Random(ctx.seed)
    x = make(dd, rng, (2, 3, 4), "float32")
    for name in ("argmax", "argmin", "max", "min"):
        for args in [((0,),), ((0, 1),), ([1],), (1.0,), ((0,), True), (3,), (-4,), (7, True)]:
            ran = run(dd, name, x, *args, rule=ERRORS)
            check.that(ran is None, f"the test is wrong: PyTorch accepts x.{name}{args}")
        for dim in (2, -1, -3):
            run(dd, name, x, dim, rule=ERRORS)
    for name in ("max", "min"):
        ran = run(dd, name, x, keepdim=True, rule=ERRORS)
        check.that(ran is None, f"the test is wrong: PyTorch accepts x.{name}(keepdim=True)")
    # argmax and argmin refuse a bool tensor. PyTorch's error there is NotImplementedError
    # with a message, which is a RuntimeError; one with no message is a stub.
    flags = make(dd, rng, (3, 4), "bool")
    for name in ("argmax", "argmin"):
        for args in [(), (0,), (1, True), (-1,)]:
            ran = run(dd, name, flags, *args, rule=ERRORS)
            check.that(ran is None, f"the test is wrong: PyTorch accepts {name} of a bool tensor")
    # No elements: an axis of size 0 cannot be reduced, and the other axes can.
    for shape in [(0,), (0, 3), (2, 0), (2, 0, 3)]:
        empty = dc.random_pair(dd, rng, shape, "float32")
        for name in ("argmax", "argmin", "max", "min"):
            what = f"x.{name}({{}}) with x = dd.zeros{shape}"
            run(dd, name, empty, rule=ERRORS, what=what.format(""))
            for dim in range(len(shape)):
                run(dd, name, empty, dim, rule=ERRORS, what=what.format(dim))
                run(dd, name, empty, dim - len(shape), True, rule=ERRORS, what=what.format(f"{dim - len(shape)}, True"))
        for name in ("argmax", "argmin"):
            run(dd, name, empty, keepdim=True, rule=ERRORS, what=f"x.{name}(keepdim=True) with x = dd.zeros{shape}")
    # A 0-d tensor has one element, at index 0: dim may be 0 or -1.
    for dtype, value in [("float32", -2.5), ("int64", 3)]:
        scalar = dc.pair(dd, value, dtype)
        for name in ("argmax", "argmin", "max", "min"):
            for args in [(), (0,), (-1,), (0, True), (-1, True), (1,), (-2,)]:
                run(dd, name, scalar, *args, rule=ERRORS)
        for name in ("argmax", "argmin"):
            run(dd, name, scalar, keepdim=True, rule=FLAT)


@case("on a device that counts calls: no element is read on the host")
def kernel_calls(ctx):
    dd = ctx.solution
    device = dc.counting_device(dd)
    rng = random.Random(ctx.seed)
    x = make(dd, rng, (2, 3, 4), "float32", device, layout="strided")
    i = make(dd, rng, (3, 4), "int64", device)
    b = make(dd, rng, (3, 4), "bool", device)
    for what, source, name, args in [
        ("x.argmax(1)", x, "argmax", (1,)), ("x.argmin(0, True)", x, "argmin", (0, True)),
        ("x.argmax()", x, "argmax", ()), ("x.argmin(keepdim=True)", x, "argmin", (None, True)),
        ("x.max(2)", x, "max", (2,)), ("x.min(-1, True)", x, "min", (-1, True)),
        ("i.argmax(0)", i, "argmax", (0,)), ("i.min(1)", i, "min", (1,)), ("i.argmin()", i, "argmin", ()),
        ("b.max(0)", b, "max", (0,)),
    ]:  # fmt: skip
        device.reset()
        got = getattr(source[0], name)(*args)
        calls = dict(device.calls)
        host = {key: calls.get(key, 0) for key in ("read", "write", "download")}
        check.that(
            not any(host.values()),
            f"device calls during {what}: expected no read, write, or download, got {host}; {COST}",
            f"{what}\n  all calls  {calls}\n",
        )
        want = getattr(source[1], name)(*args)
        for d, t in zip(got, want, strict=True) if isinstance(want, tuple) else [(got, want)]:
            check.that(
                isinstance(d, dd.Tensor) and d._storage.device is device,
                f"device after {what}: expected the device of the tensor (counting); {FRESH}",
            )
            dc.check(d, t, f"{what} on the counting device", exact=True, rule=INDEX)


@case("argmax, argmin, max, and min on a device with opaque buffers")
def devices(ctx):
    dd = ctx.solution
    device = dc.opaque_device(dd)
    rng = random.Random(ctx.seed)
    for dtype in NAMES:
        x = make(dd, rng, (2, 3, 4), dtype, device, layout="strided")
        for name in ("max", "min") if dtype == "bool" else ("argmax", "argmin", "max", "min"):
            for args in [(), (1,), (-1, True), (0,)]:
                run(dd, name, x, *args)


@case("seeded random calls on strided, expanded, and sliced tensors")
def random_cases(ctx):
    dd = ctx.solution
    rng = random.Random(ctx.seed)
    shapes = [*SHAPES, (2, 3, 4, 5), (5, 1, 2), (0, 3), (2, 0, 4), ()]
    for _ in range(140):
        shape = rng.choice(shapes)
        name = rng.choice(["argmax", "argmin", "max", "min"])
        dtype = rng.choice(NAMES if name in ("max", "min") else NAMES[:3])
        if 0 in shape:
            x = dc.random_pair(dd, rng, shape, dtype)
        else:
            x = make(dd, rng, shape, dtype, layout=rng.choice(["plain", "strided"]))
        if rng.random() < 0.2:
            x = (x[0].expand(2, *shape), x[1].expand(2, *shape))
        elif shape and rng.random() < 0.2:
            x = (x[0][..., ::2], x[1][..., ::2])
        ndim = x[1].dim()
        if ndim == 0 or rng.random() < 0.25:
            if name.startswith("arg") and rng.random() < 0.5:
                run(dd, name, x, keepdim=True, rule=FLAT)
            else:
                run(dd, name, x, rule=FLAT if name.startswith("arg") else PAIR)
            continue
        dim = rng.randrange(-ndim, ndim)
        if rng.random() < 0.5:
            run(dd, name, x, dim, rng.random() < 0.5)
        else:
            run(dd, name, x, dim=dim, keepdim=rng.random() < 0.5)

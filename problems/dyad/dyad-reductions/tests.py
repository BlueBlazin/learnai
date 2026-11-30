"""Tests for dyad-reductions, a lesson of the chain `dyad` (the computing group).

Every reduction is run on the same tensor in dyad and in PyTorch and compared on shape,
dtype, and values, and the result must be a new contiguous tensor that owns a storage of
exactly its elements, on the device of the tensor.

Tolerances. PyTorch sums float tensors in blocks (a cascade), not in the order of a simple
loop, so the two round differently on general values. The float test values here are
multiples of 0.125 between -3 and 3: every partial sum is then exact in float32, the
order does not matter, and `sum`, `amax`, `amin`, `all`, and `any` are compared exactly.
`mean` (a division) and `prod` are compared within `dc.tolerance` (2e-6 relative for
float32, 1e-12 for float64). Measured against PyTorch 2.15 on 3,000 tensors drawn the
way these cases draw them, `mean` never differed, and a float32 `prod` over every axis
differed by at most 3.5e-7 relative (4e-16 in float64). With three-decimal values, by
contrast, a float32 `sum` of 24 elements differed by up to 3.1e-6.

The kernel `reduce` is also called directly with `View` records over buffers of the
python device, and the whole destination buffer is compared with the fold done by
PyTorch's `index_add_` and `scatter_reduce_` on the same positions.

`dim` is an int, a tuple or list of ints, or None. Left out, as the statement's
Constraints say, are the inputs that PyTorch's reductions each treat in their own way
(the library follows PyTorch on them, and libraries/dyad/test_dyad.py tests that):
`prod` with anything but an int or no `dim`; `all` and `any` with an empty tuple or list; and `amax` and `amin` of a
tensor with no elements without a `dim` that names an axis. An int64 sum or product
outside the range of int64 wraps around, as in PyTorch, and is compared exactly.

Which case is written for which mutant:
    kernel_overwrites, kernel_reads_row_major         worked_example, reduce_kernel
    kernel_ignores_start_value                        reduce_kernel
    wrong_axis_when_sizes_agree                       dims_and_keepdim (the square shapes)
    keepdim_squeezes_every_one, keepdim_returns_a_view  dims_and_keepdim
    negative_dim_not_wrapped, repeated_dim_accepted   worked_example, dim_arguments
    mean_divides_by_numel, mean_of_integers           worked_example, dtypes_and_values
    sum_keeps_bool                                    dtypes_and_values
    amax_starts_at_zero                               dims_and_keepdim, dtypes_and_values
    amax_through_float32, kernel_does_not_wrap        dtypes_and_values
    zero_d_returns_self                               dims_and_keepdim
    reduces_on_the_host                               kernel_calls
"""

import itertools
import math
import random

import torch

from learnai.judge import case, check
from learnai.kit import dyadcheck as dc

NAMES = ("float32", "float64", "int64", "bool")

FOLD = (
    "a reduction folds every element of the tensor into the result element whose index "
    "agrees with it on the axes that are not reduced; the reduced axes are dropped, or "
    "kept with size 1 when keepdim is true"
)
KERNEL = (
    "the reduce kernel sets dst[i] = f(dst[i], src[i]) for every index i, walking each "
    "view by its own offset and strides; where dst has stride 0 many indices are one cell, "
    "which is read again at every step; only cells that dst covers change"
)
DIMS = (
    "dim is an int, a tuple or a list of ints, or None; None and an empty tuple or list "
    "mean every axis; a negative axis counts from the end; out of range raises IndexError "
    "and an axis named twice raises RuntimeError"
)
DTYPE = (
    "sum and prod keep a float dtype and compute bool and int64 in int64; mean needs a "
    "float tensor (RuntimeError otherwise); amax and amin keep the dtype; all and any "
    "give bool"
)
MEAN = "mean is the sum divided by the number of elements folded into each result element"
START = (
    "amax and amin have no start value: the fold starts from the elements at index 0 of "
    "the reduced axes, and a nan among the folded elements is the result"
)
EMPTY = (
    "over no elements sum is 0, prod is 1, mean is nan, all is True, and any is False; "
    "amax and amin raise IndexError for a reduced axis of size 0"
)
WRAP = (
    "an int64 result that int64 cannot hold wraps around, as in PyTorch: the reduce kernel "
    "stores _wrap_int64 of it, as the binary kernel does"
)
EXACT_INT = (
    "amax and amin keep the dtype of the tensor and fold in it: an int64 above 2**24 "
    "comes back exactly"
)
FRESH = (
    "a reduction returns a new contiguous tensor that owns a storage of exactly its "
    "elements, on the device of the tensor, and never the tensor itself"
)
COST = "a reduction is one reduce kernel call, and no element is read on the host"

# name -> compared exactly (see the module docstring)
REDUCTIONS = {"sum": True, "prod": False, "mean": False, "amax": True, "amin": True, "all": True, "any": True}
# Every axis has its own size, and a size of 1 appears in every position.
SHAPES = [(4,), (1,), (3, 5), (1, 5), (3, 1), (2, 3, 4), (1, 3, 4), (2, 1, 4), (2, 3, 1), ()]


def numbers(rng, n, dtype):
    """Test values: bools, integers from -3 to 3, floats that are multiples of 0.125."""
    if dtype == "bool":
        return [rng.random() < 0.6 for _ in range(n)]
    if dtype == "int64":
        return [rng.randint(-3, 3) for _ in range(n)]
    return [rng.randint(-24, 24) / 8 for _ in range(n)]


def make(dd, rng, shape, dtype, device=None, layout="plain"):
    """A (dyad, torch) pair of `shape`: contiguous, or a permuted stepped view with an offset."""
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


def rule_for(name, x, args, kwargs):
    """The sentence of the statement that a plain call of a reduction is most likely to break."""
    dim = kwargs.get("dim", args[0] if args else "absent")
    if name == "mean":
        return MEAN if x[1].dtype.is_floating_point else DTYPE
    if isinstance(dim, int) and dim < 0 or isinstance(dim, (tuple, list)) and any(d < 0 for d in dim):
        return DIMS
    return FOLD


def reduce(dd, name, x, *args, rule=None, what=None, **kwargs):
    """`x.name(*args, **kwargs)` in both libraries. Returns the pair, or None when both raise."""
    what = what or f"{written(name, args, kwargs)} with x = {text(x[1])}"
    chosen = rule
    rule = rule or rule_for(name, x, args, kwargs)
    result = dc.both(
        lambda: getattr(x[0], name)(*args, **kwargs), lambda: getattr(x[1], name)(*args, **kwargs), what, rule
    )
    if result is None:
        return None
    got, want = result
    if chosen is None and name in ("amax", "amin") and tuple(getattr(got, "shape", ())) == tuple(want.shape):
        # The axes were read correctly, so a wrong value is a wrong start of the fold.
        rule = START
    dc.check(got, want, what, dd=dd, exact=REDUCTIONS[name], rule=rule)
    check.that(got is not x[0], f"the result of {what}: expected a new tensor, got x itself; {FRESH}")
    check.that(
        got._storage is not x[0]._storage,
        f"shared storage after {what}: expected a new storage, got the storage of x; {FRESH}",
    )
    dc.check_fresh(got, what, FRESH)
    home = x[0]._storage.device
    check.that(
        got._storage.device is home,
        f"device after {what}: expected the device of x ({home.name}), got {got._storage.device.name}; {FRESH}",
    )
    return result


def record(view):
    return f"(offset {view.offset}, strides {tuple(view.strides)})"


def check_kernel(dd, op, dtype, shape, dst, src, rule=KERNEL):
    """`reduce(op, dst, src)` on raw views. `dst` and `src` are (flat values, offset, strides).

    The whole destination buffer is compared with PyTorch folding the same source
    elements into the same positions.
    """
    device = dd.PythonDevice()
    shape = tuple(shape)
    out = device.upload(list(dst[0]), dc.dyad_dtype(dd, dtype))
    data = device.upload(list(src[0]), dc.dyad_dtype(dd, dtype))
    dst_view = dd.View(out, dst[1], shape, tuple(dst[2]))
    src_view = dd.View(data, src[1], shape, tuple(src[2]))
    what = f"reduce({op!r}, dst, src) on {dtype} views of shape {shape}: dst {record(dst_view)}, src {record(src_view)}"
    try:
        returned = device.reduce(op, dst_view, src_view)
    except NotImplementedError:
        raise
    except Exception as error:  # noqa: BLE001
        check.that(False, f"{what}: raised {type(error).__name__}: {error}; {rule}")
    check.that(returned is None, f"{what}: a kernel returns None, got {returned!r}; {rule}")
    work = torch.int64 if dtype == "bool" else dc.torch_dtype(dtype)
    want = torch.tensor(list(dst[0]), dtype=work)
    values = torch.tensor(list(src[0]), dtype=work).as_strided(shape, tuple(src[2]), src[1]).reshape(-1)
    positions = torch.tensor(
        [dst[1] + sum(i * s for i, s in zip(index, dst[2], strict=True)) for index in itertools.product(*map(range, shape))],
        dtype=torch.int64,
    )
    if values.numel():
        if op == "add":
            want.index_add_(0, positions, values)
        else:
            how = {"mul": "prod", "maximum": "amax", "minimum": "amin", "logical_and": "amin", "logical_or": "amax"}[op]
            want.scatter_reduce_(0, positions, values, how, include_self=True)
    want = want.to(dc.torch_dtype(dtype)).tolist()
    got = device.download(out)
    check.that(
        repr(got) == repr(want),
        f"storage of dst after {what}: expected {want}, got {got}; {rule}",
        f"storage of dst before  {list(dst[0])}\nstorage of src         {list(src[0])}\n"
        f"positions dst visits   {positions.tolist()}\n",
    )
    check.that(
        repr(device.download(data)) == repr(torch.tensor(list(src[0]), dtype=dc.torch_dtype(dtype)).tolist()),
        f"storage of src after {what}: a kernel changes only dst; {rule}",
    )


@case("the statement's example: the walk of x.sum(dim=0), and the table of reductions", public=True)
def worked_example(ctx):
    dd = ctx.solution
    cells = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    # The kernel call of the example, and the destinations of sum(dim=1) and sum().
    check_kernel(dd, "add", "float32", (2, 3), ([0.0, 0.0, 0.0], 0, (0, 1)), (cells, 0, (3, 1)))
    check_kernel(dd, "add", "float32", (2, 3), ([0.0, 0.0], 0, (1, 0)), (cells, 0, (3, 1)))
    check_kernel(dd, "add", "float32", (2, 3), ([0.0], 0, (0, 0)), (cells, 0, (3, 1)))
    x = dc.pair(dd, [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    names = "with x = dd.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])"
    for name, args, kwargs in [
        ("sum", (), {"dim": 0}), ("sum", (), {"dim": 1, "keepdim": True}), ("sum", (), {}), ("sum", (-1,), {}),
        ("mean", (), {"dim": 0}), ("amax", (), {"dim": 1}), ("amin", (), {}), ("prod", (), {"dim": 1}),
    ]:  # fmt: skip
        reduce(dd, name, x, *args, what=f"{written(name, args, kwargs)} {names}", **kwargs)
    turned = (x[0].mT, x[1].mT)
    reduce(dd, "sum", turned, dim=0, what=f"x.mT.sum(dim=0) {names}")
    mask = (x[0] > 2, x[1] > 2)
    reduce(dd, "sum", mask, dim=0, rule=DTYPE, what=f"(x > 2).sum(dim=0) {names}")
    reduce(dd, "all", mask, dim=1, what=f"(x > 2).all(dim=1) {names}")
    none = (x[0][:0], x[1][:0])
    for name, dim in [("amax", 1), ("amax", 0), ("mean", 0), ("sum", 0)]:
        reduce(dd, name, none, dim=dim, rule=EMPTY, what=f"x[:0].{name}(dim={dim}) {names}")


@case("the kernel reduce on views with offsets, strides, stride 0, and start values", public=True)
def reduce_kernel(ctx):
    dd = ctx.solution
    cells = [float(p % 7) - 2.5 for p in range(24)]
    whole = [float(p) for p in range(1, 25)]
    nines = [9.0] * 12
    # A start value that is not 0, and cells of dst that the view does not cover.
    check_kernel(dd, "add", "float32", (2, 3), (nines, 2, (0, 4)), (cells, 0, (3, 1)))
    check_kernel(dd, "add", "float64", (2, 3), (nines, 5, (3, 0)), (cells, 1, (1, 2)))
    check_kernel(dd, "add", "float32", (3, 2), (nines, 11, (0, 0)), (cells, 4, (2, 7)))
    # The source is walked by its own strides: transposed, stepped, expanded.
    check_kernel(dd, "add", "float32", (3, 2), ([0.0] * 3, 0, (1, 0)), (cells, 0, (1, 3)))
    check_kernel(dd, "add", "float32", (3, 2), ([0.0] * 2, 0, (0, 1)), (cells, 3, (8, 2)))
    check_kernel(dd, "add", "float32", (3, 2), ([0.0] * 2, 0, (0, 1)), (cells, 5, (0, 1)))
    # Every operation, on three axes with the middle one reduced.
    for op, dtype, start in [("add", "int64", 0), ("mul", "int64", 1), ("maximum", "float32", -9.0),
                             ("minimum", "float32", 9.0), ("mul", "float64", 1.0), ("maximum", "int64", 2),
                             ("minimum", "int64", -1)]:  # fmt: skip
        flat = [int(v) for v in cells] if dtype == "int64" else cells
        blank = [start] * 10
        check_kernel(dd, op, dtype, (2, 3, 4), (blank, 1, (4, 0, 1)), (flat, 0, (12, 4, 1)))
        check_kernel(dd, op, dtype, (2, 3, 4), (blank, 0, (0, 2, 0)), (flat, 0, (1, 2, 6)))
    flags = [True, False, True, True, True, False, True, True, False, False, True, True]
    for op, start in [("logical_and", True), ("logical_or", False), ("logical_and", False), ("logical_or", True)]:
        check_kernel(dd, op, "bool", (3, 4), ([start] * 5, 1, (1, 0)), (flags, 0, (4, 1)))
        check_kernel(dd, op, "bool", (3, 4), ([start] * 5, 0, (0, 1)), (flags, 0, (4, 1)))
    # No stride 0: every index has a cell of its own, and each is folded once.
    check_kernel(dd, "add", "float32", (2, 3), (whole[:8], 1, (3, 1)), (cells, 2, (1, 2)))
    check_kernel(dd, "mul", "float32", (2, 3), ([2.0] * 6, 0, (1, 2)), (whole, 0, (3, 1)))
    # One element, and none.
    check_kernel(dd, "add", "float32", (), (nines, 7, ()), (whole, 5, ()))
    check_kernel(dd, "maximum", "float32", (1, 1), (nines, 7, (0, 3)), (whole, 20, (5, 0)))
    check_kernel(dd, "add", "float32", (2, 0), (nines, 3, (0, 1)), (whole, 1, (1, 4)))
    check_kernel(dd, "add", "float32", (0, 3), (nines, 3, (0, 1)), (whole, 1, (1, 4)))


def dim_forms(rng, ndim):
    """Ways to name axes of a tensor with `ndim` axes: ints of both signs, tuples, a list."""
    forms = []
    for axis in range(ndim):
        forms.append(axis if rng.random() < 0.5 else axis - ndim)
    for size in range(2, ndim + 1):
        axes = rng.sample(range(ndim), size)
        forms.append(tuple(a if rng.random() < 0.5 else a - ndim for a in axes))
    if ndim:
        forms.append([rng.randrange(ndim)])
        forms.append((rng.randrange(ndim),))
    return forms


def calls_for(rng, name, x, forms):
    """(args, kwargs) for one reduction: every dim form with and without keepdim, spelled both ways."""
    out = [((), {})]
    if name not in ("sum", "prod", "mean"):
        out.append(((), {"keepdim": True}))
    if name != "prod":
        out += [((None,), {}), ((), {"dim": None, "keepdim": True})]
    if name not in ("prod", "all", "any"):
        out += [(((),), {}), (((), True), {}), (([],), {})]
    for form in forms:
        if name == "prod" and not isinstance(form, int):
            continue
        keep = rng.random() < 0.5
        out.append(((form,), {}) if keep else ((), {"dim": form}))
        out.append(((form, True), {}) if not keep else ((), {"dim": form, "keepdim": True}))
    return out


@case("every reduction over one axis, several, all, with and without keepdim, on strided tensors", public=True)
def dims_and_keepdim(ctx):
    dd = ctx.solution
    rng = random.Random(ctx.seed)
    for name in REDUCTIONS:
        for dtype in NAMES:
            # Every shape in float32, and four of them in the other dtypes.
            for shape in SHAPES if dtype == "float32" else [(3, 5), (2, 1, 4), (1,), ()]:
                x = make(dd, rng, shape, dtype, layout=rng.choice(["plain", "strided", "strided"]))
                for args, kwargs in calls_for(rng, name, x, dim_forms(rng, len(shape))):
                    reduce(dd, name, x, *args, **kwargs)
    # Two axes of one size: only the strides of the destination tell them apart.
    for shape in [(3, 3), (2, 3, 3), (4, 2, 4)]:
        for name in REDUCTIONS:
            x = make(dd, rng, shape, "float32" if name in ("mean", "prod") else rng.choice(NAMES))
            for dim in range(len(shape)):
                reduce(dd, name, x, dim)
                reduce(dd, name, x, dim - len(shape), True)
    # Axes of size 1 that are not reduced stay, with keepdim and without.
    x = make(dd, rng, (1, 3, 1, 4), "float32")
    for dim in (0, 1, 2, 3, (1, 3), (0, 2), (1, 2)):
        for name in ("sum", "amax", "all", "mean"):
            reduce(dd, name, x, dim)
            reduce(dd, name, x, dim, True)
    # An expanded tensor: many indices of the source are one cell, too.
    row = make(dd, rng, (4,), "float32")
    e = (row[0].expand(3, 4), row[1].expand(3, 4))
    for name in REDUCTIONS:
        reduce(dd, name, e, 0)
        reduce(dd, name, e, 1, True)
        reduce(dd, name, e)


@case("the dtype of each result, nan and inf, and what mean refuses", public=True)
def dtypes_and_values(ctx):
    dd = ctx.solution
    rng = random.Random(ctx.seed)
    data = [[2, 0, 3], [1, 1, 1]]
    for dtype in NAMES:
        x = dc.pair(dd, data, dtype)
        for name in REDUCTIONS:
            rule = MEAN if name == "mean" and dtype.startswith("float") else DTYPE
            what = f"{{}} with the {dtype} tensor x = [[2, 0, 3], [1, 1, 1]]"
            ran = reduce(dd, name, x, rule=rule, what=what.format(f"x.{name}()"))
            reduce(dd, name, x, 1, rule=rule, what=what.format(f"x.{name}(1)"))
            reduce(dd, name, x, 0, True, rule=rule, what=what.format(f"x.{name}(0, True)"))
            check.that((ran is None) is (name == "mean" and not dtype.startswith("float")), f"the test is wrong about {name} of {dtype}")
    # A mean over two of three axes, and over one axis that is not the last.
    x = make(dd, rng, (2, 3, 4), "float64", layout="strided")
    for dim in (0, 1, (0, 2), (1, 2), (0, 1, 2)):
        reduce(dd, "mean", x, dim, rule=MEAN)
        reduce(dd, "mean", x, dim, True, rule=MEAN)
    # Maxima of negative numbers, and minima of positive ones.
    low = dc.pair(dd, [[-3.0, -1.5, -2.0], [-0.5, -4.0, -0.25]])
    high = dc.pair(dd, [[3, 1, 2], [5, 4, 6]], "int64")
    for x, shown in [(low, "[[-3.0, -1.5, -2.0], [-0.5, -4.0, -0.25]]"), (high, "[[3, 1, 2], [5, 4, 6]]")]:
        for name in ("amax", "amin"):
            for args in [(), (0,), (1,), ((0, 1), True)]:
                reduce(dd, name, x, *args, rule=START, what=f"{written(name, args, {})} with x = {shown}")
    # nan and inf.
    nan, inf = float("nan"), float("inf")
    odd = dc.pair(dd, [[1.0, nan, 3.0], [nan, 1.0, nan], [1.0, 2.0, 3.0], [inf, -inf, 1.0], [nan, inf, 0.0]])
    for name in REDUCTIONS:
        for args in [(1,), (0,), ()]:
            what = f"{written(name, args, {})} with x = [[1, nan, 3], [nan, 1, nan], [1, 2, 3], [inf, -inf, 1], [nan, inf, 0]]"
            reduce(dd, name, odd, *args, rule=START, what=what)
    zeros = dc.pair(dd, [[0.0, -0.0], [0.0, nan]])
    for name in ("all", "any"):
        reduce(dd, name, zeros, 1, what=f"x.{name}(1) with x = [[0.0, -0.0], [0.0, nan]]")
    # Integers that float32 cannot hold: amax and amin fold in int64.
    wide = dc.pair(dd, [[2**24 + 1, 3, -(2**53) - 1], [2**62 + 1, -(2**24) - 1, 0]], "int64")
    shown = "with the int64 tensor x = [[2**24 + 1, 3, -2**53 - 1], [2**62 + 1, -2**24 - 1, 0]]"
    for name in ("amax", "amin"):
        for args in [(), (0,), (1,), ((0, 1), True)]:
            reduce(dd, name, wide, *args, rule=EXACT_INT, what=f"{written(name, args, {})} {shown}")
    # int64 sums and products that do not fit wrap around, in the kernel and through it.
    huge = dc.pair(dd, [[2**62, 2**62, 2**62], [2**62, 4, 3]], "int64")
    shown = "with the int64 tensor x = [[2**62, 2**62, 2**62], [2**62, 4, 3]]"
    for name in ("sum", "prod"):
        for args in [(), (0,), (1,)]:
            reduce(dd, name, huge, *args, rule=WRAP, what=f"{written(name, args, {})} {shown}")
    top = 2**63 - 1
    check_kernel(dd, "add", "int64", (2, 2), ([0, 0], 0, (0, 1)), ([top, 5, 1, -7], 0, (2, 1)), WRAP)
    check_kernel(dd, "mul", "int64", (3,), ([1], 0, (0,)), ([2**62, 4, 3], 0, (1,)), WRAP)


@case("tensors with no elements and axes of size 0", public=True)
def empty(ctx):
    dd = ctx.solution
    for shape in [(0,), (0, 3), (2, 0), (2, 0, 3)]:
        for dtype in NAMES if shape == (0, 3) else ("float32",):
            x = dc.random_pair(dd, random.Random(0), shape, dtype)
            forms = [*range(len(shape)), tuple(range(len(shape))), -1]
            if len(shape) > 1:
                forms.append((0, -1))
            for name in REDUCTIONS:
                what = f"x.{name}({{}}) with x = dd.zeros{shape} of dtype {dtype}"
                if name not in ("amax", "amin"):
                    # Without an axis PyTorch's amax and amin raise another error: left out.
                    reduce(dd, name, x, rule=EMPTY, what=what.format(""))
                if name in ("sum", "mean"):
                    reduce(dd, name, x, (), rule=EMPTY, what=what.format("()"))
                if name not in ("prod", "amax", "amin"):
                    reduce(dd, name, x, None, True, rule=EMPTY, what=what.format("None, True"))
                for form in forms:
                    if name == "prod" and not isinstance(form, int):
                        continue
                    reduce(dd, name, x, form, rule=EMPTY, what=what.format(repr(form)))
                    reduce(dd, name, x, form, True, rule=EMPTY, what=what.format(f"{form!r}, True"))


@case("dim: negative axes, 0-d tensors, an axis named twice or out of range", public=True)
def dim_arguments(ctx):
    dd = ctx.solution
    rng = random.Random(ctx.seed)
    x = make(dd, rng, (2, 3, 4), "float32")
    for name in REDUCTIONS:
        if name != "prod":
            for dim in [(0, 0), (0, -3), (1, 2, -1), [2, 2]]:
                ran = reduce(dd, name, x, dim, rule=DIMS)
                check.that(ran is None, f"the test is wrong: PyTorch accepts {name}({dim})")
            for dim in [(-1, 0), (2, -3), [-2], (-3, -2, -1)]:
                reduce(dd, name, x, dim, rule=DIMS)
                reduce(dd, name, x, dim=dim, keepdim=True, rule=DIMS)
        for dim in [3, -4, 7]:
            ran = reduce(dd, name, x, dim, rule=DIMS)
            check.that(ran is None, f"the test is wrong: PyTorch accepts {name}({dim})")
            if name != "prod":
                reduce(dd, name, x, (0, dim), rule=DIMS)
    # sum, prod, and mean take keepdim only together with dim.
    alone = "sum, prod, and mean raise TypeError for a keepdim that is passed without dim, as in PyTorch; the default of both is _NO_DIM"
    for name in ("sum", "prod", "mean"):
        for keepdim in (True, False):
            ran = reduce(dd, name, x, keepdim=keepdim, rule=alone)
            check.that(ran is None, f"the test is wrong: PyTorch accepts {name}(keepdim={keepdim})")
        reduce(dd, name, x, None, True, rule=alone) if name != "prod" else None
        reduce(dd, name, x, dim=1, keepdim=False, rule=alone)
    # A 0-d tensor has no axis: 0 and -1 are accepted and nothing else.
    for dtype in ("float32", "int64", "bool"):
        scalar = dc.pair(dd, 3, dtype) if dtype != "float32" else dc.pair(dd, -2.5, dtype)
        for name in REDUCTIONS:
            for args in [(), (0,), (-1,), (0, True), (-1, True), (1,), (-2,)]:
                reduce(dd, name, scalar, *args, rule=DIMS)
            if name != "prod":
                for args in [((0,),), ((-1,), True), ((0, 0),), ((0, -1),), ((1,),)]:
                    reduce(dd, name, scalar, *args, rule=DIMS)
            if name not in ("prod", "all", "any"):
                reduce(dd, name, scalar, (), rule=DIMS)


@case("on a device that counts calls: one reduce call, and no element read on the host")
def kernel_calls(ctx):
    dd = ctx.solution
    device = dc.counting_device(dd)
    rng = random.Random(ctx.seed)
    x = make(dd, rng, (2, 3, 4), "float32", device, layout="strided")
    i = make(dd, rng, (3, 4), "int64", device)
    for what, source, name, args in [
        ("x.sum()", x, "sum", ()), ("x.sum(1)", x, "sum", (1,)), ("x.sum((0, 2), True)", x, "sum", ((0, 2), True)),
        ("x.prod(2)", x, "prod", (2,)), ("x.mean(0)", x, "mean", (0,)), ("x.mean()", x, "mean", ()),
        ("x.amax(1)", x, "amax", (1,)), ("x.amax()", x, "amax", ()), ("x.amin((0, 1))", x, "amin", ((0, 1),)),
        ("x.all(2)", x, "all", (2,)), ("x.any()", x, "any", ()), ("i.sum(0)", i, "sum", (0,)),
        ("i.amax(1)", i, "amax", (1,)), ("i.all()", i, "all", ()),
    ]:  # fmt: skip
        device.reset()
        got = getattr(source[0], name)(*args)
        calls = dict(device.calls)
        host = {key: calls.get(key, 0) for key in ("read", "write", "download")}
        check.that(
            calls.get("reduce", 0) == 1 and not any(host.values()),
            f"device calls during {what}: expected one reduce call and no read, write, or download, "
            f"got reduce {calls.get('reduce', 0)} and {host}; {COST}",
            f"{what}\n  all calls  {calls}\n",
        )
        check.that(
            isinstance(got, dd.Tensor) and got._storage.device is device,
            f"device after {what}: expected the device of the tensor (counting); {FRESH}",
        )
        dc.check(got, getattr(source[1], name)(*args), f"{what} on the counting device", exact=REDUCTIONS[name], rule=FOLD)


@case("every reduction on a device with opaque buffers")
def devices(ctx):
    dd = ctx.solution
    device = dc.opaque_device(dd)
    rng = random.Random(ctx.seed)
    for dtype in NAMES:
        x = make(dd, rng, (2, 3, 4), dtype, device, layout="strided")
        for name in REDUCTIONS:
            for args in [(), (1,), (-1, True)] + ([] if name == "prod" else [((0, 2),)]):
                reduce(dd, name, x, *args)


@case("seeded random reductions of strided, expanded, and sliced tensors")
def random_cases(ctx):
    dd = ctx.solution
    rng = random.Random(ctx.seed)
    shapes = [*SHAPES[:-1], (2, 3, 4, 5), (5, 1, 2), (0, 3), (2, 0, 4)]
    for _ in range(150):
        shape = rng.choice(shapes)
        name = rng.choice(list(REDUCTIONS))
        dtype = rng.choice(NAMES)
        if name == "prod" and math.prod(shape) > 30:
            shape = (2, 3, 4)
        if 0 in shape:
            x = dc.random_pair(dd, rng, shape, dtype)
        else:
            x = make(dd, rng, shape, dtype, layout=rng.choice(["plain", "strided"]))
        if name != "prod" and rng.random() < 0.2:
            x = (x[0].expand(2, *shape), x[1].expand(2, *shape))
        elif rng.random() < 0.2:
            x = (x[0][..., ::2], x[1][..., ::2])
        ndim = x[1].dim()
        forms = dim_forms(rng, ndim)
        if name == "prod":
            forms = [form for form in forms if isinstance(form, int)]
        empty_fold = name in ("amax", "amin") and x[1].numel() == 0
        if not forms or (rng.random() < 0.15 and not empty_fold):
            reduce(dd, name, x)
            continue
        form = rng.choice(forms)
        if rng.random() < 0.5:
            reduce(dd, name, x, form, rng.random() < 0.5)
        else:
            reduce(dd, name, x, dim=form, keepdim=rng.random() < 0.5)

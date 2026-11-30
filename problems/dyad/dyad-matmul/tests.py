"""Tests for dyad-matmul, a lesson of the chain `dyad` (the computing group).

Every product is run on the same operands in dyad and in PyTorch, spelled three ways
(`a @ b`, `a.matmul(b)`, `dd.matmul(a, b)`), and compared on shape, dtype, and values.
The result must be a new contiguous tensor that owns a storage of exactly its elements,
on the device of the operands.

Tolerances. Float test values are multiples of 0.25 between -2 and 2, so every product
and every partial sum is exact in float32 and the order of the additions does not
matter (PyTorch's BLAS adds in another order than a simple loop). Float results are
still compared within `dc.tolerance` (2e-6 relative for float32, 1e-12 for float64);
int64 results are compared exactly, including sums that wrap around.

The kernel `matmul` is also called directly with `View` records over buffers of the
python device, and the whole destination buffer is compared with `torch.bmm` on the same
records.

Which case is written for which mutant:
    kernel_reads_a_row_major, kernel_writes_dst_row_major   worked_example, kernel
    kernel_batch_is_contiguous                              kernel, batches
    kernel_adds_into_dst, kernel_does_not_wrap              kernel
    batch_axes_not_broadcast                                batches
    vector_result_keeps_its_axis, squeezes_every_one        vectors
    inner_sizes_not_checked, promotes_dtypes, accepts_bool  errors
    operator_raises_for_other_types, operands_not_checked   errors
    result_is_a_view                                        worked_example, batches
    copies_operands, one_kernel_call_per_batch              kernel_calls
"""

import itertools
import math
import random

import torch

from learnai.judge import case, check
from learnai.kit import dyadcheck as dc

KERNEL = (
    "the matmul kernel sets dst[t, i, j] to the sum over k of a[t, i, k] * b[t, k, j], "
    "reading each of the three views through its own offset and strides (any stride may "
    "be 0, also the batch stride); it writes every cell of dst and no other cell"
)
PRODUCT = (
    "the last two axes of each operand are a matrix, (n, m) and (m, p); the result has the "
    "broadcast batch shape followed by (n, p)"
)
VECTOR = (
    "a 1-D left operand is one row (1, m) and a 1-D right operand one column (m, 1); the "
    "axis that was added, and only that axis, is dropped from the result"
)
BATCH = (
    "the batch axes (all but the last two) broadcast against each other like the operands "
    "of +; the matrix axes take no part in the broadcast"
)
DTYPE = (
    "matmul does not promote: both operands have one dtype, which is the dtype of the "
    "result; two dtypes raise RuntimeError, and so do bool operands (PyTorch's "
    "NotImplementedError with a message is a RuntimeError)"
)
ERRORS = (
    "matmul raises RuntimeError for a 0-d operand, for inner sizes that differ (m of the "
    "left, m of the right), and for batch shapes that do not broadcast"
)
TENSORS = (
    "dd.matmul and x.matmul raise TypeError for an operand that is not a tensor; "
    "x.__matmul__(v) returns NotImplemented for such a v, so that Python can try "
    "v.__rmatmul__ and raises TypeError itself when there is none"
)
WRAP = "an int64 sum that int64 cannot hold wraps around, as in PyTorch: the kernel stores _wrap_int64 of it"
FRESH = (
    "matmul returns a new contiguous tensor that owns a storage of exactly its elements "
    "(`_base` is None), on the device of the operands"
)
COST = (
    "every product is one matmul kernel call and no element is read on the host; an "
    "operand is copied only when reshape cannot fold its expanded batch axes into one as "
    "a view, and never because it is not contiguous"
)

# (left, right): every axis has its own size where the product allows it.
SHAPES = [
    ((3,), (3,)), ((2, 3), (3,)), ((3,), (3, 4)), ((2, 3), (3, 4)), ((5, 2, 3), (5, 3, 4)),
    ((5, 1, 2, 3), (4, 3, 6)), ((3,), (5, 3, 4)), ((5, 2, 3), (3,)), ((2, 3), (5, 3, 4)),
    ((5, 2, 3), (3, 4)), ((1, 2, 3), (5, 3, 1)), ((2, 1, 3), (3, 1)), ((4, 1, 2, 3), (1, 5, 3, 2)),
]  # fmt: skip


def numbers(rng, n, dtype):
    """Test values: integers from -3 to 3, floats that are multiples of 0.25."""
    if dtype == "bool":
        return [rng.random() < 0.5 for _ in range(n)]
    if dtype == "int64":
        return [rng.randint(-3, 3) for _ in range(n)]
    return [rng.randint(-8, 8) / 4 for _ in range(n)]


def make(dd, rng, shape, dtype="float32", device=None, layout="plain"):
    build = dc.random_pair if layout == "plain" else dc.strided_pair
    return build(dd, rng, tuple(shape), dtype, device, draw=numbers)


def text(x):
    name = str(x.dtype).removeprefix("torch.")
    if x.dim() == 0:
        return f"a 0-d {name} tensor"
    return f"({name}, shape {tuple(x.shape)}, strides {tuple(x.stride())}, offset {x.storage_offset()})"


SPELLINGS = {
    "a @ b": (lambda dd, a, b: a @ b, lambda a, b: a @ b),
    "a.matmul(b)": (lambda dd, a, b: a.matmul(b), lambda a, b: a.matmul(b)),
    "dd.matmul(a, b)": (lambda dd, a, b: dd.matmul(a, b), lambda a, b: torch.matmul(a, b)),
}


def rule_for(a, b):
    if a.dim() == 1 or b.dim() == 1:
        return VECTOR
    return BATCH if a.dim() > 2 or b.dim() > 2 else PRODUCT


def product(dd, a, b, spelling="a @ b", rule=None, what=None):
    """One product in both libraries. Returns the pair, or None when both raise."""
    what = what or f"{spelling} with a = {text(a[1])}, b = {text(b[1])}"
    rule = rule or rule_for(a[1], b[1])
    ours, theirs = SPELLINGS[spelling]
    result = dc.both(lambda: ours(dd, a[0], b[0]), lambda: theirs(a[1], b[1]), what, rule)
    if result is None:
        return None
    got, want = result
    dc.check(got, want, what, dd=dd, rule=rule)
    for name, operand in (("a", a[0]), ("b", b[0])):
        check.that(
            got is not operand and got._storage is not operand._storage,
            f"shared storage after {what}: expected a new storage, got the storage of {name}; {FRESH}",
        )
    dc.check_fresh(got, what, FRESH)
    home = a[0]._storage.device
    check.that(
        got._storage.device is home,
        f"device after {what}: expected the device of the operands ({home.name}), got {got._storage.device.name}; {FRESH}",
    )
    return result


def every_spelling(dd, a, b, rule=None, shown=None):
    for spelling in SPELLINGS:
        product(dd, a, b, spelling, rule, f"{spelling} with {shown}" if shown else None)


def record(view):
    return f"(offset {view.offset}, strides {tuple(view.strides)})"


def check_kernel(dd, dtype, sizes, dst, a, b, rule=KERNEL):
    """`matmul(dst, a, b)` on raw views. `sizes` is (B, n, m, p); each view is (flat, offset, strides).

    The whole destination buffer is compared with `torch.bmm` on the same records.
    """
    batches, n, m, p = sizes
    device = dd.PythonDevice()
    kind = dc.dyad_dtype(dd, dtype)
    out, left, right = (device.upload(list(v[0]), kind) for v in (dst, a, b))
    views = [
        dd.View(out, dst[1], (batches, n, p), tuple(dst[2])),
        dd.View(left, a[1], (batches, n, m), tuple(a[2])),
        dd.View(right, b[1], (batches, m, p), tuple(b[2])),
    ]
    what = (
        f"matmul(dst, a, b) on {dtype} views: a {(batches, n, m)} {record(views[1])}, "
        f"b {(batches, m, p)} {record(views[2])}, dst {(batches, n, p)} {record(views[0])}"
    )
    try:
        returned = device.matmul(*views)
    except NotImplementedError:
        raise
    except Exception as error:  # noqa: BLE001
        check.that(False, f"{what}: raised {type(error).__name__}: {error}; {rule}")
    check.that(returned is None, f"{what}: a kernel returns None, got {returned!r}; {rule}")
    kind_t = dc.torch_dtype(dtype)
    ta = torch.tensor(list(a[0]), dtype=kind_t).as_strided((batches, n, m), tuple(a[2]), a[1])
    tb = torch.tensor(list(b[0]), dtype=kind_t).as_strided((batches, m, p), tuple(b[2]), b[1])
    values = torch.bmm(ta, tb)
    want = list(dst[0])
    positions = []
    for t, i, j in itertools.product(range(batches), range(n), range(p)):
        position = dst[1] + t * dst[2][0] + i * dst[2][1] + j * dst[2][2]
        positions.append(position)
        want[position] = values[t, i, j].item()
    got = device.download(out)
    same = len(got) == len(want) and all(dc._same(g, w, dc.tolerance(dtype)) for g, w in zip(got, want, strict=False))
    check.that(
        same,
        f"storage of dst after {what}: expected {want}, got {got}; {rule}",
        f"storage of dst before  {list(dst[0])}\nstorage of a           {list(a[0])}\n"
        f"storage of b           {list(b[0])}\npositions dst covers   {positions}\n",
    )
    for name, buffer, before in (("a", left, a[0]), ("b", right, b[0])):
        check.that(
            device.download(buffer) == torch.tensor(list(before), dtype=kind_t).tolist(),
            f"storage of {name} after {what}: a kernel changes only dst; {rule}",
        )


@case("the statement's example: the kernel call of a 2-D product, and the table of shapes", public=True)
def worked_example(ctx):
    dd = ctx.solution
    a_cells = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    b_cells = [1.0, 0.0, 0.0, 1.0, 2.0, -1.0]
    # A @ B as the kernel sees it, and A.mT read through its strides.
    check_kernel(dd, "float32", (1, 2, 3, 2), ([9.0] * 4, 0, (4, 2, 1)), (a_cells, 0, (6, 3, 1)), (b_cells, 0, (6, 2, 1)))
    check_kernel(dd, "float32", (1, 3, 2, 3), ([9.0] * 9, 0, (9, 3, 1)), (a_cells, 0, (6, 1, 3)), (a_cells, 0, (6, 3, 1)))
    # A.expand(4, 2, 3) @ B: one matrix under four batch indices, on both sides.
    check_kernel(dd, "float32", (4, 2, 3, 2), ([9.0] * 16, 0, (4, 2, 1)), (a_cells, 0, (0, 3, 1)), (b_cells, 0, (0, 2, 1)))
    a = dc.pair(dd, [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    b = dc.pair(dd, [[1.0, 0.0], [0.0, 1.0], [2.0, -1.0]])
    v = dc.pair(dd, [1.0, 0.0, -1.0])
    names = "A = [[1, 2, 3], [4, 5, 6]], B = [[1, 0], [0, 1], [2, -1]], v = [1, 0, -1]"
    for label, left, right in [
        ("A @ B", a, b), ("A @ v", a, v), ("v @ B", v, b), ("v @ v", v, v), ("B @ A", b, a),
        ("A.mT @ A", (a[0].mT, a[1].mT), a), ("A @ A.mT", a, (a[0].mT, a[1].mT)),
        ("A.expand(4, 2, 3) @ B", (a[0].expand(4, 2, 3), a[1].expand(4, 2, 3)), b),
        ("A @ B.expand(4, 3, 2)", a, (b[0].expand(4, 3, 2), b[1].expand(4, 3, 2))),
        ("A[None] @ v", (a[0][None], a[1][None]), v),
    ]:  # fmt: skip
        for spelling in SPELLINGS:
            written = label if spelling == "a @ b" else f"{label}, spelled {spelling}"
            product(dd, left, right, spelling, what=f"{written}, with {names}")


@case("the kernel matmul on views with offsets, strides, a batch stride of 0, and sizes of 0", public=True)
def kernel(ctx):
    dd = ctx.solution
    cells = [float(q % 5) - 1.5 for q in range(40)]
    other = [float((3 * q) % 7) / 2 - 1.0 for q in range(40)]
    nines = [9.0] * 30
    plain = dd._contiguous_strides
    for dtype in ("float32", "float64", "int64"):
        x = [int(2 * v) for v in cells] if dtype == "int64" else cells
        y = [int(2 * v) for v in other] if dtype == "int64" else other
        blank = [9] * 30 if dtype == "int64" else nines
        # Contiguous operands, two batches: B=2, n=2, m=3, p=4.
        check_kernel(dd, dtype, (2, 2, 3, 4), (blank, 0, plain((2, 2, 4))), (x, 0, plain((2, 2, 3))), (y, 0, plain((2, 3, 4))))
        # a transposed (strides (6, 1, 2)), b stepped with an offset.
        check_kernel(dd, dtype, (2, 2, 3, 4), (blank, 0, (8, 4, 1)), (x, 1, (6, 1, 2)), (y, 3, (13, 4, 1)))
        # b transposed, a with an offset.
        check_kernel(dd, dtype, (2, 2, 3, 4), (blank, 0, (8, 4, 1)), (x, 5, (6, 3, 1)), (y, 0, (12, 1, 3)))
        # A batch stride of 0: one matrix under every batch index (an expanded operand).
        check_kernel(dd, dtype, (3, 2, 3, 2), (blank, 0, (4, 2, 1)), (x, 2, (0, 3, 1)), (y, 0, (6, 2, 1)))
        check_kernel(dd, dtype, (3, 2, 3, 2), (blank, 0, (4, 2, 1)), (x, 0, (6, 3, 1)), (y, 4, (0, 2, 1)))
        # A matrix stride of 0: a row repeated, a column repeated.
        check_kernel(dd, dtype, (1, 2, 3, 2), (blank, 0, (4, 2, 1)), (x, 0, (6, 0, 1)), (y, 0, (6, 1, 0)))
        # dst is written through its own record: an offset, a transposed layout, cells left alone.
        check_kernel(dd, dtype, (2, 2, 3, 4), (blank, 3, (8, 1, 2)), (x, 0, (6, 3, 1)), (y, 0, (12, 4, 1)))
        check_kernel(dd, dtype, (2, 2, 3, 2), (blank, 1, (14, 7, 3)), (x, 0, (6, 3, 1)), (y, 0, (6, 2, 1)))
        # Sizes of 1 on each axis.
        check_kernel(dd, dtype, (1, 1, 3, 1), (blank, 4, (5, 5, 5)), (x, 1, (2, 2, 2)), (y, 2, (1, 3, 1)))
        check_kernel(dd, dtype, (2, 3, 1, 2), (blank, 0, (6, 2, 1)), (x, 0, (3, 1, 1)), (y, 0, (2, 2, 1)))
        # m = 0: every sum is empty, so every cell of dst becomes 0. B, n, or p = 0: nothing is written.
        check_kernel(dd, dtype, (2, 2, 0, 3), (blank, 1, (6, 3, 1)), (x, 0, (1, 1, 1)), (y, 0, (1, 1, 1)))
        check_kernel(dd, dtype, (0, 2, 3, 2), (blank, 0, (4, 2, 1)), (x, 0, (6, 3, 1)), (y, 0, (6, 2, 1)))
        check_kernel(dd, dtype, (2, 0, 3, 2), (blank, 0, (1, 2, 1)), (x, 0, (1, 3, 1)), (y, 0, (6, 2, 1)))
        check_kernel(dd, dtype, (2, 2, 3, 0), (blank, 0, (1, 1, 1)), (x, 0, (6, 3, 1)), (y, 0, (1, 1, 1)))
    # int64 sums that do not fit wrap around.
    big = 2**62
    check_kernel(dd, "int64", (1, 2, 2, 2), ([0] * 4, 0, (4, 2, 1)), ([big, 3, 5, -big], 0, (4, 2, 1)), ([big, 3, 5, -big], 0, (4, 2, 1)), WRAP)
    check_kernel(dd, "int64", (1, 1, 3, 1), ([7], 0, (1, 1, 1)), ([big, big, big], 0, (3, 3, 1)), ([2, 2, 2], 0, (3, 1, 1)), WRAP)


@case("matrix products, and batches that broadcast, on contiguous and strided operands", public=True)
def batches(ctx):
    dd = ctx.solution
    rng = random.Random(ctx.seed)
    for left, right in SHAPES:
        for dtype in ("float32", "float64", "int64"):
            plain = [make(dd, rng, shape, dtype) for shape in (left, right)]
            strided = [make(dd, rng, shape, dtype, layout="strided") for shape in (left, right)]
            every_spelling(dd, *plain)
            product(dd, *strided)
            product(dd, plain[0], strided[1])
            product(dd, strided[0], plain[1])
    # Operands that are already expanded, and batch axes of size 1 on both sides.
    a, b = make(dd, rng, (1, 3)), make(dd, rng, (3, 1))
    for (x, tx), (y, ty) in [
        ((a[0].expand(5, 2, 3), a[1].expand(5, 2, 3)), (b[0].expand(3, 4), b[1].expand(3, 4))),
        ((a[0].expand(2, 3), a[1].expand(2, 3)), (b[0].expand(5, 3, 4), b[1].expand(5, 3, 4))),
    ]:
        product(dd, (x, tx), (y, ty))
    # Two square matrices that are not symmetric: the operands must not be swapped or transposed.
    a, b = make(dd, rng, (4, 3, 3)), make(dd, rng, (3, 3))
    product(dd, a, b, rule=PRODUCT)
    product(dd, b, a, rule=PRODUCT)
    product(dd, (a[0].mT, a[1].mT), b, rule=PRODUCT)


@case("1-D operands: a row on the left, a column on the right, and which axis the result drops", public=True)
def vectors(ctx):
    dd = ctx.solution
    rng = random.Random(ctx.seed)
    for left, right in [
        ((3,), (3,)), ((1,), (1,)), ((2, 3), (3,)), ((3,), (3, 4)), ((3,), (5, 3, 4)), ((5, 2, 3), (3,)),
        # Axes of size 1 that belong to the operands stay in the result.
        ((1, 3), (3,)), ((3,), (3, 1)), ((1, 3), (3, 1)), ((1, 1, 3), (3,)), ((3,), (1, 3, 1)), ((1,), (1, 1)),
        ((1, 1), (1,)), ((4, 1, 3), (3,)), ((3,), (2, 1, 3, 1)), ((2, 1, 1, 3), (3,)),
    ]:  # fmt: skip
        for dtype in ("float32", "int64"):
            for layout in ("plain", "strided"):
                a = make(dd, rng, left, dtype, layout=layout)
                b = make(dd, rng, right, dtype, layout=layout)
                every_spelling(dd, a, b, VECTOR)


@case("errors: sizes that do not match, 0-d operands, two dtypes, bool, and an operand that is not a tensor", public=True)
def errors(ctx):
    dd = ctx.solution
    rng = random.Random(ctx.seed)
    bad = [
        ((3,), (4,)), ((2, 3), (4, 2)), ((2, 3), (4,)), ((2,), (4, 3)), ((5, 2, 3), (5, 4, 2)), ((2, 3), (2, 3)),
        ((5, 2, 3), (4, 3, 2)), ((5, 2, 3), (4,)), ((2, 5, 2, 3), (3, 1, 3, 6)), ((3, 2), (5, 3, 2)),
        ((), (3,)), ((3,), ()), ((), ()), ((2, 3), ()),
    ]  # fmt: skip
    for left, right in bad:
        a, b = make(dd, rng, left), make(dd, rng, right)
        for spelling in SPELLINGS:
            ran = product(dd, a, b, spelling, ERRORS)
            check.that(ran is None, f"the test is wrong: PyTorch multiplies {left} and {right}")
    # No promotion, and no bool.
    names = ("float32", "float64", "int64", "bool")
    for left, right in itertools.product(names, names):
        for shapes in [((2, 3), (3, 2)), ((3,), (3,)), ((4, 2, 3), (3,))]:
            a, b = make(dd, rng, shapes[0], left), make(dd, rng, shapes[1], right)
            ran = product(dd, a, b, rule=DTYPE)
            check.that((ran is None) is (left != right or left == "bool"), f"the test is wrong about {left} @ {right}")
    # Operands on two devices.
    far = make(dd, rng, (3, 4), "float32", dc.opaque_device(dd))
    a = make(dd, rng, (2, 3))
    for label, call in [("a @ b", lambda: a[0] @ far[0]), ("b.mT @ a.mT", lambda: far[0].mT @ a[0].mT)]:
        try:
            call()
        except NotImplementedError:
            raise
        except RuntimeError:
            pass
        except Exception as error:  # noqa: BLE001
            check.that(False, f"{label} with a on the python device and b on another: expected RuntimeError, got {type(error).__name__}; operands on two devices raise RuntimeError, as _common_device does")
        else:
            check.that(False, f"{label} with a on the python device and b on another: expected RuntimeError, got a result; operands on two devices raise RuntimeError, as _common_device does")
    # `@` with something that is not a tensor: Python raises TypeError when __matmul__ returns NotImplemented.
    a = make(dd, rng, (2, 3))
    for other, shown in [([1.0, 2.0, 3.0], "[1.0, 2.0, 3.0]"), (2, "2"), (2.5, "2.5"), (None, "None")]:
        dc.check_raises(lambda: a[0] @ other, lambda: a[1] @ other, f"a @ {shown} with a = {text(a[1])}", TENSORS)  # noqa: B023
        dc.check_raises(lambda: other @ a[0], lambda: other @ a[1], f"{shown} @ a with a = {text(a[1])}", TENSORS)  # noqa: B023
        dc.check_raises(lambda: a[0].matmul(other), lambda: a[1].matmul(other), f"a.matmul({shown}) with a = {text(a[1])}", TENSORS)  # noqa: B023
        dc.check_raises(lambda: dd.matmul(a[0], other), lambda: torch.matmul(a[1], other), f"dd.matmul(a, {shown}) with a = {text(a[1])}", TENSORS)  # noqa: B023
        dc.check_raises(lambda: dd.matmul(other, a[0]), lambda: torch.matmul(other, a[1]), f"dd.matmul({shown}, a) with a = {text(a[1])}", TENSORS)  # noqa: B023
        try:
            declined = a[0].__matmul__(other)
        except NotImplementedError:
            raise
        except Exception as error:  # noqa: BLE001
            check.that(False, f"a.__matmul__({shown}): expected NotImplemented, got {type(error).__name__}: {error}; {TENSORS}")
        check.that(declined is NotImplemented, f"a.__matmul__({shown}): expected NotImplemented, got a result; {TENSORS}")

    class Right:
        """An operand of another library: it answers `tensor @ Right()` itself."""

        def __rmatmul__(self, left):
            return "asked"

    try:
        answer = a[0] @ Right()
    except NotImplementedError:
        raise
    except Exception as error:  # noqa: BLE001
        check.that(False, f"a @ r, where r defines __rmatmul__: expected r to be asked, got {type(error).__name__}: {error}; {TENSORS}")
    check.that(answer == "asked", f"a @ r, where r defines __rmatmul__: expected the answer of r.__rmatmul__(a); {TENSORS}")


@case("operands with an axis of size 0", public=True)
def empty(ctx):
    dd = ctx.solution
    rng = random.Random(ctx.seed)
    for left, right in [
        ((0, 3), (3, 2)), ((2, 0), (0, 3)), ((0, 2, 3), (3, 4)), ((2, 3), (3, 0)), ((0,), (0,)), ((2, 0), (0,)),
        ((0,), (0, 3)), ((4, 0, 3), (4, 3, 2)), ((1, 2, 3), (0, 3, 2)), ((5, 2, 0), (0, 4)), ((0, 3), (4,)),
    ]:  # fmt: skip
        a, b = dc.random_pair(dd, rng, left, "float32"), dc.random_pair(dd, rng, right, "float32")
        what = f"a @ b with a = dd.zeros{left}, b = dd.zeros{right}"
        product(dd, a, b, what=what, rule=ERRORS if left == (0, 3) and right == (4,) else PRODUCT)


def copies_needed(operand, batch):
    """How many of the operand's elements must be copied: 1 when reshape cannot fold the batch as a view."""
    expanded = operand.expand(*batch, *operand.shape[-2:])
    folded = expanded.reshape(math.prod(batch), *operand.shape[-2:])
    return 0 if dc.same_storage(folded, operand) else 1


@case("on a device that counts calls: one matmul call, no element read, and copies only for folded batches")
def kernel_calls(ctx):
    dd = ctx.solution
    device = dc.counting_device(dd)
    rng = random.Random(ctx.seed)
    for left, right, layout in [
        ((2, 3), (3, 4), "plain"), ((2, 3), (3, 4), "strided"), ((3,), (3,), "strided"), ((2, 3), (3,), "strided"),
        ((3,), (3, 4), "strided"), ((5, 2, 3), (5, 3, 4), "strided"), ((2, 3), (5, 3, 4), "strided"),
        ((5, 2, 3), (3, 4), "plain"), ((5, 2, 3), (3,), "strided"), ((3,), (5, 3, 4), "plain"),
        ((5, 1, 2, 3), (4, 3, 6), "plain"), ((4, 1, 2, 3), (1, 5, 3, 2), "strided"), ((2, 4, 2, 3), (3, 2), "plain"),
    ]:  # fmt: skip
        a = make(dd, rng, left, "float32", device, layout)
        b = make(dd, rng, right, "float32", device, layout)
        what = f"a @ b with a = {text(a[1])}, b = {text(b[1])}"
        ta = a[1].unsqueeze(0) if a[1].dim() == 1 else a[1]
        tb = b[1].unsqueeze(-1) if b[1].dim() == 1 else b[1]
        batch = torch.broadcast_shapes(ta.shape[:-2], tb.shape[:-2])
        allowed = copies_needed(ta, batch) + copies_needed(tb, batch)
        device.reset()
        got = a[0] @ b[0]
        calls = dict(device.calls)
        host = {key: calls.get(key, 0) for key in ("read", "write", "download")}
        check.that(
            calls.get("matmul", 0) == 1 and not any(host.values()),
            f"device calls during {what}: expected one matmul call and no read, write, or download, "
            f"got matmul {calls.get('matmul', 0)} and {host}; {COST}",
            f"{what}\n  all calls  {calls}\n",
        )
        check.that(
            calls.get("copy", 0) <= allowed,
            f"device calls during {what}: expected at most {allowed} copy calls, got {calls.get('copy', 0)}; {COST}",
            f"{what}\n  all calls  {calls}\n",
        )
        check.that(
            isinstance(got, dd.Tensor) and got._storage.device is device,
            f"device after {what}: expected the device of the operands (counting); {FRESH}",
        )
        dc.check(got, a[1] @ b[1], f"{what} on the counting device", rule=rule_for(a[1], b[1]))


@case("matmul on a device with opaque buffers")
def devices(ctx):
    dd = ctx.solution
    device = dc.opaque_device(dd)
    rng = random.Random(ctx.seed)
    for left, right in SHAPES:
        dtype = rng.choice(["float32", "float64", "int64"])
        a = make(dd, rng, left, dtype, device, rng.choice(["plain", "strided"]))
        b = make(dd, rng, right, dtype, device, rng.choice(["plain", "strided"]))
        product(dd, a, b)


@case("seeded random products: random batch shapes that broadcast, random layouts")
def random_cases(ctx):
    dd = ctx.solution
    rng = random.Random(ctx.seed)
    for _ in range(60):
        n, m, p = rng.choice([1, 2, 3]), rng.choice([1, 2, 4]), rng.choice([1, 3, 5])
        depth = rng.randint(0, 2)
        batch = [rng.choice([1, 2, 3]) for _ in range(depth)]
        left = [1 if rng.random() < 0.3 else s for s in batch][rng.randint(0, depth) :] + [n, m]
        right = [1 if rng.random() < 0.3 else s for s in batch][rng.randint(0, depth) :] + [m, p]
        if rng.random() < 0.15:
            left = [m]
        elif rng.random() < 0.15:
            right = [m]
        if rng.random() < 0.1:
            right[0 if len(right) == 1 else -2] += 1  # inner sizes that differ: both raise
        dtype = rng.choice(["float32", "float64", "int64"])
        a = make(dd, rng, left, dtype, layout=rng.choice(["plain", "strided"]))
        b = make(dd, rng, right, dtype, layout=rng.choice(["plain", "strided"]))
        product(dd, a, b, rng.choice(list(SPELLINGS)))

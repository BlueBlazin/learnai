"""Tests for dyad-dtypes, a lesson of the chain `dyad` (it opens the computing group).

`to(dtype)` and its four short forms are compared with PyTorch on shape, dtype, and exact
values, and the result must own a contiguous storage of exactly its elements on the
device of the source. Strides are not compared with PyTorch's: dyad lays every new
tensor out in row-major order (the statement says so).

`result_type` is compared with `torch.result_type` for two operands. For any other
number of operands PyTorch has no public function, and the expected dtype is built from
PyTorch's own pieces by the rule of the statement (`expected_type`): `promote_types`
inside a group of operands, and `result_type` between the groups.

Operands of `result_type` are tensors and Python bools, ints, and floats, at least one.
`to` is called with a dtype, and with something that is not a dtype only in the case
`device_path`, which the statement defines. Floats cast to int64 are finite and small,
except in the case `truncation`, which asks only for an error.

Which case is written for which mutant:
    int_with_float32_gives_float64, promote_by_item_size   worked_example, table
    float_scalar_widens, zero_dim_widens                   worked_example, table
    scalar_never_changes                                   worked_example, table
    groups_fold_in_order                                   several_operands
    to_rounds_floats                                       worked_example, truncation
    float_keeps_float64                                    float32_rounds
    to_same_dtype_copies, to_reads_elements                casts
    to_default_device                                      devices
    to_device_path_returns_self                            device_path
"""

import itertools
import math
import random

import torch

from learnai.judge import case, check
from learnai.kit import dyadcheck as dc

NAMES = ("float32", "float64", "int64", "bool")

CAST = (
    "to(dtype) casts every element: a float to int64 is truncated toward zero, anything "
    "nonzero to bool is True, True to a number is 1, and a value stored as float32 is "
    "rounded to the nearest float32"
)
FRESH = (
    "to(dtype) with another dtype returns a new contiguous tensor that owns a storage of "
    "exactly its elements, on the device of the source"
)
SAME = "to(dtype) with the dtype the tensor already has returns the tensor itself"
SHORT = "float(), double(), long(), and bool() are to(float32), to(float64), to(int64), and to(bool)"
ROUND = (
    "a float32 cell holds 24 significant bits: to(float32) rounds each value to the nearest "
    "float32, and to(float64) of the result does not bring the lost bits back"
)
COST = "to(dtype) moves the elements with one call of the device's `copy` kernel, which casts"
GROUPS = (
    "operands fall into three groups (tensors with axes, 0-d tensors, Python scalars); each "
    "group is promoted on its own (higher category, then larger item size), and a later "
    "group replaces the result only when its category (bool, integer, float) is higher"
)
LATER = (
    "to(target) with a target that is not a dtype is the device path: it raises "
    "NotImplementedError until lesson dyad-devices writes it"
)


def strided(dd, rng, shape, dtype):
    """A tensor of `shape` that is a permuted, stepped slice with an offset."""
    order = list(range(len(shape)))
    rng.shuffle(order)
    big = [2 * shape[axis] + 1 for axis in order]
    d, t = dc.random_pair(dd, rng, big, dtype)
    steps = (slice(1, None, 2),) * len(shape)
    back = [order.index(axis) for axis in range(len(shape))]
    return d[steps].permute(back), t[steps].permute(back)


def check_cast(dd, d, t, target, what, rule=CAST, device=None):
    """`d.to(target)` against `t.to(target)`: values, dtype, and a storage of its own."""
    got = d.to(getattr(dd, target))
    want = t.to(getattr(torch, target))
    dc.check(got, want, what, dd=dd, exact=True, rule=rule)
    if d.dtype.name == target:
        check.that(got is d, f"{what}: expected the tensor itself (`result is x`), got another tensor; {SAME}")
        return got
    check.that(
        got._storage is not d._storage,
        f"shared storage after {what}: expected a new storage, got the storage of the source; {FRESH}",
    )
    dc.check_fresh(got, what, FRESH)
    home = d._storage.device
    check.that(
        got._storage.device is home,
        f"device after {what}: expected the device of the source ({home.name}), got "
        f"{got._storage.device.name}; {FRESH}",
    )
    return got


def operand_text(x):
    if isinstance(x, torch.Tensor):
        name = str(x.dtype).removeprefix("torch.")
        article = "an" if name == "int64" else "a"
        return f"{article} {name} tensor of shape {tuple(x.shape)}" if x.dim() else f"a 0-d {name} tensor"
    return f"the Python {type(x).__name__} {x!r}"


def expected_type(torch_operands):
    """The dtype of the statement's rule, computed with PyTorch's own functions."""
    groups = [None, None, None]
    for x in torch_operands:
        if isinstance(x, torch.Tensor):
            k, dtype = (0 if x.dim() > 0 else 1), x.dtype
        else:
            k, dtype = 2, torch.result_type(x, x)
        groups[k] = dtype if groups[k] is None else torch.promote_types(groups[k], dtype)
    # One operand per group that is present: a tensor with an axis, a 0-d tensor, a scalar.
    makers = [
        lambda dtype: torch.zeros(1, dtype=dtype),
        lambda dtype: torch.zeros((), dtype=dtype),
        lambda dtype: {torch.bool: True, torch.int64: 1, torch.float32: 1.5}[dtype],
    ]
    present = [k for k in range(3) if groups[k] is not None]
    first = present[0]
    result = groups[first]
    for k in present[1:]:
        # The result so far stands in the place of the first group, which has priority.
        result = torch.result_type(makers[first](result), makers[k](groups[k]))
    return result


def check_type(dd, pairs, rule=GROUPS):
    """`dd.result_type(*operands)` is the dtype of the rule. `pairs` are (dyad, torch) operands."""
    torch_operands = [p[1] for p in pairs]
    if len(pairs) == 2:
        want = torch.result_type(*torch_operands)
    else:
        want = expected_type(torch_operands)
    want = str(want).removeprefix("torch.")
    what = f"result_type({', '.join(operand_text(x) for x in torch_operands)})"
    got = dd.result_type(*[p[0] for p in pairs])
    name = getattr(got, "name", repr(got))
    check.that(
        got is getattr(dd, want),
        f"{what}: expected {want}, got {name}; {rule}",
    )


def operands(dd, rng, device=None):
    """One operand of every kind: each dtype with axes and 0-d, and the three Python scalars."""
    out = []
    for name in NAMES:
        out.append(dc.random_pair(dd, rng, (3,), name, device))
        out.append(dc.random_pair(dd, rng, (), name, device))
    return out + [(True, True), (2, 2), (1.5, 1.5)]


@case("the statement's example: four casts of one tensor, and result_type by groups", public=True)
def worked_example(ctx):
    dd = ctx.solution
    d, t = dc.pair(dd, [-1.7, 2.9, 0.0, 0.5], "float64")
    for target in ("int64", "bool", "float32", "float64"):
        check_cast(dd, d, t, target, f"dd.tensor([-1.7, 2.9, 0.0, 0.5], dtype=dd.float64).to(dd.{target})")
    i_d, i_t = dc.pair(dd, [3, 0, -2], "int64")
    for target in ("float32", "bool"):
        check_cast(dd, i_d, i_t, target, f"dd.tensor([3, 0, -2]).to(dd.{target})")
    b = dc.pair(dd, [True, False, True], "bool")
    i = dc.pair(dd, [1, 2, 3], "int64")
    f = dc.pair(dd, [1.0, 2.0, 3.0], "float32")
    g = dc.pair(dd, [1.0], "float64")
    z_int = dc.pair(dd, 7, "int64")
    z_double = dc.pair(dd, 0.5, "float64")
    for group in [
        [b, z_int, (2.5, 2.5)],
        [f, z_double],
        [f, g],
        [i, (2.5, 2.5)],
        [f, (2.5, 2.5)],
        [b, (1, 1)],
        [i, f],
        [z_double, z_int],
        [i, z_double, (True, True)],
        [f, z_double, (1.5, 1.5)],
    ]:
        check_type(dd, group)


@case("to(dtype): every pair of dtypes on contiguous, strided, 0-d, and empty tensors; kernel calls", public=True)
def casts(ctx):
    dd = ctx.solution
    rng = random.Random(ctx.seed)
    for source, target in itertools.product(NAMES, NAMES):
        layouts = [
            (*dc.random_pair(dd, rng, (3, 5), source), "x of shape (3, 5)"),
            (*strided(dd, rng, (3, 5), source), "a permuted, stepped view of shape (3, 5)"),
            (*strided(dd, rng, (2, 1, 4), source), "a permuted, stepped view of shape (2, 1, 4)"),
            (*dc.random_pair(dd, rng, (), source), "a 0-d tensor"),
            (*dc.pair(dd, [[], []], source), "an empty tensor of shape (2, 0)"),
        ]
        for d, t, name in layouts:
            check_cast(dd, d, t, target, f"to(dd.{target}) of {name} with dtype {source}")
    # The short forms.
    for source in NAMES:
        d, t = dc.pair(dd, [-1.7, 2.9, 0.0, 0.4], source)
        for method, target in [("float", "float32"), ("double", "float64"), ("long", "int64"), ("bool", "bool")]:
            what = f"x.{method}() on a {source} tensor"
            got = getattr(d, method)()
            dc.check(got, getattr(t, method)(), what, dd=dd, exact=True, rule=SHORT)
            check.that(
                (got is d) == (source == target),
                f"{what}: expected {'the tensor itself' if source == target else 'a new tensor'}; {SHORT}; {SAME}",
            )
    # A write to the result does not reach the source.
    d, t = dc.pair(dd, [[1, 2, 3], [4, 5, 6]], "int64")
    out = d.to(dd.float32)
    out[0, 1] = -9.0
    dc.check_view(d, t, "x after y = x.to(dd.float32); y[0, 1] = -9.0", rule=FRESH)
    # Kernel calls, on a device that counts them.
    device = dc.counting_device(dd)
    c_d, c_t = dc.random_pair(dd, rng, (2, 3, 4), "float32", device)
    v_d, v_t = c_d.permute(2, 0, 1)[1:], c_t.permute(2, 0, 1)[1:]
    check_cast(dd, v_d, v_t, "float64", "to(dd.float64) of a float32 view of shape (3, 2, 3), on a device that counts calls")
    device.reset()
    got = v_d.to(dd.int64)
    dc.check_calls(device, {"copy": 1}, "to(dd.int64) of a view of shape (3, 2, 3)", COST)
    dc.check(got, v_t.to(torch.int64), "to(dd.int64) of a view of shape (3, 2, 3), on the counting device", exact=True, rule=CAST)
    device.reset()
    v_d.to(dd.float32), v_d.float()
    dc.check_calls(device, {}, "to(dd.float32) and float() of a float32 tensor", SAME)


@case("a float cast to int64 is truncated toward zero; anything nonzero cast to bool is True", public=True)
def truncation(ctx):
    dd = ctx.solution
    values = [-2.5, -1.7, -1.0, -0.5, -0.0, 0.0, 0.5, 0.999, 1.5, 2.5, 3.5, 1e10, -7.99]
    for source in ("float32", "float64"):
        d, t = dc.pair(dd, values, source)
        check_cast(dd, d, t, "int64", f"to(dd.int64) of the {source} tensor {values}")
        check_cast(dd, d, t, "bool", f"to(dd.bool) of the {source} tensor {values}")
    odd = [float("nan"), float("inf"), -float("inf"), 1e-45, -1e-30]
    d, t = dc.pair(dd, odd, "float64")
    check_cast(dd, d, t, "bool", "to(dd.bool) of a float64 tensor holding nan, inf, -inf, 1e-45, -1e-30")
    check_cast(dd, d, t, "float32", "to(dd.float32) of a float64 tensor holding nan, inf, -inf, 1e-45, -1e-30")
    i_d, i_t = dc.pair(dd, [0, 1, -1, 2**53 + 1, -(2**62), 255, 256], "int64")
    for target in ("bool", "float32", "float64"):
        check_cast(dd, i_d, i_t, target, f"to(dd.{target}) of the int64 tensor [0, 1, -1, 2**53 + 1, -2**62, 255, 256]")
    b_d, b_t = dc.pair(dd, [[True, False], [False, True]], "bool")
    for target in ("int64", "float32", "float64"):
        check_cast(dd, b_d, b_t, target, f"to(dd.{target}) of a bool tensor")
    # A float that int64 cannot hold: dyad raises, as Python's own conversion does.
    refuse = (
        "a float that int64 cannot hold (nan, an infinity, a magnitude of 2**63 or more) raises "
        "ValueError or OverflowError in dyad; no silent number is stored"
    )
    for value, text in [(float("nan"), "nan"), (float("inf"), "inf"), (-float("inf"), "-inf"), (1e30, "1e30")]:
        d = dd.tensor([1.0, value], dtype=dd.float64)
        what = f"to(dd.int64) of a float64 tensor holding {text}"
        try:
            got = d.to(dd.int64)
        except NotImplementedError:
            raise
        except (ValueError, OverflowError):
            continue
        except Exception as error:  # noqa: BLE001
            check.that(False, f"{what}: expected ValueError or OverflowError, got {type(error).__name__}; {refuse}")
        check.that(False, f"{what}: expected ValueError or OverflowError, got {got.tolist()}; {refuse}")


@case("float32 rounds on store: to(float32) loses bits that to(float64) does not bring back", public=True)
def float32_rounds(ctx):
    dd = ctx.solution
    values = [0.1, 1 / 3, 16777217.0, 1e-50, 1e39, -1e39, 3.4028235e38, 2.5]
    d, t = dc.pair(dd, values, "float64")
    what = "the float64 tensor [0.1, 1/3, 16777217.0, 1e-50, 1e39, -1e39, 3.4028235e38, 2.5]"
    single = check_cast(dd, d, t, "float32", f"to(dd.float32) of {what}", ROUND)
    back = check_cast(dd, single, t.float(), "float64", f"to(dd.float32).to(dd.float64) of {what}", ROUND)
    got = back.tolist()
    check.that(
        got[0] == 0.10000000149011612 and got[2] == 16777216.0 and got[3] == 0.0 and math.isinf(got[4]),
        f"to(dd.float32).to(dd.float64) of [0.1, ..., 16777217.0, 1e-50, 1e39, ...]: expected "
        f"0.10000000149011612, 16777216.0, 0.0, inf at indices 0, 2, 3, 4, got {got}; {ROUND}",
    )
    dc.check(d.float().double(), t.float().double(), f"float().double() of {what}", exact=True, rule=ROUND)
    dc.check(d.double().float(), t.double().float(), f"double().float() of {what}", exact=True, rule=ROUND)
    i_d, i_t = dc.pair(dd, [16777217, 2**40 + 1, -16777219], "int64")
    check_cast(dd, i_d, i_t, "float32", "to(dd.float32) of the int64 tensor [16777217, 2**40 + 1, -16777219]", ROUND)


@case("result_type of two operands: every pair of dtypes, with axes, 0-d, and Python scalars", public=True)
def table(ctx):
    dd = ctx.solution
    rng = random.Random(ctx.seed)
    ops = operands(dd, rng)
    for a, b in itertools.product(ops, repeat=2):
        check_type(dd, [a, b])
    # What counts is the number of axes, not the number of elements.
    for shape in [(1,), (1, 1), (0,), (2, 0)]:
        wide = dc.pair(dd, dc.nest([0.5] * math.prod(shape), shape), "float64")
        narrow = dc.pair(dd, [1.0, 2.0, 3.0], "float32")
        rule = "a tensor with one or more axes is in the first group, whatever its number of elements; " + GROUPS
        check_type(dd, [narrow, wide], rule)
        check_type(dd, [wide, narrow], rule)


@case("result_type of one operand and of three or more", public=True)
def several_operands(ctx):
    dd = ctx.solution
    rng = random.Random(ctx.seed)
    ops = operands(dd, rng)
    for a in ops:
        check_type(dd, [a])
    for a, b, c in itertools.product(ops, repeat=3):
        check_type(dd, [a, b, c])
    for _ in range(200):
        check_type(dd, [rng.choice(ops) for _ in range(rng.randint(4, 6))])
    wrong = "an operand that is not a tensor, a bool, an int, or a float raises TypeError"
    x = ops[0][0]
    for bad, text in [("a", "'a'"), (None, "None"), ([1, 2], "[1, 2]"), (dd.float32, "dd.float32")]:
        what = f"result_type(x, {text})"
        try:
            got = dd.result_type(x, bad)
        except NotImplementedError:
            raise
        except TypeError:
            continue
        except Exception as error:  # noqa: BLE001
            check.that(False, f"{what}: expected TypeError, got {type(error).__name__}; {wrong}")
        check.that(False, f"{what}: expected TypeError, got {got!r}; {wrong}")


@case("to with a target that is not a dtype raises NotImplementedError until dyad-devices")
def device_path(ctx):
    dd = ctx.solution
    d, t = dc.pair(dd, [[1.5, -2.5], [0.0, 4.0]])
    check_cast(dd, d, t, "int64", "to(dd.int64) of a float32 tensor of shape (2, 2)")
    if hasattr(dd.Tensor, "_to_device"):
        return  # the library has lesson dyad-devices, whose own cases test this path
    for target, text in [("python", "'python'"), (dd._find_device(None), "the python device object"), (None, "None")]:
        what = f"x.to({text})"
        try:
            d.to(target)
        except NotImplementedError:
            continue
        except Exception as error:  # noqa: BLE001
            check.that(False, f"{what}: expected NotImplementedError, got {type(error).__name__}; {LATER}")
        check.that(False, f"{what}: expected NotImplementedError, got a result; {LATER}")


@case("to(dtype) on a device with opaque buffers: the result stays on the device of the source")
def devices(ctx):
    dd = ctx.solution
    device = dc.opaque_device(dd)
    rng = random.Random(ctx.seed)
    for source, target in itertools.product(NAMES, NAMES):
        d, t = dc.random_pair(dd, rng, (2, 3, 4), source, device)
        d, t = d.transpose(0, 2)[:, 1:], t.transpose(0, 2)[:, 1:]
        what = f"to(dd.{target}) of a view of shape (4, 2, 2) with dtype {source}, on the opaque device"
        check_cast(dd, d, t, target, what, FRESH + "; the cast runs inside the `copy` kernel, never in the front end")
    ops = operands(dd, rng, device)
    for a, b in itertools.product(ops, repeat=2):
        check_type(dd, [a, b], GROUPS + "; result_type reads dtypes and numbers of axes, never an element")


@case("to(dtype) on seeded random views, and result_type on seeded random groups of operands")
def random_cases(ctx):
    dd = ctx.solution
    rng = random.Random(ctx.seed)
    for _ in range(60):
        shape = rng.choice([(4,), (1,), (3, 5), (1, 5), (3, 1), (2, 3, 4), (2, 1, 4)])
        source, target = rng.choice(NAMES), rng.choice(NAMES)
        d, t = strided(dd, rng, shape, source)
        if rng.random() < 0.4:
            sizes = [2, *shape]
            d, t = d.expand(sizes), t.expand(sizes)
        what = f"to(dd.{target}) of x (shape {tuple(t.shape)}, strides {tuple(t.stride())}, offset {t.storage_offset()}) with dtype {source}"
        check_cast(dd, d, t, target, what)
    ops = operands(dd, rng)
    for _ in range(300):
        check_type(dd, [rng.choice(ops) for _ in range(rng.randint(1, 5))])

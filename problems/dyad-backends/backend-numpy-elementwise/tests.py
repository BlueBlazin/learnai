"""Tests for backend-numpy-elementwise, a lesson of the chain `backends`."""

import math
import random

import numpy as np
import torch

import dyad as dd
from learnai.judge import case, check

ALL_DTYPES = (dd.float32, dd.float64, dd.int64, dd.bool)
TORCH_DTYPE = {
    dd.float32: torch.float32,
    dd.float64: torch.float64,
    dd.int64: torch.int64,
    dd.bool: torch.bool,
}


def _close(a, b, tol):
    if isinstance(a, list):
        return (
            isinstance(b, list)
            and len(a) == len(b)
            and all(_close(x, y, tol) for x, y in zip(a, b))
        )
    if type(a) is not type(b):
        return False
    if isinstance(a, float):
        if math.isnan(a) or math.isnan(b):
            return math.isnan(a) and math.isnan(b)
        if math.isinf(a) or math.isinf(b):
            return a == b
        return abs(a - b) <= tol * max(1.0, abs(a), abs(b))
    return a == b


def _check_tensor(d, t, what, rule=None):
    check.equal(d.shape, tuple(t.shape), label=f"{what} shape")
    check.equal(TORCH_DTYPE[d.dtype], t.dtype, label=f"{what} dtype")
    tol = 0.0 if d.dtype.category < 2 else (2e-6 if d.dtype is dd.float32 else 1e-12)
    dv, tv = d.tolist(), t.tolist()
    suffix = f"; {rule}" if rule else ""
    check.that(
        _close(dv, tv, tol),
        f"{what}: values do not match PyTorch{suffix}",
        f"expected: {tv!r}\ngot:      {dv!r}",
    )


def _check_matches_python(d_np, d_py, what):
    check.equal(d_np.shape, d_py.shape, label=f"{what} shape vs python device")
    check.that(d_np.dtype is d_py.dtype, f"{what} dtype vs python device: {d_np.dtype} != {d_py.dtype}")
    tol = 0.0 if d_np.dtype.category < 2 else (2e-6 if d_np.dtype is dd.float32 else 1e-12)
    check.that(
        _close(d_np.tolist(), d_py.tolist(), tol),
        f"{what}: numpy device disagrees with python device",
        f"python: {d_py.tolist()!r}\nnumpy:  {d_np.tolist()!r}",
    )


def _rand_values(rng, n, dtype, low=-3.0, high=3.0):
    if dtype is dd.bool:
        return [rng.random() < 0.5 for _ in range(n)]
    if dtype is dd.int64:
        return [rng.randint(-5, 5) for _ in range(n)]
    return [round(rng.uniform(low, high), 3) for _ in range(n)]


def _make_strided_triple(rng, shape, dtype, dev_np):
    if not shape:
        v = _rand_values(rng, 1, dtype)[0]
        return (
            dd.tensor(v, dtype=dtype, device=dev_np),
            dd.tensor(v, dtype=dtype, device="python"),
            torch.tensor(v, dtype=TORCH_DTYPE[dtype]),
        )
    order = list(range(len(shape)))
    rng.shuffle(order)
    big = tuple(2 * shape[d] + 1 for d in order)
    flat = _rand_values(rng, math.prod(big), dtype)
    d_np = dd.tensor(flat, dtype=dtype, device=dev_np).reshape(big)
    d_py = dd.tensor(flat, dtype=dtype, device="python").reshape(big)
    t = torch.tensor(flat, dtype=TORCH_DTYPE[dtype]).reshape(big)
    steps = (slice(1, None, 2),) * len(shape)
    back = [order.index(axis) for axis in range(len(shape))]
    return d_np[steps].permute(*back), d_py[steps].permute(*back), t[steps].permute(*back)


@case("worked example: broadcast add and int64 pow with negative exponents", public=True)
def worked_example(ctx):
    dev = dd.device("numpy")
    a = dd.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=dd.float32, device=dev)
    b = dd.tensor([10.0, 20.0, 30.0], dtype=dd.float32, device=dev)
    res = a + b
    check.equal(res.tolist(), [[11.0, 22.0, 33.0], [14.0, 25.0, 36.0]], label="broadcast a + b")

    ia = dd.tensor([2, 1, -1, -1, 0, 5], dtype=dd.int64, device=dev)
    ib = dd.tensor([3, -5, -3, -4, -1, -2], dtype=dd.int64, device=dev)
    ta = torch.tensor([2, 1, -1, -1, 0, 5], dtype=torch.int64)
    tb = torch.tensor([3, -5, -3, -4, -1, -2], dtype=torch.int64)
    _check_tensor(
        ia**ib,
        ta**tb,
        "int64 pow worked example",
        rule="int64 pow with negative exponents keeps int64 (1->1, -1->(-1)**y, others->0)",
    )


@case("all 9 unary ops across dtypes, strided views, and IEEE/int64 edge cases", public=True)
def all_unary_ops(ctx):
    bk = ctx.solution
    rng = random.Random(20)
    dev = dd.device("numpy")

    edge_f = [0.0, -0.0, 1.0, -1.0, 0.5, -0.5, 100.0, -100.0, float("nan"), float("inf"), float("-inf")]
    for dt in (dd.float32, dd.float64):
        dn = dd.tensor(edge_f, dtype=dt, device=dev)
        dp = dd.tensor(edge_f, dtype=dt, device="python")
        t = torch.tensor(edge_f, dtype=TORCH_DTYPE[dt])
        for name, fn in [
            ("neg", lambda x: -x),
            ("abs", lambda x: x.abs()),
            ("exp", lambda x: x.exp()),
            ("log", lambda x: x.log()),
            ("sqrt", lambda x: x.sqrt()),
            ("tanh", lambda x: x.tanh()),
            ("isnan", lambda x: x.isnan()),
        ]:
            got = fn(dn)
            _check_tensor(got, fn(t), f"unary {name} ({dt.name})")
            _check_matches_python(got, fn(dp), f"unary {name} ({dt.name})")

        # Strided non-contiguous unary
        ds_np, ds_py, ts = _make_strided_triple(rng, (2, 3, 4), dt, dev)
        _check_tensor(ds_np.tanh(), ts.tanh(), f"strided tanh ({dt.name})")
        _check_tensor((-ds_np).exp(), (-ts).exp(), f"strided (-x).exp() ({dt.name})")
        _check_matches_python(ds_np.abs(), ds_py.abs(), f"strided abs ({dt.name})")

    # int64 neg/abs wraparound and bitwise_not
    i_vals = [-(2**63), -5, 0, 7, 2**63 - 1]
    di_np = dd.tensor(i_vals, dtype=dd.int64, device=dev)
    di_py = dd.tensor(i_vals, dtype=dd.int64, device="python")
    ti = torch.tensor(i_vals, dtype=torch.int64)
    for name, fn in [("neg", lambda x: -x), ("abs", lambda x: x.abs()), ("bitwise_not", lambda x: ~x)]:
        _check_tensor(fn(di_np), fn(ti), f"int64 {name}")
        _check_matches_python(fn(di_np), fn(di_py), f"int64 {name}")

    # bool logical_not
    db_np = dd.tensor([True, False, True, False], dtype=dd.bool, device=dev)
    tb = torch.tensor([True, False, True, False], dtype=torch.bool)
    _check_tensor(~db_np, ~tb, "bool logical_not")

    # Strided bitwise_not and logical_not
    di_s_np, di_s_py, ti_s = _make_strided_triple(rng, (2, 3), dd.int64, dev)
    _check_tensor(~di_s_np, ~ti_s, "strided int64 bitwise_not")
    _check_matches_python(~di_s_np, ~di_s_py, "strided int64 bitwise_not")
    db_s_np, db_s_py, tb_s = _make_strided_triple(rng, (2, 3), dd.bool, dev)
    _check_tensor(~db_s_np, ~tb_s, "strided bool logical_not")
    _check_matches_python(~db_s_np, ~db_s_py, "strided bool logical_not")

    # 0-D and empty unary
    check.equal((-dd.tensor(3.5, dtype=dd.float64, device=dev)).item(), -3.5, label="0-D unary neg")
    check.equal(dd.zeros((2, 0, 3), dtype=dd.float32, device=dev).exp().shape, (2, 0, 3), label="empty unary exp")

    # Unknown op raises ValueError
    check.raises(
        ValueError,
        lambda: bk._np_unary("no_such_op", np.array([1.0], dtype=np.float32)),
        label="_np_unary unknown op",
    )


@case("all 19 binary ops across floats, int64, bool, and NaN/IEEE edge cases", public=True)
def all_binary_ops(ctx):
    bk = ctx.solution
    dev = dd.device("numpy")

    a_edge = [0.0, -0.0, 1.0, -2.0, 2.0, 3.0, float("nan"), float("inf"), float("-inf")]
    b_edge = [0.0, -0.0, 2.0, 3.0, 0.5, float("nan"), 1.0, -1.0, float("nan")]
    for dt in (dd.float32, dd.float64):
        da = dd.tensor(a_edge, dtype=dt, device=dev)
        db = dd.tensor(b_edge, dtype=dt, device=dev)
        pa = dd.tensor(a_edge, dtype=dt, device="python")
        pb = dd.tensor(b_edge, dtype=dt, device="python")
        ta = torch.tensor(a_edge, dtype=TORCH_DTYPE[dt])
        tb = torch.tensor(b_edge, dtype=TORCH_DTYPE[dt])
        for name, fn in [
            ("add", lambda x, y: x + y),
            ("sub", lambda x, y: x - y),
            ("mul", lambda x, y: x * y),
            ("div", lambda x, y: x / y),
            ("pow", lambda x, y: x**y),
            ("eq", lambda x, y: x == y),
            ("ne", lambda x, y: x != y),
            ("lt", lambda x, y: x < y),
            ("le", lambda x, y: x <= y),
            ("gt", lambda x, y: x > y),
            ("ge", lambda x, y: x >= y),
        ]:
            got = fn(da, db)
            _check_tensor(got, fn(ta, tb), f"binary {name} ({dt.name})")
            _check_matches_python(got, fn(pa, pb), f"binary {name} ({dt.name})")

        _check_tensor(
            dd.maximum(da, db),
            torch.maximum(ta, tb),
            f"maximum ({dt.name})",
            rule="maximum must propagate NaN from either operand (use np.maximum, not np.fmax)",
        )
        _check_tensor(
            dd.minimum(da, db),
            torch.minimum(ta, tb),
            f"minimum ({dt.name})",
            rule="minimum must propagate NaN from either operand (use np.minimum, not np.fmin)",
        )

    # int64 arithmetic wraparound, pow (negative exponents & overflow), bitwise ops
    ia = [3, -3, 2, 1, -1, -1, 0, 0, 5, -7]
    ib = [45, 45, 63, -5, -3, -4, 0, -1, -2, -1]
    dia = dd.tensor(ia, dtype=dd.int64, device=dev)
    dib = dd.tensor(ib, dtype=dd.int64, device=dev)
    tia = torch.tensor(ia, dtype=torch.int64)
    tib = torch.tensor(ib, dtype=torch.int64)
    _check_tensor(dia**dib, tia**tib, "int64 pow edge cases")
    _check_tensor(dia & dib, tia & tib, "int64 bitwise_and")
    _check_tensor(dia | dib, tia | tib, "int64 bitwise_or")
    _check_tensor(dia ^ dib, tia ^ tib, "int64 bitwise_xor")
    _check_tensor(
        dd.tensor([2**63 - 1, -(2**63)], dtype=dd.int64, device=dev)
        + dd.tensor([1, -1], dtype=dd.int64, device=dev),
        torch.tensor([2**63 - 1, -(2**63)], dtype=torch.int64)
        + torch.tensor([1, -1], dtype=torch.int64),
        "int64 add wraparound",
    )
    _check_tensor(
        dd.tensor([-(2**63), 2**63 - 1], dtype=dd.int64, device=dev)
        - dd.tensor([1, -1], dtype=dd.int64, device=dev),
        torch.tensor([-(2**63), 2**63 - 1], dtype=torch.int64)
        - torch.tensor([1, -1], dtype=torch.int64),
        "int64 sub wraparound",
    )
    _check_tensor(
        dd.tensor([2**62, 2**62 + 1], dtype=dd.int64, device=dev)
        * dd.tensor([2, 3], dtype=dd.int64, device=dev),
        torch.tensor([2**62, 2**62 + 1], dtype=torch.int64)
        * torch.tensor([2, 3], dtype=torch.int64),
        "int64 mul wraparound",
    )

    # bool logical ops
    ba = dd.tensor([True, True, False, False], dtype=dd.bool, device=dev)
    bb = dd.tensor([True, False, True, False], dtype=dd.bool, device=dev)
    tba = torch.tensor([True, True, False, False], dtype=torch.bool)
    tbb = torch.tensor([True, False, True, False], dtype=torch.bool)
    _check_tensor(ba & bb, tba & tbb, "bool logical_and")
    _check_tensor(ba | bb, tba | tbb, "bool logical_or")
    _check_tensor(ba ^ bb, tba ^ tbb, "bool logical_xor")

    # Non-contiguous / offset strided bitwise and logical binary ops
    rng = random.Random(21)
    ia_s_np, ia_s_py, tia_s = _make_strided_triple(rng, (2, 3), dd.int64, dev)
    ib_s_np, ib_s_py, tib_s = _make_strided_triple(rng, (2, 3), dd.int64, dev)
    for bname, bfn in [
        ("bitwise_and", lambda x, y: x & y),
        ("bitwise_or", lambda x, y: x | y),
        ("bitwise_xor", lambda x, y: x ^ y),
    ]:
        _check_tensor(bfn(ia_s_np, ib_s_np), bfn(tia_s, tib_s), f"strided int64 {bname}")
        _check_matches_python(bfn(ia_s_np, ib_s_np), bfn(ia_s_py, ib_s_py), f"strided int64 {bname}")

    ba_s_np, ba_s_py, tba_s = _make_strided_triple(rng, (2, 3), dd.bool, dev)
    bb_s_np, bb_s_py, tbb_s = _make_strided_triple(rng, (2, 3), dd.bool, dev)
    for lname, lfn in [
        ("logical_and", lambda x, y: x & y),
        ("logical_or", lambda x, y: x | y),
        ("logical_xor", lambda x, y: x ^ y),
    ]:
        _check_tensor(lfn(ba_s_np, bb_s_np), lfn(tba_s, tbb_s), f"strided bool {lname}")
        _check_matches_python(lfn(ba_s_np, bb_s_np), lfn(ba_s_py, bb_s_py), f"strided bool {lname}")

    # 0-D and empty binary
    check.equal(
        (dd.tensor(2.0, dtype=dd.float64, device=dev) + dd.tensor(3.5, dtype=dd.float64, device=dev)).item(),
        5.5,
        label="0-D binary add",
    )
    e1 = dd.zeros((2, 0, 3), dtype=dd.float32, device=dev)
    e2 = dd.zeros((2, 0, 3), dtype=dd.float32, device=dev)
    check.equal((e1 + e2).shape, (2, 0, 3), label="empty binary add shape")

    # Unknown binary op raises ValueError
    check.raises(
        ValueError,
        lambda: bk._np_binary("no_such_op", np.array([1.0]), np.array([2.0])),
        label="_np_binary unknown op",
    )


@case("where selects a or b across dtypes, broadcast strided views, 0-D, and empty", public=True)
def where_cases(ctx):
    rng = random.Random(22)
    dev = dd.device("numpy")
    for dt in ALL_DTYPES:
        c_np, c_py, tc = _make_strided_triple(rng, (2, 1, 4), dd.bool, dev)
        a_np, a_py, ta = _make_strided_triple(rng, (1, 3, 4), dt, dev)
        b_np, b_py, tb = _make_strided_triple(rng, (2, 3, 1), dt, dev)
        got = dd.where(c_np, a_np, b_np)
        _check_tensor(got, torch.where(tc, ta, tb), f"where broadcast strided ({dt.name})")
        _check_matches_python(got, dd.where(c_py, a_py, b_py), f"where broadcast strided ({dt.name})")

    # 0-D where
    c0_t = dd.tensor(True, dtype=dd.bool, device=dev)
    c0_f = dd.tensor(False, dtype=dd.bool, device=dev)
    check.equal(dd.where(c0_t, 3.5, -4.5).item(), 3.5, label="0-D where True")
    check.equal(dd.where(c0_f, 3.5, -4.5).item(), -4.5, label="0-D where False")

    # Empty where
    ce = dd.zeros((2, 0, 3), dtype=dd.bool, device=dev)
    ae = dd.zeros((2, 0, 3), dtype=dd.float32, device=dev)
    check.equal(dd.where(ce, ae, ae).shape, (2, 0, 3), label="empty where shape")


@case("in-place aliasing and direct overlapping buffer binary/unary calls")
def inplace_aliasing_and_overlap(ctx):
    dev = dd.device("numpy")

    # In-place tensor ops: dst is a
    d = dd.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=dd.float32, device=dev)
    t = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=torch.float32)
    d.add_(d)
    t.add_(t)
    _check_tensor(d, t, "d.add_(d)")
    d.mul_(dd.tensor([2.0, -1.0, 0.5], dtype=dd.float32, device=dev))
    t.mul_(torch.tensor([2.0, -1.0, 0.5], dtype=torch.float32))
    _check_tensor(d, t, "d.mul_(broadcast)")

    # Direct dev.binary where dst aliases a and overlaps transposed b in one buffer:
    # A = [[0, 1, 2], [3, 4, 5], [6, 7, 8]]; A_out = A - A^T must be skew-symmetric!
    buf = dev.upload(list(range(9)), dd.float64)
    v_row = dd.View(buf, 0, (3, 3), (3, 1))
    v_col = dd.View(buf, 0, (3, 3), (1, 3))
    dev.binary("sub", v_row, v_row, v_col)
    expected_skew = [0.0, -2.0, -4.0, 2.0, 0.0, -2.0, 4.0, 2.0, 0.0]
    check.equal(
        dev.download(buf),
        expected_skew,
        label="direct dev.binary('sub', v_row, v_row, v_col) (must gather both inputs before writing)",
    )

    # Direct dev.unary where dst overlaps transposed src in one buffer
    buf2 = dev.upload([1.0, 2.0, 3.0, 4.0], dd.float64)
    dev.unary("neg", dd.View(buf2, 0, (2, 2), (2, 1)), dd.View(buf2, 0, (2, 2), (1, 2)))
    check.equal(
        dev.download(buf2),
        [-1.0, -3.0, -2.0, -4.0],
        label="direct dev.unary('neg', v_row, v_col) on shared buffer",
    )

    # Direct dev.where where dst aliases a and overlaps transposed b in one buffer
    buf3 = dev.upload(list(range(9)), dd.float64)
    cond3 = dev.upload([True, False, True, False, True, False, True, False, True], dd.bool)
    v3_row = dd.View(buf3, 0, (3, 3), (3, 1))
    v3_col = dd.View(buf3, 0, (3, 3), (1, 3))
    v3_cond = dd.View(cond3, 0, (3, 3), (3, 1))
    dev.where(v3_row, v3_cond, v3_row, v3_col)
    check.equal(
        dev.download(buf3),
        [0.0, 3.0, 2.0, 1.0, 4.0, 7.0, 6.0, 5.0, 8.0],
        label="direct dev.where(v_row, cond, v_row, v_col) on shared buffer",
    )

    # Non-contiguous and non-zero-offset dst for unary, binary, and where (sentinels untouched)
    a_nc = dev.upload([10.0, 20.0, 30.0, 40.0], dd.float64)
    b_nc = dev.upload([1.0, 2.0, 3.0, 4.0], dd.float64)
    c_nc = dev.upload([True, False, False, True], dd.bool)
    va_nc = dd.View(a_nc, 0, (2, 2), (2, 1))
    vb_nc = dd.View(b_nc, 0, (2, 2), (2, 1))
    vc_nc = dd.View(c_nc, 0, (2, 2), (2, 1))

    du_buf = dev.upload([-99.0] * 10, dd.float64)
    dev.unary("neg", dd.View(du_buf, 1, (2, 2), (4, 2)), vb_nc)
    check.equal(
        dev.download(du_buf),
        [-99.0, -1.0, -99.0, -2.0, -99.0, -3.0, -99.0, -4.0, -99.0, -99.0],
        label="dev.unary into non-contiguous offset dst leaves sentinel cells untouched",
    )

    db_buf = dev.upload([-99.0] * 10, dd.float64)
    dev.binary("add", dd.View(db_buf, 1, (2, 2), (4, 2)), va_nc, vb_nc)
    check.equal(
        dev.download(db_buf),
        [-99.0, 11.0, -99.0, 22.0, -99.0, 33.0, -99.0, 44.0, -99.0, -99.0],
        label="dev.binary into non-contiguous offset dst leaves sentinel cells untouched",
    )

    dw_buf = dev.upload([-99.0] * 10, dd.float64)
    dev.where(dd.View(dw_buf, 1, (2, 2), (4, 2)), vc_nc, va_nc, vb_nc)
    check.equal(
        dev.download(dw_buf),
        [-99.0, 10.0, -99.0, 2.0, -99.0, 3.0, -99.0, 40.0, -99.0, -99.0],
        label="dev.where into non-contiguous offset dst leaves sentinel cells untouched",
    )


@case("random strided and broadcast elementwise expressions match PyTorch and python device")
def random_elementwise_property(ctx):
    dev = dd.device("numpy")

    def prop(rng):
        py_rng = random.Random(int(rng.integers(0, 2**31 - 1)))
        dt = py_rng.choice((dd.float32, dd.float64))
        a_np, a_py, ta = _make_strided_triple(py_rng, (2, 3, 4), dt, dev)
        b_np, b_py, tb = _make_strided_triple(py_rng, (1, 3, 1), dt, dev)
        c_np, c_py, tc = _make_strided_triple(py_rng, (2, 1, 4), dd.bool, dev)

        expr_np = dd.where(c_np, (a_np - b_np).tanh(), dd.maximum(a_np, b_np) * 0.5)
        expr_py = dd.where(c_py, (a_py - b_py).tanh(), dd.maximum(a_py, b_py) * 0.5)
        expr_t = torch.where(tc, (ta - tb).tanh(), torch.maximum(ta, tb) * 0.5)
        _check_tensor(expr_np, expr_t, f"random elementwise expression ({dt.name})")
        _check_matches_python(expr_np, expr_py, f"random elementwise expression ({dt.name})")

    check.forall(prop, trials=12)

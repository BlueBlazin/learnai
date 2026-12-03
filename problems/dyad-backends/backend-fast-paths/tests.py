"""Tests for backend-fast-paths, a lesson of the chain `backends`."""

import math
import random
import statistics
import time

import numpy as np
import torch

import dyad as dd
from learnai.judge import case, check

TORCH_DTYPE = {
    dd.float32: torch.float32,
    dd.float64: torch.float64,
    dd.int64: torch.int64,
    dd.bool: torch.bool,
}
ALL_DTYPES = (dd.float32, dd.float64, dd.int64, dd.bool)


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


def _check_dyad(fast_t, plain_t, what, rule=None, tol=None):
    check.equal(fast_t.shape, plain_t.shape, label=f"{what} shape")
    check.that(
        fast_t.dtype is plain_t.dtype,
        f"{what} dtype mismatch: FastNumpyDevice={fast_t.dtype}, NumpyDevice={plain_t.dtype}",
    )
    if tol is None:
        tol = 0.0 if fast_t.dtype.category < 2 else (1e-5 if fast_t.dtype is dd.float32 else 1e-12)
    fv, pv = fast_t.tolist(), plain_t.tolist()
    suffix = f"; {rule}" if rule else ""
    check.that(
        _close(fv, pv, tol),
        f"{what}: FastNumpyDevice disagrees with plain NumpyDevice{suffix}",
        f"plain: {pv!r}\nfast:  {fv!r}",
    )


def _check_torch(d, t, what, rule=None, tol=None):
    check.equal(d.shape, tuple(t.shape), label=f"{what} shape")
    check.equal(TORCH_DTYPE[d.dtype], t.dtype, label=f"{what} dtype")
    if tol is None:
        tol = 0.0 if d.dtype.category < 2 else (1e-5 if d.dtype is dd.float32 else 1e-12)
    dv, tv = d.tolist(), t.tolist()
    suffix = f"; {rule}" if rule else ""
    check.that(
        _close(dv, tv, tol),
        f"{what}: values do not match PyTorch{suffix}",
        f"expected: {tv!r}\ngot:      {dv!r}",
    )


def _rand_values(rng, n, dtype):
    if dtype is dd.bool:
        return [rng.random() < 0.5 for _ in range(n)]
    if dtype is dd.int64:
        return [rng.randint(-4, 4) for _ in range(n)]
    return [round(rng.uniform(-2.5, 2.5), 3) for _ in range(n)]


def _make_strided_triple(rng, shape, dtype, fast, plain):
    if not shape or 0 in shape:
        if 0 in shape:
            return (
                dd.zeros(shape, dtype=dtype, device=fast),
                dd.zeros(shape, dtype=dtype, device=plain),
                torch.zeros(shape, dtype=TORCH_DTYPE[dtype]),
            )
        v = _rand_values(rng, 1, dtype)[0]
        return (
            dd.tensor(v, dtype=dtype, device=fast),
            dd.tensor(v, dtype=dtype, device=plain),
            torch.tensor(v, dtype=TORCH_DTYPE[dtype]),
        )
    order = list(range(len(shape)))
    rng.shuffle(order)
    big = tuple(2 * shape[d] + 1 for d in order)
    flat = _rand_values(rng, math.prod(big), dtype)
    df = dd.tensor(flat, dtype=dtype, device=fast).reshape(big)
    dp = dd.tensor(flat, dtype=dtype, device=plain).reshape(big)
    t = torch.tensor(flat, dtype=TORCH_DTYPE[dtype]).reshape(big)
    steps = (slice(1, None, 2),) * len(shape)
    back = [order.index(axis) for axis in range(len(shape))]
    return df[steps].permute(*back), dp[steps].permute(*back), t[steps].permute(*back)


def _median_speedup(fn_plain, fn_fast, *, inner=15, rounds=7):
    """Interleaved median speedup of fn_fast over fn_plain."""
    fn_plain()
    fn_fast()
    ratios = []
    for r in range(rounds):
        if r % 2 == 0:
            t0 = time.perf_counter()
            for _ in range(inner):
                fn_plain()
            tp = time.perf_counter() - t0
            t0 = time.perf_counter()
            for _ in range(inner):
                fn_fast()
            tf = time.perf_counter() - t0
        else:
            t0 = time.perf_counter()
            for _ in range(inner):
                fn_fast()
            tf = time.perf_counter() - t0
            t0 = time.perf_counter()
            for _ in range(inner):
                fn_plain()
            tp = time.perf_counter() - t0
        ratios.append(tp / max(tf, 1e-12))
    return statistics.median(ratios)


@case("worked example: is_contiguous, coalesce_axes, as_numpy_view, and registration", public=True)
def worked_example(ctx):
    sol = ctx.solution
    check.that(
        isinstance(dd.device("numpy"), sol.FastNumpyDevice),
        "dd.device('numpy') must be an instance of FastNumpyDevice",
    )

    # 1. is_contiguous
    check.equal(sol.is_contiguous(dd.View(None, 0, (2, 3, 4), (12, 4, 1))), True, label="contiguous (2,3,4)")
    check.equal(
        sol.is_contiguous(dd.View(None, 7, (2, 1, 4), (4, 99, 1))),
        True,
        label="contiguous with size-1 axis (size-1 stride must be ignored)",
    )
    check.equal(
        sol.is_contiguous(dd.View(None, 0, (2, 3, 1), (3, 1, 99))),
        True,
        label="contiguous with trailing size-1 axis (trailing size-1 stride must be ignored)",
    )
    check.equal(
        sol.is_contiguous(dd.View(None, 0, (1,), (0,))),
        True,
        label="all-ones (1,) view with stride (0,) is contiguous",
    )
    check.equal(sol.is_contiguous(dd.View(None, 0, (2, 0, 4), (99, 99, 99))), True, label="empty view is contiguous")
    check.equal(sol.is_contiguous(dd.View(None, 3, (), ())), True, label="0-D view is contiguous")
    check.equal(sol.is_contiguous(dd.View(None, 0, (3, 2, 4), (4, 12, 1))), False, label="transposed view")
    check.equal(sol.is_contiguous(dd.View(None, 0, (4,), (2,))), False, label="stepped view")
    check.equal(sol.is_contiguous(dd.View(None, 0, (2, 3), (0, 1))), False, label="broadcast view")

    # 2. coalesce_axes
    va = dd.View(None, 0, (2, 3, 4), (12, 4, 1))
    vb = dd.View(None, 5, (2, 3, 4), (12, 4, 1))
    ca, cb = sol.coalesce_axes((va, vb))
    check.equal(ca.shape, (24,), label="coalesced contiguous shape")
    check.equal(ca.strides, (1,), label="coalesced contiguous a strides")
    check.equal(cb.strides, (1,), label="coalesced contiguous b strides")
    check.equal(cb.offset, 5, label="coalesced offset preserved")

    vc = dd.View(None, 0, (2, 3, 4), (0, 0, 1))
    ca2, cc2 = sol.coalesce_axes((va, vc))
    check.equal(
        ca2.shape,
        (6, 4),
        label="coalesced broadcast shape (must check strides in EVERY operand)",
    )
    check.equal(ca2.strides, (4, 1), label="coalesced broadcast a strides")
    check.equal(cc2.strides, (0, 1), label="coalesced broadcast c strides")

    v1 = dd.View(None, 2, (1, 1, 1), (5, 3, 1))
    (c1,) = sol.coalesce_axes((v1,))
    check.equal(c1.shape, (), label="all-ones shape coalesces to 0-D")
    check.equal(c1.strides, (), label="all-ones strides coalesce to ()")
    check.equal(c1.offset, 2, label="all-ones offset preserved")

    # 3. as_numpy_view (values, zero-copy memory sharing, write-through)
    buf = np.arange(24, dtype=np.float32)
    arr = sol.as_numpy_view(dd.View(buf, 2, (2, 3), (6, 2)))
    check.that(
        np.shares_memory(arr, buf),
        "as_numpy_view must return a zero-copy view sharing memory with view.buffer",
    )
    check.equal(arr.tolist(), [[2.0, 4.0, 6.0], [8.0, 10.0, 12.0]], label="as_numpy_view values")
    arr[1, 2] = -99.0
    check.equal(float(buf[12]), -99.0, label="writing through as_numpy_view mutates underlying buffer")


@case("FastNumpyDevice contiguous and offset slices match plain NumpyDevice and PyTorch", public=True)
def fast_kernels_contiguous_and_offset(ctx):
    sol = ctx.solution
    plain = sol.NumpyDevice()
    fast = sol.FastNumpyDevice()
    rng = random.Random(50)

    for dt in ALL_DTYPES:
        flat_a = _rand_values(rng, 30, dt)
        flat_b = _rand_values(rng, 30, dt)
        af = dd.tensor(flat_a, dtype=dt, device=fast)
        ap = dd.tensor(flat_a, dtype=dt, device=plain)
        bf = dd.tensor(flat_b, dtype=dt, device=fast)
        bp = dd.tensor(flat_b, dtype=dt, device=plain)
        ta = torch.tensor(flat_a, dtype=TORCH_DTYPE[dt])
        tb = torch.tensor(flat_b, dtype=TORCH_DTYPE[dt])

        # Contiguous views with NON-ZERO offsets!
        sa_f, sa_p, sa_t = af[3:15].reshape(3, 4), ap[3:15].reshape(3, 4), ta[3:15].reshape(3, 4)
        sb_f, sb_p, sb_t = bf[7:19].reshape(3, 4), bp[7:19].reshape(3, 4), tb[7:19].reshape(3, 4)

        _check_dyad(sa_f.clone(), sa_p.clone(), f"offset contiguous clone {dt.name}")
        _check_torch(sa_f.clone(), sa_t.clone(), f"offset contiguous clone {dt.name}")

        if dt is dd.bool:
            _check_dyad(~sa_f, ~sa_p, "offset contiguous logical_not")
            _check_dyad(sa_f & sb_f, sa_p & sb_p, "offset contiguous logical_and")
            _check_dyad(sa_f | sb_f, sa_p | sb_p, "offset contiguous logical_or")
            _check_dyad(sa_f.all(dim=1), sa_p.all(dim=1), "offset contiguous bool all")
            _check_dyad(sa_f.any(dim=0), sa_p.any(dim=0), "offset contiguous bool any")
        else:
            _check_dyad(sa_f + sb_f, sa_p + sb_p, f"offset contiguous add {dt.name}")
            _check_torch(sa_f + sb_f, sa_t + sb_t, f"offset contiguous add {dt.name}")
            _check_dyad(-sa_f, -sa_p, f"offset contiguous neg {dt.name}")
            _check_dyad(sa_f.sum(dim=1), sa_p.sum(dim=1), f"offset contiguous sum {dt.name}")
            _check_dyad(sa_f.amax(dim=0), sa_p.amax(dim=0), f"offset contiguous amax {dt.name}")
            _check_dyad(sa_f @ sb_f.mT, sa_p @ sb_p.mT, f"offset contiguous matmul {dt.name}")

        cond_f = dd.tensor(_rand_values(rng, 18, dd.bool), dtype=dd.bool, device=fast)[2:14].reshape(3, 4)
        cond_p = cond_f.to(plain)
        _check_dyad(dd.where(cond_f, sa_f, sb_f), dd.where(cond_p, sa_p, sb_p), f"offset where {dt.name}")

    # Direct non-zero-offset contiguous dst for unary, binary, and where (sentinels untouched)
    src_a = fast.upload([9.0, 10.0, 20.0, 30.0, 40.0], dd.float64)
    src_b = fast.upload([9.0, 1.0, 2.0, 3.0, 4.0], dd.float64)
    src_c = fast.upload([False, True, False, False, True], dd.bool)
    va_o = dd.View(src_a, 1, (2, 2), (2, 1))
    vb_o = dd.View(src_b, 1, (2, 2), (2, 1))
    vc_o = dd.View(src_c, 1, (2, 2), (2, 1))

    du_o = fast.upload([-99.0] * 10, dd.float64)
    fast.unary("neg", dd.View(du_o, 2, (2, 2), (2, 1)), vb_o)
    check.equal(
        fast.download(du_o),
        [-99.0, -99.0, -1.0, -2.0, -3.0, -4.0, -99.0, -99.0, -99.0, -99.0],
        label="FastNumpyDevice.unary with non-zero-offset contiguous dst leaves sentinels untouched",
    )

    db_o = fast.upload([-99.0] * 10, dd.float64)
    fast.binary("add", dd.View(db_o, 2, (2, 2), (2, 1)), va_o, vb_o)
    check.equal(
        fast.download(db_o),
        [-99.0, -99.0, 11.0, 22.0, 33.0, 44.0, -99.0, -99.0, -99.0, -99.0],
        label="FastNumpyDevice.binary with non-zero-offset contiguous dst leaves sentinels untouched",
    )

    dw_o = fast.upload([-99.0] * 10, dd.float64)
    fast.where(dd.View(dw_o, 2, (2, 2), (2, 1)), vc_o, va_o, vb_o)
    check.equal(
        fast.download(dw_o),
        [-99.0, -99.0, 10.0, 2.0, 3.0, 40.0, -99.0, -99.0, -99.0, -99.0],
        label="FastNumpyDevice.where with non-zero-offset contiguous dst leaves sentinels untouched",
    )

    xf_off = dd.arange(20, dtype=dd.float32, device=fast)
    xp_off = dd.arange(20, dtype=dd.float32, device=plain)
    xf_off[3:15].add_(10.0)
    xp_off[3:15].add_(10.0)
    _check_dyad(xf_off, xp_off, "offset contiguous slice in-place add_")

    # Direct reduce MUST preserve pre-existing initial values in dst.buffer
    dst_f = fast.upload([10.0, 20.0], dd.float32)
    src_f = fast.upload([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dd.float32)
    fast.reduce("add", dd.View(dst_f, 0, (2, 3), (1, 0)), dd.View(src_f, 0, (2, 3), (3, 1)))
    check.equal(
        fast.download(dst_f),
        [16.0, 35.0],
        label="FastNumpyDevice.reduce must combine with existing dst.buffer values (not overwrite)",
    )


@case("FastNumpyDevice strided, broadcast, overlapping, in-place, 0-D, and empty views", public=True)
def fast_kernels_strided_broadcast_and_overlap(ctx):
    sol = ctx.solution
    plain = sol.NumpyDevice()
    fast = sol.FastNumpyDevice()
    rng = random.Random(51)

    # Strided + broadcast arithmetic, where, reductions, matmul
    for dt in (dd.float32, dd.float64, dd.int64):
        af, ap, ta = _make_strided_triple(rng, (2, 3, 4), dt, fast, plain)
        bf, bp, tb = _make_strided_triple(rng, (1, 4), dt, fast, plain)
        _check_dyad(af + bf, ap + bp, f"strided broadcast add {dt.name}")
        _check_torch(af + bf, ta + tb, f"strided broadcast add {dt.name}")
        _check_dyad(af.sum(dim=(0, 2)), ap.sum(dim=(0, 2)), f"strided multi-dim sum {dt.name}")
        _check_dyad(af.amin(dim=1, keepdim=True), ap.amin(dim=1, keepdim=True), f"strided amin {dt.name}")
        cf, cp, tc = _make_strided_triple(rng, (2, 4, 5), dt, fast, plain)
        _check_dyad(af @ cf, ap @ cp, f"strided batched matmul {dt.name}")
        _check_torch(af @ cf, ta @ tc, f"strided batched matmul {dt.name}")

    # Overlapping unfold windows (reads and arithmetic)
    uf = dd.arange(10, dtype=dd.float32, device=fast).unfold(0, 4, 2)
    up = dd.arange(10, dtype=dd.float32, device=plain).unfold(0, 4, 2)
    _check_dyad(uf.clone(), up.clone(), "unfold clone")
    _check_dyad(uf * 2.0 + 1.0, up * 2.0 + 1.0, "unfold arith")
    _check_dyad(uf.sum(dim=1), up.sum(dim=1), "unfold reduce")

    # Same-buffer overlapping copy and in-place binary aliasing
    xf = dd.arange(10, dtype=dd.float32, device=fast)
    xp = dd.arange(10, dtype=dd.float32, device=plain)
    xf[5:].copy_(xf[:5])
    xp[5:].copy_(xp[:5])
    _check_dyad(xf, xp, "same-buffer slice copy")
    fast.copy(xf[1:6]._operand(), xf[0:5]._operand())
    plain.copy(xp[1:6]._operand(), xp[0:5]._operand())
    _check_dyad(xf, xp, "direct overlapping forward self-copy")
    xf.add_(xf)
    xp.add_(xp)
    _check_dyad(xf, xp, "in-place self add_")

    # Expanded stride-0 fill
    ef = dd.zeros((3, 1), dtype=dd.float32, device=fast)
    ef.expand(3, 4).fill_(4.5)
    check.equal(ef.tolist(), [[4.5], [4.5], [4.5]], label="expanded stride-0 fill")

    # 0-D and empty shapes
    z0f = dd.tensor(3.5, dtype=dd.float64, device=fast)
    z0p = dd.tensor(3.5, dtype=dd.float64, device=plain)
    _check_dyad((z0f + 2.0).sum(), (z0p + 2.0).sum(), "0-D add and sum")
    emp_f = dd.zeros((2, 0, 3), dtype=dd.float32, device=fast)
    emp_p = dd.zeros((2, 0, 3), dtype=dd.float32, device=plain)
    _check_dyad(emp_f.sum(dim=1), emp_p.sum(dim=1), "empty sum dim=1")
    _check_dyad(emp_f.clone(), emp_p.clone(), "empty clone")


@case("speed: FastNumpyDevice beats plain NumpyDevice on contiguous, broadcast, reduce, and matmul", public=True)
def speed_contiguous_and_broadcast_vs_plain(ctx):
    sol = ctx.solution
    plain = sol.NumpyDevice()
    fast = sol.FastNumpyDevice()
    rng = random.Random(52)

    ap = dd.randn(256, 256, generator=rng, dtype=dd.float32, device=plain)
    bp = dd.randn(256, 256, generator=rng, dtype=dd.float32, device=plain)
    af = ap.to(fast)
    bf = bp.to(fast)

    b1p = dd.randn(1, 256, generator=rng, dtype=dd.float32, device=plain)
    b1f = b1p.to(fast)

    mp1 = dd.randn(16, 64, 64, generator=rng, dtype=dd.float32, device=plain)
    mp2 = dd.randn(16, 64, 64, generator=rng, dtype=dd.float32, device=plain)
    mf1 = mp1.to(fast)
    mf2 = mp2.to(fast)

    cp = ap > 0.0
    cf = cp.to(fast)
    fill_p = dd.zeros((256, 256), dtype=dd.float32, device=plain)
    fill_f = dd.zeros((256, 256), dtype=dd.float32, device=fast)

    benchmarks = [
        ("add_speedup", "contiguous (256, 256) add", lambda: ap + bp, lambda: af + bf, 2.0, 15),
        ("fill_speedup", "contiguous (256, 256) fill_", lambda: fill_p.fill_(3.25), lambda: fill_f.fill_(3.25), 1.5, 15),
        ("unary_speedup", "contiguous (256, 256) neg", lambda: -ap, lambda: -af, 1.5, 15),
        ("where_speedup", "contiguous (256, 256) where", lambda: dd.where(cp, ap, bp), lambda: dd.where(cf, af, bf), 1.5, 15),
        ("sum_speedup", "contiguous (256, 256) sum(dim=1)", lambda: ap.sum(dim=1), lambda: af.sum(dim=1), 2.0, 15),
        ("clone_speedup", "contiguous (256, 256) clone", lambda: ap.clone(), lambda: af.clone(), 2.0, 15),
        (
            "broadcast_add_speedup",
            "broadcast (256, 256) + (1, 256) add",
            lambda: ap + b1p,
            lambda: af + b1f,
            1.5,
            15,
        ),
        (
            "matmul_speedup",
            "batched (16, 64, 64) matmul",
            lambda: mp1 @ mp2,
            lambda: mf1 @ mf2,
            1.5,
            8,
        ),
    ]

    for metric_name, desc, fn_p, fn_f, min_ratio, inner in benchmarks:
        # Correctness guard before timing
        _check_dyad(fn_f(), fn_p(), f"speed benchmark output for {desc}")
        ratio = _median_speedup(fn_p, fn_f, inner=inner, rounds=7)
        ctx.metric(metric_name, round(ratio, 2), "x")
        check.that(
            ratio >= min_ratio,
            f"{desc}: speedup {ratio:.2f}x is below the required {min_ratio:.1f}x over plain NumpyDevice",
            f"median speedup over 7 interleaved rounds: {ratio:.2f}x (required >= {min_ratio:.1f}x)",
        )


@case("coalesce_axes and as_numpy_view edge cases across all 4 dtypes")
def coalesce_and_view_edge_cases(ctx):
    sol = ctx.solution

    # Multi-operand (3 views) coalescing with size-1 axes and partial breaks
    # shape (1, 2, 1, 3, 4):
    # v0 strides (99, 12, 77, 4, 1) -> kept (2, 3, 4), strides (12, 4, 1)
    # v1 strides (0, 24, 0, 8, 2)   -> kept (2, 3, 4), strides (24, 8, 2)  (24==3*8, 8==4*2 -> merges all!)
    # v2 strides (0, 6, 0, 1, 2)    -> kept (2, 3, 4), strides (6, 1, 2)   (1!=4*2, 6!=3*1 -> no merge!)
    v0 = dd.View(None, 1, (1, 2, 1, 3, 4), (99, 12, 77, 4, 1))
    v1 = dd.View(None, 2, (1, 2, 1, 3, 4), (0, 24, 0, 8, 2))
    c0, c1 = sol.coalesce_axes((v0, v1))
    check.equal(c0.shape, (24,), label="coalesce scaled-contiguous 2 views")
    check.equal(c0.strides, (1,), label="v0 coalesced stride")
    check.equal(c1.strides, (2,), label="v1 coalesced stride (non-unit innermost stride)")

    v2 = dd.View(None, 3, (1, 2, 1, 3, 4), (0, 6, 0, 1, 2))
    d0, d1, d2 = sol.coalesce_axes((v0, v1, v2))
    check.equal(d0.shape, (2, 3, 4), label="3rd view prevents merge, size-1 axes dropped")
    check.equal(d0.strides, (12, 4, 1), label="3-view v0 strides")
    check.equal(d1.strides, (24, 8, 2), label="3-view v1 strides")
    check.equal(d2.strides, (6, 1, 2), label="3-view v2 strides")

    # Empty view (including with size-1 axes) returned unchanged
    ve = dd.View(None, 0, (2, 0, 3), (0, 3, 1))
    (ce,) = sol.coalesce_axes((ve,))
    check.equal(ce.shape, (2, 0, 3), label="empty view shape unchanged")

    ve1 = dd.View(None, 4, (1, 2, 0, 3), (99, 0, 3, 1))
    (ce1,) = sol.coalesce_axes((ve1,))
    check.equal(ce1.shape, (1, 2, 0, 3), label="empty view with size-1 axis shape unchanged")
    check.equal(ce1.strides, (99, 0, 3, 1), label="empty view with size-1 axis strides unchanged")
    check.equal(ce1.offset, 4, label="empty view with size-1 axis offset unchanged")

    # as_numpy_view byte strides across all 4 dtypes (1, 4, 8 bytes per element) + 0-D + empty
    for np_dt, vals in [
        (np.float32, [float(i) for i in range(12)]),
        (np.float64, [float(i) for i in range(12)]),
        (np.int64, list(range(12))),
        (np.bool_, [i % 2 == 0 for i in range(12)]),
    ]:
        buf = np.array(vals, dtype=np_dt)
        arr = sol.as_numpy_view(dd.View(buf, 1, (2, 3), (4, 2)))
        check.that(np.shares_memory(arr, buf), f"as_numpy_view shares memory for {np_dt}")
        check.equal(arr.dtype, np.dtype(np_dt), label=f"as_numpy_view dtype {np_dt}")
        check.equal(arr.tolist(), [[vals[1], vals[3], vals[5]], [vals[5], vals[7], vals[9]]], label=f"as_numpy_view {np_dt}")

        arr0 = sol.as_numpy_view(dd.View(buf, 3, (), ()))
        check.that(np.shares_memory(arr0, buf), f"0-D as_numpy_view shares memory for {np_dt}")
        check.equal(arr0.shape, (), label=f"0-D shape for {np_dt}")
        check.equal(arr0.item(), vals[3], label=f"0-D value for {np_dt}")

        arre = sol.as_numpy_view(dd.View(buf, 0, (2, 0, 3), (0, 3, 1)))
        check.equal(arre.shape, (2, 0, 3), label=f"empty shape for {np_dt}")
        check.equal(arre.dtype, np.dtype(np_dt), label=f"empty dtype for {np_dt}")


@case("direct kernel safety: overlapping destinations, cross-dtype casts, and matmul m==0")
def direct_kernel_aliasing_and_unfold_destinations(ctx):
    sol = ctx.solution
    plain = sol.NumpyDevice()
    fast = sol.FastNumpyDevice()
    rng = random.Random(53)

    # 1. Overlapping kept destination in reduce (unfold window!) MUST fall back to super().reduce
    dst_init = [1.0, 2.0, 3.0, 4.0, 5.0]
    src_vals = [float(i) for i in range(12)]
    df_buf = fast.upload(dst_init, dd.float32)
    dp_buf = plain.upload(dst_init, dd.float32)
    sf_buf = fast.upload(src_vals, dd.float32)
    sp_buf = plain.upload(src_vals, dd.float32)
    # dst shape (3, 2, 2) with strides (1, 1, 0): kept axes (3, 2) overlap at cells 1 and 2!
    fast.reduce("add", dd.View(df_buf, 0, (3, 2, 2), (1, 1, 0)), dd.View(sf_buf, 0, (3, 2, 2), (4, 2, 1)))
    plain.reduce("add", dd.View(dp_buf, 0, (3, 2, 2), (1, 1, 0)), dd.View(sp_buf, 0, (3, 2, 2), (4, 2, 1)))
    check.equal(
        fast.download(df_buf),
        plain.download(dp_buf),
        label="reduce into overlapping unfold destination must fall back to super().reduce",
    )

    # 2. Same-buffer reduce (dst.buffer is src.buffer) and reduce with no reduced axes
    sb_init = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    sbf = fast.upload(sb_init, dd.float64)
    sbp = plain.upload(sb_init, dd.float64)
    fast.reduce("add", dd.View(sbf, 0, (2, 3), (1, 0)), dd.View(sbf, 0, (2, 3), (3, 1)))
    plain.reduce("add", dd.View(sbp, 0, (2, 3), (1, 0)), dd.View(sbp, 0, (2, 3), (3, 1)))
    check.equal(fast.download(sbf), plain.download(sbp), label="same-buffer reduce")

    nr_f = fast.upload([10.0, 20.0, 30.0], dd.float32)
    nr_p = plain.upload([10.0, 20.0, 30.0], dd.float32)
    ns_f = fast.upload([1.0, 2.0, 3.0], dd.float32)
    ns_p = plain.upload([1.0, 2.0, 3.0], dd.float32)
    fast.reduce("add", dd.View(nr_f, 0, (3,), (1,)), dd.View(ns_f, 0, (3,), (1,)))
    plain.reduce("add", dd.View(nr_p, 0, (3,), (1,)), dd.View(ns_p, 0, (3,), (1,)))
    check.equal(fast.download(nr_f), plain.download(nr_p), label="reduce with no stride-0 axes")

    # 3. All 16 cross-dtype casts on strided views
    for src_dt in ALL_DTYPES:
        for dst_dt in ALL_DTYPES:
            sf, sp, _ = _make_strided_triple(rng, (2, 3, 4), src_dt, fast, plain)
            _check_dyad(sf.to(dst_dt), sp.to(dst_dt), f"fast cast {src_dt.name}->{dst_dt.name}")

    # 4. Direct matmul with m==0 into non-zero offset dst, and overlapping dst fallback
    dm_f = fast.upload([7.0, 8.0, 9.0, 10.0, 11.0, 12.0], dd.float32)
    dm_p = plain.upload([7.0, 8.0, 9.0, 10.0, 11.0, 12.0], dd.float32)
    fast.matmul(
        dd.View(dm_f, 1, (1, 2, 2), (4, 2, 1)),
        dd.View(fast.allocate(0, dd.float32), 0, (1, 2, 0), (0, 0, 1)),
        dd.View(fast.allocate(0, dd.float32), 0, (1, 0, 2), (0, 2, 1)),
    )
    plain.matmul(
        dd.View(dm_p, 1, (1, 2, 2), (4, 2, 1)),
        dd.View(plain.allocate(0, dd.float32), 0, (1, 2, 0), (0, 0, 1)),
        dd.View(plain.allocate(0, dd.float32), 0, (1, 0, 2), (0, 2, 1)),
    )
    check.equal(fast.download(dm_f), plain.download(dm_p), label="FastNumpyDevice.matmul m==0 zero-fill")

    a_ov_f = fast.upload([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], dd.float32)
    b_ov_f = fast.upload([1.0, 0.0, 0.0, 1.0, 2.0, 1.0, 1.0, 2.0], dd.float32)
    d_ov_f = fast.upload([-1.0] * 6, dd.float32)
    a_ov_p = plain.upload([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], dd.float32)
    b_ov_p = plain.upload([1.0, 0.0, 0.0, 1.0, 2.0, 1.0, 1.0, 2.0], dd.float32)
    d_ov_p = plain.upload([-1.0] * 6, dd.float32)
    fast.matmul(
        dd.View(d_ov_f, 0, (2, 2, 2), (2, 1, 1)),
        dd.View(a_ov_f, 0, (2, 2, 2), (4, 2, 1)),
        dd.View(b_ov_f, 0, (2, 2, 2), (4, 2, 1)),
    )
    plain.matmul(
        dd.View(d_ov_p, 0, (2, 2, 2), (2, 1, 1)),
        dd.View(a_ov_p, 0, (2, 2, 2), (4, 2, 1)),
        dd.View(b_ov_p, 0, (2, 2, 2), (4, 2, 1)),
    )
    check.equal(
        fast.download(d_ov_f),
        plain.download(d_ov_p),
        label="FastNumpyDevice.matmul overlapping dst fallback",
    )


@case("random strided, broadcast, and reduction operations match plain NumpyDevice and PyTorch")
def random_fast_vs_plain_property(ctx):
    sol = ctx.solution
    plain = sol.NumpyDevice()
    fast = sol.FastNumpyDevice()

    def prop(rng):
        py_rng = random.Random(int(rng.integers(0, 2**31 - 1)))
        dt = py_rng.choice((dd.float32, dd.float64, dd.int64))
        s0, s1, s2 = py_rng.randint(2, 4), py_rng.randint(2, 4), py_rng.randint(2, 4)
        af, ap, ta = _make_strided_triple(py_rng, (s0, s1, s2), dt, fast, plain)
        bf, bp, tb = _make_strided_triple(py_rng, (1, s1, 1), dt, fast, plain)
        cf, cp, tc = _make_strided_triple(py_rng, (s0, 1, s2), dd.bool, fast, plain)

        res_f = dd.where(cf, af + bf, af - bf)
        res_p = dd.where(cp, ap + bp, ap - bp)
        res_t = torch.where(tc, ta + tb, ta - tb)
        _check_dyad(res_f, res_p, f"random where+arith {dt.name}")
        _check_torch(res_f, res_t, f"random where+arith {dt.name}")

        dim = py_rng.choice((0, 1, 2, (0, 2)))
        _check_dyad(res_f.sum(dim=dim), res_p.sum(dim=dim), f"random sum dim={dim} {dt.name}")
        _check_dyad(res_f.amax(dim=dim), res_p.amax(dim=dim), f"random amax dim={dim} {dt.name}")

        m2f, m2p, tm2 = _make_strided_triple(py_rng, (1, s2, 3), dt, fast, plain)
        _check_dyad(af @ m2f, ap @ m2p, f"random broadcast matmul {dt.name}")
        _check_torch(af @ m2f, ta @ tm2, f"random broadcast matmul {dt.name}")

    check.forall(prop, trials=12)

"""Tests for backend-webgpu-reduce-matmul, a lesson of the chain `backends`."""

import math
import random

import torch

import dyad as dd
from learnai.judge import case, check

TORCH_DTYPE = {
    dd.float32: torch.float32,
    dd.int64: torch.int64,
    dd.bool: torch.bool,
}


def _close(a, b, tol=1e-4):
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


def _check_torch(d, t, what, rule=None, tol=None):
    check.equal(d.shape, tuple(t.shape), label=f"{what} shape")
    check.equal(TORCH_DTYPE[d.dtype], t.dtype, label=f"{what} dtype")
    if tol is None:
        tol = 0.0 if d.dtype.category < 2 else 1e-4
    dv, tv = d.tolist(), t.tolist()
    suffix = f"; {rule}" if rule else ""
    check.that(
        _close(dv, tv, tol),
        f"{what}: WebGPU result disagrees with PyTorch{suffix}",
        f"expected: {tv!r}\ngot:      {dv!r}",
    )


def _rand_values(rng, n, dtype):
    if dtype is dd.bool:
        return [rng.random() < 0.5 for _ in range(n)]
    if dtype is dd.int64:
        return [rng.randint(-5, 5) for _ in range(n)]
    return [round(rng.uniform(-2.5, 2.5), 2) for _ in range(n)]


def _make_pair(rng, shape, dtype, dev):
    n = math.prod(shape) if shape else 1
    flat = _rand_values(rng, n, dtype)
    if not shape:
        return dd.tensor(flat[0], dtype=dtype, device=dev), torch.tensor(
            flat[0], dtype=TORCH_DTYPE[dtype]
        )
    d = dd.tensor(flat, dtype=dtype, device=dev).reshape(shape)
    t = torch.tensor(flat, dtype=TORCH_DTYPE[dtype]).reshape(shape)
    return d, t


def _make_strided_pair(rng, shape, dtype, dev):
    if not shape or 0 in shape:
        return _make_pair(rng, shape, dtype, dev)
    order = list(range(len(shape)))
    rng.shuffle(order)
    big = tuple(2 * shape[d] + 1 for d in order)
    flat = _rand_values(rng, math.prod(big), dtype)
    d = dd.tensor(flat, dtype=dtype, device=dev).reshape(big)
    t = torch.tensor(flat, dtype=TORCH_DTYPE[dtype]).reshape(big)
    steps = (slice(1, None, 2),) * len(shape)
    back = [order.index(axis) for axis in range(len(shape))]
    return d[steps].permute(*back), t[steps].permute(*back)


@case("worked example: initial dst, NaN propagation, batched matmul, errors, and cache", public=True, requires="webgpu")
def worked_example_and_errors(ctx):
    sol = ctx.solution
    dev = dd.device("webgpu")

    # 1. Direct reduce preserving non-zero initial dst
    src = dd.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=dd.float32, device=dev)
    dst_buf = dev.upload([10.0, 20.0], dd.float32)
    dst_view = dd.View(dst_buf, 0, (2, 3), (1, 0))
    dev.reduce("add", dst_view, src._operand())
    check.equal(
        dev.download(dst_buf),
        [16.0, 35.0],
        label="direct reduce must fold into existing dst values, not overwrite with 0",
    )
    check.equal(src.sum().item(), 21.0, label="worked example full-tensor sum")

    # 2. NaN propagation in maximum/minimum
    dn = dd.tensor([[1.0, float("nan"), 3.0], [-5.0, -2.0, -1.0]], dtype=dd.float32, device=dev)
    tn = torch.tensor([[1.0, float("nan"), 3.0], [-5.0, -2.0, -1.0]], dtype=torch.float32)
    _check_torch(dn.amax(dim=1), tn.amax(dim=1), "amax NaN propagation", rule="use fmax_nan on float32")
    _check_torch(dn.amin(dim=1), tn.amin(dim=1), "amin NaN propagation", rule="use fmin_nan on float32")

    # 3. Batched matmul worked example
    a = dd.tensor(
        [[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], [[2.0, 0.0, 1.0], [0.0, 3.0, -1.0]]],
        dtype=dd.float32,
        device=dev,
    )
    b = dd.tensor(
        [[[1.0, 0.0], [0.0, 2.0], [1.0, 1.0]], [[3.0, 1.0], [2.0, 0.0], [1.0, 4.0]]],
        dtype=dd.float32,
        device=dev,
    )
    check.equal(
        (a @ b).tolist(),
        [[[4.0, 7.0], [10.0, 16.0]], [[7.0, 6.0], [5.0, -4.0]]],
        label="worked example batched matmul",
    )

    # 4. Zero readbacks and pipeline caching
    _ = (a @ b).sum(dim=1)
    cached_before = len(dev._pipelines)
    dev.reset_stats()
    for _ in range(3):
        _ = (a @ b).sum(dim=1)
    check.equal(dev.readbacks, 0, label="chained GPU matmul + reduce must perform 0 readbacks")
    check.equal(len(dev._pipelines), cached_before, label="repeated reduce/matmul must reuse cached pipelines")

    # 5. Error contracts
    check.raises(ValueError, lambda: sol._wgsl_reduce_source("bad_op", dd.float32), label="unknown reduce op")
    buf9 = dev.allocate(1, dd.float32)
    v9 = dd.View(buf9, 0, (1,) * 9, (0,) * 9)
    check.raises(ValueError, lambda: dev.reduce("add", v9, v9), label=">8-D reduce raises ValueError")


@case("all 6 reduction ops across float32, int64, bool, strided/offset views, and empty axes", public=True, requires="webgpu")
def reduce_all_six_ops_and_edges(ctx):
    dev = dd.device("webgpu")
    rng = random.Random(90)

    # Front-end reductions across float32 and int64 on strided views
    for dt in (dd.float32, dd.int64):
        d, t = _make_strided_pair(rng, (2, 3, 4), dt, dev)
        for dim in (None, 0, 1, -1, (0, 2)):
            for keepdim in (False, True):
                if dim is None and keepdim:
                    continue
                kw = {} if dim is None else {"dim": dim, "keepdim": keepdim}
                _check_torch(d.sum(**kw), t.sum(**kw), f"sum {dt.name} dim={dim} kd={keepdim}")
                _check_torch(d.amax(**kw), t.amax(**kw), f"amax {dt.name} dim={dim} kd={keepdim}")
                _check_torch(d.amin(**kw), t.amin(**kw), f"amin {dt.name} dim={dim} kd={keepdim}")
                if dt.is_floating_point:
                    _check_torch(d.mean(**kw), t.mean(**kw), f"mean {dt.name} dim={dim} kd={keepdim}")
        _check_torch(d.prod(dim=1), t.prod(dim=1), f"prod {dt.name} dim=1")
        _check_torch(d.prod(), t.prod(), f"prod {dt.name} all")
        _check_torch(d.argmax(dim=2), t.argmax(dim=2), f"argmax {dt.name} dim=2")
        _check_torch(d.argmin(dim=0), t.argmin(dim=0), f"argmin {dt.name} dim=0")
        mv, mi = d.max(dim=1)
        tmv, tmi = t.max(dim=1)
        _check_torch(mv, tmv, f"max values {dt.name}")
        _check_torch(mi, tmi, f"max indices {dt.name}")

    # Bool reductions: logical_and (all), logical_or (any), maximum (amax), and minimum (amin)
    db, tb = _make_strided_pair(rng, (2, 3, 4), dd.bool, dev)
    _check_torch(db.all(dim=1), tb.all(dim=1), "bool all dim=1")
    _check_torch(db.any(dim=(0, 2)), tb.any(dim=(0, 2)), "bool any dim=(0,2)")
    _check_torch(db.all(), tb.all(), "bool all scalar")
    _check_torch(db.any(), tb.any(), "bool any scalar")
    _check_torch(db.amax(dim=1), tb.amax(dim=1), "bool amax dim=1")
    _check_torch(db.amin(dim=1), tb.amin(dim=1), "bool amin dim=1")

    # Direct reduce with non-contiguous, non-zero-offset dst (neighbors must stay untouched!)
    src_d = dd.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=dd.float32, device=dev)
    dst_full = dd.tensor([100.0, 10.0, 200.0, 20.0, 300.0], dtype=dd.float32, device=dev)
    dst_off_view = dd.View(dst_full._storage.buffer, 1, (2, 3), (2, 0))
    dev.reduce("add", dst_off_view, src_d._operand())
    check.equal(
        dst_full.tolist(),
        [100.0, 16.0, 200.0, 35.0, 300.0],
        label="offset strided dst reduce must respect M.dst_off and kept_dst_str without clobbering neighbors",
    )

    # Direct reduce for mul, maximum, minimum, logical_and, logical_or with non-identity initial dst
    ibuf = dev.upload([2, 3], dd.int64)
    isrc = dd.tensor([[2, 3], [4, 5]], dtype=dd.int64, device=dev)
    dev.reduce("mul", dd.View(ibuf, 0, (2, 2), (1, 0)), isrc._operand())
    check.equal(dev.download(ibuf), [12, 60], label="direct int64 mul with initial [2, 3]")

    bbuf_or = dev.upload([True, False], dd.bool)
    bsrc = dd.tensor([[False, False], [False, True]], dtype=dd.bool, device=dev)
    dev.reduce("logical_or", dd.View(bbuf_or, 0, (2, 2), (1, 0)), bsrc._operand())
    check.equal(dev.download(bbuf_or), [True, True], label="direct logical_or with initial [True, False]")

    bbuf_and = dev.upload([False, True], dd.bool)
    bsrc2 = dd.tensor([[True, True], [True, True]], dtype=dd.bool, device=dev)
    dev.reduce("logical_and", dd.View(bbuf_and, 0, (2, 2), (1, 0)), bsrc2._operand())
    check.equal(dev.download(bbuf_and), [False, True], label="direct logical_and with initial [False, True]")

    # Empty reduced axis: dst untouched, 0 dispatches
    dev.reset_stats()
    emp_src = dd.zeros((2, 0, 3), dtype=dd.float32, device=dev)
    emp_dst_buf = dev.upload([7.0] * 6, dd.float32)
    dev.reduce("add", dd.View(emp_dst_buf, 0, (2, 0, 3), (3, 0, 1)), emp_src._operand())
    check.equal(dev.dispatches, 0, label="empty reduce must perform 0 dispatches")
    check.equal(dev.download(emp_dst_buf), [7.0] * 6, label="empty reduce must leave dst untouched")


@case("matmul across 1-D/2-D/3-D/4-D broadcast, strided views, float32/int64, and m == 0", public=True, requires="webgpu")
def matmul_shapes_and_zero_m(ctx):
    dev = dd.device("webgpu")
    rng = random.Random(91)

    shape_pairs = [
        ((5,), (5,)),
        ((3, 4), (4, 5)),
        ((4,), (4, 5)),
        ((3, 4), (4,)),
        ((2, 3, 4), (2, 4, 5)),
        ((2, 1, 3, 4), (1, 5, 4, 2)),
        ((2, 3, 0), (2, 0, 4)),
        ((0, 3, 4), (0, 4, 5)),
    ]
    for dt in (dd.float32, dd.int64):
        for sa, sb in shape_pairs:
            da, ta = _make_strided_pair(rng, sa, dt, dev)
            db, tb = _make_strided_pair(rng, sb, dt, dev)
            _check_torch(da @ db, ta @ tb, f"matmul {sa} @ {sb} ({dt.name})")

    # Direct m == 0 matmul into a non-zero dst buffer MUST overwrite with 0 (respecting offset/strides)!
    for dt, sentinel, zero in ((dd.float32, 99.5, 0.0), (dd.int64, 77, 0)):
        dst_buf = dev.upload([sentinel] * 6, dt)
        a_buf = dev.allocate(0, dt)
        b_buf = dev.allocate(0, dt)
        dev.matmul(
            dd.View(dst_buf, 0, (1, 2, 3), (6, 3, 1)),
            dd.View(a_buf, 0, (1, 2, 0), (0, 0, 1)),
            dd.View(b_buf, 0, (1, 0, 3), (0, 3, 1)),
        )
        check.equal(
            dev.download(dst_buf),
            [zero] * 6,
            label=f"direct matmul with m == 0 ({dt.name}) must write zeros into dst, not skip",
        )

        # Offset strided dst with m == 0 must zero only view cells and preserve sentinel neighbors
        dst_off_buf = dev.upload([sentinel] * 10, dt)
        dev.matmul(
            dd.View(dst_off_buf, 2, (1, 2, 2), (8, 4, 2)),
            dd.View(a_buf, 0, (1, 2, 0), (0, 0, 1)),
            dd.View(b_buf, 0, (1, 0, 2), (0, 2, 1)),
        )
        check.equal(
            dev.download(dst_off_buf),
            [sentinel, sentinel, zero, sentinel, zero, sentinel, zero, sentinel, zero, sentinel],
            label=f"offset strided matmul with m == 0 ({dt.name}) must respect dst offset/strides",
        )

    # Empty output (B == 0 or n == 0 or p == 0) must do 0 dispatches
    dev.reset_stats()
    z_a = dd.zeros((0, 3, 4), dtype=dd.float32, device=dev)
    z_b = dd.zeros((0, 4, 5), dtype=dd.float32, device=dev)
    check.equal((z_a @ z_b).shape, (0, 3, 5), label="B == 0 matmul shape")
    check.equal(dev.dispatches, 0, label="empty-output matmul must perform 0 dispatches")


@case("reduce same-buffer aliasing, 0-D, size-1 stride-0, large reduction race test, and cache spy", requires="webgpu")
def reduce_aliasing_race_and_cache_spy(ctx):
    dev = dd.device("webgpu")

    # 1. Large reduction (1024 -> 1 and 2048 -> 2): catches racy input-parallel shaders!
    big_ones = dd.full((2, 1024), 0.5, dtype=dd.float32, device=dev)
    check.equal(
        big_ones.sum(dim=1).tolist(),
        [512.0, 512.0],
        label="large reduction (2, 1024) -> (2,) must have zero write races",
    )
    big_ints = dd.full((1024,), 3, dtype=dd.int64, device=dev)
    check.equal(big_ints.sum().item(), 3072, label="large full int64 reduction must have zero races")

    # 2. >64 outputs (workgroup boundary: 130 outputs)
    rows = dd.full((130, 5), 2.0, dtype=dd.float32, device=dev)
    check.equal(rows.sum(dim=1).tolist(), [10.0] * 130, label="130-output reduction across 3 workgroups")

    # 3. Same-buffer aliasing: dst.buffer is src.buffer
    alias = dd.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dtype=dd.float32, device=dev)
    src_v = dd.View(alias._storage.buffer, 0, (2, 3), (3, 1))
    dst_v = dd.View(alias._storage.buffer, 0, (2, 3), (1, 0))
    # dst[0] starts at 1.0 + (1+2+3) = 7.0; dst[1] starts at 2.0 + (4+5+6) = 17.0
    # Reading src from GPU snapshot guarantees src[0,1]=2.0 is NOT clobbered by dst[1]!
    dev.reduce("add", dst_v, src_v)
    check.equal(
        alias.tolist()[:2],
        [7.0, 17.0],
        label="same-buffer reduce (dst.buffer is src.buffer) must read GPU snapshot of src",
    )

    # 4. 0-D reduction and non-reduced size-1 axis with stride 0
    s0 = dd.tensor(7.5, dtype=dd.float32, device=dev)
    check.equal(s0.sum().item(), 7.5, label="0-D sum")
    # Shape (2, 1, 3), dst strides (3, 0, 1): axis 1 has s==0 and n==1 (kept, NOT reduced)
    s1 = dd.tensor([[[1.0, 2.0, 3.0]], [[4.0, 5.0, 6.0]]], dtype=dd.float32, device=dev)
    d1_buf = dev.upload([10.0] * 6, dd.float32)
    dev.reduce("add", dd.View(d1_buf, 0, (2, 1, 3), (3, 0, 1)), s1._operand())
    check.equal(dev.download(d1_buf), [11.0, 12.0, 13.0, 14.0, 15.0, 16.0], label="size-1 stride-0 kept axis")

    # 5. Verify both reduce and matmul obtain pipelines via _get_pipeline
    r_dst = dev.allocate(1, dd.float32)
    m_in = dd.ones((1, 2, 2), dtype=dd.float32, device=dev)
    m_dst = dev.allocate(4, dd.float32)
    calls_reduce = 0
    calls_matmul = 0
    orig_get = dev._get_pipeline
    phase = "reduce"

    def spy_get(key, source_fn):
        nonlocal calls_reduce, calls_matmul
        if phase == "reduce":
            calls_reduce += 1
        else:
            calls_matmul += 1
        return orig_get(key, source_fn)

    dev._get_pipeline = spy_get
    try:
        dev.reduce("add", dd.View(r_dst, 0, (), ()), s0._operand())
        phase = "matmul"
        dev.matmul(dd.View(m_dst, 0, (1, 2, 2), (4, 2, 1)), m_in._operand(), m_in._operand())
    finally:
        dev._get_pipeline = orig_get
    check.equal(calls_reduce, 1, label="WebGPUDevice.reduce must look up its pipeline via _get_pipeline")
    check.equal(calls_matmul, 1, label="WebGPUDevice.matmul must look up its pipeline via _get_pipeline")


@case("matmul same-buffer aliasing, offset/strided dst, and asymmetric broadcast batches", requires="webgpu")
def matmul_aliasing_strided_dst_and_broadcast(ctx):
    dev = dd.device("webgpu")
    rng = random.Random(92)

    # 1. Asymmetric broadcast batches: (1, 2, 5) @ (3, 5, 4) and (3, 2, 5) @ (1, 5, 4)
    a1, ta1 = _make_strided_pair(rng, (1, 2, 5), dd.float32, dev)
    b1, tb1 = _make_strided_pair(rng, (3, 5, 4), dd.float32, dev)
    _check_torch(a1 @ b1, ta1 @ tb1, "broadcast batch (1,2,5) @ (3,5,4)")

    a2, ta2 = _make_strided_pair(rng, (3, 2, 5), dd.float32, dev)
    b2, tb2 = _make_strided_pair(rng, (1, 5, 4), dd.float32, dev)
    _check_torch(a2 @ b2, ta2 @ tb2, "broadcast batch (3,2,5) @ (1,5,4)")

    # 2. Direct matmul with offset, non-contiguous dst (including multi-batch dst_s0; neighbors untouched!)
    da = dd.tensor([[[1, 2, 3], [4, 5, 6]]], dtype=dd.int64, device=dev)
    db = dd.tensor([[[1, 0], [0, 2], [1, 1]]], dtype=dd.int64, device=dev)
    # Expected (1, 2, 2) = [[[4, 7], [10, 16]]]
    dst_full = dd.full((12,), -99, dtype=dd.int64, device=dev)
    dst_view = dd.View(dst_full._storage.buffer, 2, (1, 2, 2), (8, 4, 2))
    dev.matmul(dst_view, da._operand(), db._operand())
    check.equal(
        dst_full.tolist(),
        [-99, -99, 4, -99, 7, -99, 10, -99, 16, -99, -99, -99],
        label="direct matmul must respect dst offset and strides without touching neighbor cells",
    )

    da2 = dd.tensor(
        [[[1, 2, 3], [4, 5, 6]], [[2, 0, 1], [0, 3, -1]]],
        dtype=dd.int64,
        device=dev,
    )
    db2 = dd.tensor(
        [[[1, 0], [0, 2], [1, 1]], [[3, 1], [2, 0], [1, 4]]],
        dtype=dd.int64,
        device=dev,
    )
    dst_full2 = dd.full((22,), -99, dtype=dd.int64, device=dev)
    dst_view2 = dd.View(dst_full2._storage.buffer, 1, (2, 2, 2), (10, 4, 2))
    dev.matmul(dst_view2, da2._operand(), db2._operand())
    expected_dst2 = [-99] * 22
    for pos, val in ((1, 4), (3, 7), (5, 10), (7, 16), (11, 7), (13, 6), (15, 5), (17, -4)):
        expected_dst2[pos] = val
    check.equal(
        dst_full2.tolist(),
        expected_dst2,
        label="batched direct matmul (B=2) must respect non-contiguous dst batch stride dst_s0",
    )

    # 3. Same-buffer aliasing: dst.buffer is a.buffer (in-place square of 2x2 matrix!)
    sq = dd.tensor([[[1.0, 2.0], [3.0, 4.0]]], dtype=dd.float32, device=dev)
    dev.matmul(sq._operand(), sq._operand(), sq._operand())
    check.equal(
        sq.tolist(),
        [[[7.0, 10.0], [15.0, 22.0]]],
        label="same-buffer matmul (dst is a is b) must read GPU snapshot before writing",
    )


@case("random strided reductions and batched matmuls match PyTorch with zero readbacks", requires="webgpu")
def random_reduce_and_matmul_property(ctx):
    dev = dd.device("webgpu")

    def prop(rng):
        py_rng = random.Random(int(rng.integers(0, 2**31 - 1)))
        b = py_rng.randint(1, 3)
        n = py_rng.randint(1, 4)
        m = py_rng.randint(1, 4)
        p = py_rng.randint(1, 4)
        ba = 1 if py_rng.random() < 0.35 else b
        bb = 1 if py_rng.random() < 0.35 else b

        da, ta = _make_strided_pair(py_rng, (ba, n, m), dd.float32, dev)
        db, tb = _make_strided_pair(py_rng, (bb, m, p), dd.float32, dev)

        dev.reset_stats()
        prod_d = da @ db
        prod_t = ta @ tb
        s_d = prod_d.sum(dim=1)
        s_t = prod_t.sum(dim=1)
        mx_d = prod_d.amax(dim=(0, 2))
        mx_t = prod_t.amax(dim=(0, 2))
        check.equal(dev.readbacks, 0, label="GPU matmul + reduce must perform 0 readbacks before tolist()")

        _check_torch(prod_d, prod_t, f"random matmul ({ba},{n},{m})@({bb},{m},{p})")
        _check_torch(s_d, s_t, f"random sum dim=1 on ({b},{n},{p})")
        _check_torch(mx_d, mx_t, f"random amax dim=(0,2) on ({b},{n},{p})")

    check.forall(prop, trials=8)

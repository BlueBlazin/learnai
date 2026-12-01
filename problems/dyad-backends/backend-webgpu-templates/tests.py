"""Tests for backend-webgpu-templates, a lesson of the chain `backends`."""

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
GPU_DTYPES = (dd.float32, dd.int64, dd.bool)


def _close(a, b, tol=1e-5):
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
        tol = 0.0 if d.dtype.category < 2 else 1e-5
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
        return [rng.randint(-12, 12) for _ in range(n)]
    return [round(rng.uniform(-4.0, 4.0), 2) for _ in range(n)]


def _make_strided_pair(rng, shape, dtype, dev):
    if not shape:
        v = _rand_values(rng, 1, dtype)[0]
        return dd.tensor(v, dtype=dtype, device=dev), torch.tensor(v, dtype=TORCH_DTYPE[dtype])
    order = list(range(len(shape)))
    rng.shuffle(order)
    big = tuple(2 * shape[d] + 1 for d in order)
    flat = _rand_values(rng, math.prod(big), dtype)
    d = dd.tensor(flat, dtype=dtype, device=dev).reshape(big)
    t = torch.tensor(flat, dtype=TORCH_DTYPE[dtype]).reshape(big)
    steps = (slice(1, None, 2),) * len(shape)
    back = [order.index(axis) for axis in range(len(shape))]
    return d[steps].permute(*back), t[steps].permute(*back)


@case("worked example: safe_tanh, isnan, where, casts, zero readbacks, and pipeline cache", public=True, requires="webgpu")
def worked_example_and_pipeline_cache(ctx):
    sol = ctx.solution
    dev = dd.device("webgpu")

    u = dd.tensor([0.0, 1.0, 100.0, -100.0, float("nan")], dtype=dd.float32, device=dev)
    tu = torch.tensor([0.0, 1.0, 100.0, -100.0, float("nan")], dtype=torch.float32)
    _check_torch(
        u.tanh(),
        tu.tanh(),
        "worked example tanh",
        rule="safe_tanh must clamp large inputs so tanh(100.0) == 1.0, not NaN",
    )
    check.equal(u.isnan().tolist(), [False, False, False, False, True], label="worked example isnan")

    w = dd.where(
        dd.tensor([True, False, True], dtype=dd.bool, device=dev),
        dd.tensor([10, 20, 30], dtype=dd.int64, device=dev),
        dd.tensor([-1, -2, -3], dtype=dd.int64, device=dev),
    )
    check.equal(w.tolist(), [10, -2, 30], label="worked example where (select false, true, cond)")

    c = dd.tensor([0.0, -1.7, float("nan")], dtype=dd.float32, device=dev)
    check.equal(c.to(dd.bool).tolist(), [False, True, True], label="float32 -> bool cast including NaN")
    check.equal(
        dd.tensor([-2.9, 2.9], dtype=dd.float32, device=dev).to(dd.int64).tolist(),
        [-2, 2],
        label="float32 -> int64 truncates toward zero",
    )

    # Pure GPU multi-op chain: 0 CPU readbacks and cached pipelines reused
    x = dd.full((3, 4), 2.0, dtype=dd.float32, device=dev)
    _ = (x.tanh() + x.exp()).abs().clone()
    cached_before = len(dev._pipelines)
    dev.reset_stats()
    for _ in range(3):
        x = dd.full((3, 4), 2.0, dtype=dd.float32, device=dev)
        _ = (x.tanh() + x.exp()).abs().clone()
    check.equal(dev.readbacks, 0, label="chained fill/tanh/exp/add/abs/clone must perform 0 readbacks")
    check.that(dev.dispatches >= 18, f"expected >= 18 dispatches, got {dev.dispatches}")
    check.equal(len(dev._pipelines), cached_before, label="repeated template ops must reuse cached pipelines")
    check.that(
        cached_before >= 4,
        f"expected compiled pipelines cached in dev._pipelines, got {cached_before}",
    )

    # Verify fill, copy, unary, and where all obtain their pipelines via _get_pipeline
    calls = {"fill": 0, "copy": 0, "unary": 0, "where": 0}
    orig_get = dev._get_pipeline
    phase = "fill"

    def spy_get(key, source_fn):
        calls[phase] += 1
        return orig_get(key, source_fn)

    p_cond = dd.tensor([True, False], dtype=dd.bool, device=dev)
    p_a = dd.tensor([1.0, 2.0], dtype=dd.float32, device=dev)
    p_b = dd.tensor([3.0, 4.0], dtype=dd.float32, device=dev)
    p_dst = dd.zeros((2,), dtype=dd.float32, device=dev)
    dev._get_pipeline = spy_get
    try:
        phase = "fill"
        dev.fill(p_dst._operand(), 1.5)
        phase = "copy"
        dev.copy(p_dst._operand(), p_a._operand())
        phase = "unary"
        dev.unary("tanh", p_dst._operand(), p_a._operand())
        phase = "where"
        dev.where(p_dst._operand(), p_cond._operand(), p_a._operand(), p_b._operand())
    finally:
        dev._get_pipeline = orig_get
    for op_name in ("fill", "copy", "unary", "where"):
        check.equal(
            calls[op_name],
            1,
            label=f"WebGPUDevice.{op_name} must obtain its pipeline via _get_pipeline",
        )
    check.raises(
        ValueError,
        lambda: sol._wgsl_unary_source("bad_op", dd.float32),
        label="_wgsl_unary_source on unknown op",
    )


@case("all 9 unary ops across float32, int64, and bool match PyTorch", public=True, requires="webgpu")
def all_unary_ops_and_ieee_edges(ctx):
    dev = dd.device("webgpu")

    # float32: neg, abs, exp, log, sqrt, tanh, isnan, and direct logical_not
    edge_f = [0.0, -0.0, 1.0, -1.0, 0.5, -0.5, 100.0, -100.0, float("nan"), float("inf"), float("-inf")]
    df = dd.tensor(edge_f, dtype=dd.float32, device=dev)
    tf = torch.tensor(edge_f, dtype=torch.float32)
    _check_torch(-df, -tf, "float32 neg")
    _check_torch(df.abs(), tf.abs(), "float32 abs")
    _check_torch(df.exp(), tf.exp(), "float32 exp")
    _check_torch(df.log(), tf.log(), "float32 log")
    _check_torch(df.sqrt(), tf.sqrt(), "float32 sqrt")
    _check_torch(df.tanh(), tf.tanh(), "float32 tanh")
    _check_torch(df.isnan(), tf.isnan(), "float32 isnan")

    # Direct logical_not on float32 (0.0 and -0.0 -> True; non-zero and NaN -> False)
    ln_f = dev.allocate(len(edge_f), dd.bool)
    dev.unary("logical_not", dd.View(ln_f, 0, (len(edge_f),), (1,)), df._operand())
    check.equal(
        dev.download(ln_f),
        [True, True, False, False, False, False, False, False, False, False, False],
        label="direct float32 logical_not (0.0/-0.0 -> True, NaN -> False)",
    )

    # int64: neg, abs, bitwise_not, direct logical_not, isnan
    di = dd.tensor([-5, 0, 7, -1], dtype=dd.int64, device=dev)
    ti = torch.tensor([-5, 0, 7, -1], dtype=torch.int64)
    _check_torch(-di, -ti, "int64 neg")
    _check_torch(di.abs(), ti.abs(), "int64 abs")
    _check_torch(~di, ~ti, "int64 bitwise_not", rule="bitwise_not must use ~v, not -v")
    _check_torch(di.isnan(), ti.isnan(), "int64 isnan")
    ln_i = dev.allocate(4, dd.bool)
    dev.unary("logical_not", dd.View(ln_i, 0, (4,), (1,)), di._operand())
    check.equal(dev.download(ln_i), [False, True, False, False], label="direct int64 logical_not")

    # bool: logical_not, direct abs, isnan
    db = dd.tensor([True, False, True], dtype=dd.bool, device=dev)
    tb = torch.tensor([True, False, True], dtype=torch.bool)
    _check_torch(~db, ~tb, "bool logical_not")
    _check_torch(db.isnan(), tb.isnan(), "bool isnan")
    abs_b = dev.allocate(3, dd.bool)
    dev.unary("abs", dd.View(abs_b, 0, (3,), (1,)), db._operand())
    check.equal(dev.download(abs_b), [True, False, True], label="direct bool abs")

    # Strided non-contiguous unary + 0-D + empty
    rng = random.Random(81)
    sf, stf = _make_strided_pair(rng, (2, 3, 4), dd.float32, dev)
    _check_torch(sf.tanh(), stf.tanh(), "strided 3-D float32 tanh")
    _check_torch((-sf).abs(), (-stf).abs(), "strided 3-D float32 neg+abs")
    _check_torch(dd.tensor(-2.5, dtype=dd.float32, device=dev).abs(), torch.tensor(2.5), "0-D abs")

    # Direct unary into offset strided dst (sentinel neighbors untouched) and overlapping self-buffer unary
    u_dst_buf = dev.upload([-99.0] * 7, dd.float32)
    u_src = dd.tensor([1.0, -2.5, 4.0], dtype=dd.float32, device=dev)
    dev.unary("neg", dd.View(u_dst_buf, 1, (3,), (2,)), u_src._operand())
    check.equal(
        dev.download(u_dst_buf),
        [-99.0, -1.0, -99.0, 2.5, -99.0, -4.0, -99.0],
        label="direct unary must respect dst offset and strides without clobbering neighbors",
    )
    u_ov = dd.tensor([1.0, 2.0, 3.0, 4.0, 5.0], dtype=dd.float32, device=dev)
    dev.unary("neg", u_ov[1:5]._operand(), u_ov[0:4]._operand())
    check.equal(
        u_ov.tolist(),
        [1.0, -1.0, -2.0, -3.0, -4.0],
        label="same-buffer overlapping unary must read GPU snapshot before writing",
    )

    dev.reset_stats()
    emp = dd.zeros((2, 0, 3), dtype=dd.float32, device=dev)
    check.equal(emp.tanh().shape, (2, 0, 3), label="empty unary tanh shape")
    check.equal(dev.dispatches, 0, label="empty unary must perform 0 dispatches")


@case("fill, all 9 cross-dtype copies, and same-buffer overlapping copies", public=True, requires="webgpu")
def fill_and_cross_dtype_copy_and_overlap(ctx):
    dev = dd.device("webgpu")
    rng = random.Random(82)

    # 1. Fill across all 3 dtypes: strided slices (neighbors untouched), expanded stride-0, 0-D, empty
    df = dd.tensor([[float(i * 5 + j) for j in range(5)] for i in range(4)], dtype=dd.float32, device=dev)
    tf = torch.tensor([[float(i * 5 + j) for j in range(5)] for i in range(4)], dtype=torch.float32)
    df[1::2, ::2].fill_(-3.5)
    tf[1::2, ::2].fill_(-3.5)
    _check_torch(df, tf, "strided float32 fill_")

    di = dd.zeros((2, 4), dtype=dd.int64, device=dev)
    di[:, 1:3].fill_(-7)
    check.equal(di.tolist(), [[0, -7, -7, 0], [0, -7, -7, 0]], label="offset slice int64 fill_")

    db = dd.zeros((4,), dtype=dd.bool, device=dev)
    db[1:3].fill_(float("nan"))
    check.equal(db.tolist(), [False, True, True, False], label="offset slice bool fill_ with NaN -> True")

    exp_t = dd.zeros((3, 1), dtype=dd.int64, device=dev)
    exp_t.expand(3, 4).fill_(9)
    check.equal(exp_t.tolist(), [[9], [9], [9]], label="expanded stride-0 fill_")

    s0 = dd.tensor(1.0, dtype=dd.float32, device=dev)
    s0.fill_(4.25)
    check.equal(s0.item(), 4.25, label="0-D fill_")

    dev.reset_stats()
    dd.zeros((2, 0), dtype=dd.float32, device=dev).fill_(1.0)
    check.equal(dev.dispatches, 0, label="empty fill must perform 0 dispatches")

    # Empty cross-dtype copy must return immediately without looking up pipelines or dispatching
    empty_copy_pipe_calls = 0
    orig_get = dev._get_pipeline

    def spy_empty_copy(key, source_fn):
        nonlocal empty_copy_pipe_calls
        empty_copy_pipe_calls += 1
        return orig_get(key, source_fn)

    dev.reset_stats()
    dev._get_pipeline = spy_empty_copy
    try:
        emp_cast = dd.zeros((2, 0), dtype=dd.float32, device=dev).to(dd.int64)
    finally:
        dev._get_pipeline = orig_get
    check.equal(emp_cast.shape, (2, 0), label="empty cross-dtype copy shape")
    check.equal(dev.dispatches, 0, label="empty copy must perform 0 dispatches")
    check.equal(empty_copy_pipe_calls, 0, label="empty copy must return early before _get_pipeline")

    # 2. All 3x3 = 9 cross-dtype casts on strided views (tests pipeline key includes BOTH dst_dt and src_dt!)
    for src_dt in GPU_DTYPES:
        for dst_dt in GPU_DTYPES:
            ds, ts = _make_strided_pair(rng, (2, 3, 4), src_dt, dev)
            _check_torch(
                ds.to(dst_dt),
                ts.to(TORCH_DTYPE[dst_dt]),
                f"strided cast {src_dt.name} -> {dst_dt.name}",
            )

    # Explicit edge casts: float32 NaN/-0.0 -> bool, float32 -> int64 truncation, int64 -> bool
    f_edge = dd.tensor([0.0, -0.0, -1.5, 2.9, float("nan"), float("inf")], dtype=dd.float32, device=dev)
    check.equal(
        f_edge.to(dd.bool).tolist(),
        [False, False, True, True, True, True],
        label="float32 -> bool cast must map NaN to True and +-0.0 to False",
    )
    check.equal(
        dd.tensor([-3.9, -0.1, 0.9, 4.7], dtype=dd.float32, device=dev).to(dd.int64).tolist(),
        [-3, 0, 0, 4],
        label="float32 -> int64 cast truncates toward zero",
    )
    check.equal(
        dd.tensor([-5, 0, 3], dtype=dd.int64, device=dev).to(dd.bool).tolist(),
        [True, False, True],
        label="int64 -> bool cast",
    )

    # 3. Same-buffer slice copy + direct shifted overlapping copy (requires GPU aliasing copy in _dispatch!)
    sc = dd.tensor([float(i) for i in range(10)], dtype=dd.float32, device=dev)
    tsc = torch.tensor([float(i) for i in range(10)], dtype=torch.float32)
    sc[5:].copy_(sc[:5])
    tsc[5:].copy_(tsc[:5])
    _check_torch(sc, tsc, "same-buffer slice copy_")

    expected_overlap = sc.tolist()
    expected_overlap[1:6] = expected_overlap[0:5]
    dev.copy(sc[1:6]._operand(), sc[0:5]._operand())
    check.equal(
        sc.tolist(),
        expected_overlap,
        label="direct overlapping forward self-copy must read GPU snapshot before writing",
    )

    # Non-contiguous .to('python') now works via GPU copy (.contiguous())!
    m = dd.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=dd.float32, device=dev)
    check.equal(m.mT.to("python").tolist(), [[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]], label="non-contiguous .to('python')")


@case("where across all 3 dtypes with strided broadcast, aliasing, 0-D, and empty views", requires="webgpu")
def where_strided_broadcast_and_edges(ctx):
    dev = dd.device("webgpu")
    rng = random.Random(83)

    for dt in GPU_DTYPES:
        c, tc = _make_strided_pair(rng, (2, 1, 4), dd.bool, dev)
        a, ta = _make_strided_pair(rng, (1, 3, 4), dt, dev)
        b, tb = _make_strided_pair(rng, (2, 3, 1), dt, dev)
        _check_torch(dd.where(c, a, b), torch.where(tc, ta, tb), f"strided broadcast where {dt.name}")

    # Aliased where: dst.buffer is a.buffer
    c_al = dd.tensor([True, False, True, False], dtype=dd.bool, device=dev)
    a_al = dd.tensor([10.0, 20.0, 30.0, 40.0], dtype=dd.float32, device=dev)
    b_al = dd.tensor([-1.0, -2.0, -3.0, -4.0], dtype=dd.float32, device=dev)
    dev.where(a_al._operand(), c_al._operand(), a_al._operand(), b_al._operand())
    check.equal(a_al.tolist(), [10.0, -2.0, 30.0, -4.0], label="in-place aliased where")

    # Direct where into offset strided dst with sentinel neighbors preserved
    w_dst_buf = dev.upload([-99.0] * 7, dd.float32)
    w_c = dd.tensor([True, False, True], dtype=dd.bool, device=dev)
    w_a = dd.tensor([10.0, 20.0, 30.0], dtype=dd.float32, device=dev)
    w_b = dd.tensor([-1.0, -2.0, -3.0], dtype=dd.float32, device=dev)
    dev.where(dd.View(w_dst_buf, 1, (3,), (2,)), w_c._operand(), w_a._operand(), w_b._operand())
    check.equal(
        dev.download(w_dst_buf),
        [-99.0, 10.0, -99.0, -2.0, -99.0, 30.0, -99.0],
        label="direct where must respect dst offset and strides without clobbering neighbors",
    )

    # 0-D and empty where
    c0 = dd.tensor(False, dtype=dd.bool, device=dev)
    check.equal(dd.where(c0, 3.0, -4.5).item(), -4.5, label="0-D where False branch")
    dev.reset_stats()
    ce = dd.zeros((2, 0), dtype=dd.bool, device=dev)
    ae = dd.zeros((2, 0), dtype=dd.float32, device=dev)
    check.equal(dd.where(ce, ae, ae).shape, (2, 0), label="empty where shape")
    check.equal(dev.dispatches, 0, label="empty where must perform 0 dispatches")


@case("random composed fill, copy, unary, and where chains match PyTorch with zero readbacks", requires="webgpu")
def random_templates_property(ctx):
    dev = dd.device("webgpu")

    def prop(rng):
        py_rng = random.Random(int(rng.integers(0, 2**31 - 1)))
        ndim = py_rng.randint(1, 3)
        shape = tuple(py_rng.randint(2, 3) for _ in range(ndim))
        b_shape = tuple(1 if py_rng.random() < 0.4 else s for s in shape)

        da, ta = _make_strided_pair(py_rng, shape, dd.float32, dev)
        db, tb = _make_strided_pair(py_rng, b_shape, dd.float32, dev)
        dc, tc = _make_strided_pair(py_rng, b_shape, dd.bool, dev)

        dev.reset_stats()
        fill_v = round(py_rng.uniform(-3.0, 3.0), 2)
        filled_d = dd.full(shape, fill_v, dtype=dd.float32, device=dev)
        filled_t = torch.full(shape, fill_v, dtype=torch.float32)
        res_d = dd.where(dc, da.tanh() + filled_d, (-db).abs())
        res_t = torch.where(tc, ta.tanh() + filled_t, (-tb).abs())
        cast_i_d = res_d.to(dd.int64)
        cast_i_t = res_t.to(torch.int64)
        check.equal(dev.readbacks, 0, label="GPU template chain must cause 0 readbacks before tolist()")

        _check_torch(res_d, res_t, f"random composed chain {shape}")
        _check_torch(cast_i_d, cast_i_t, f"random composed float32->int64 {shape}")

    check.forall(prop, trials=8)

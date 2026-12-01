"""Tests for backend-webgpu-binary, a lesson of the chain `backends`."""

import math
import random
import struct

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


@case("metadata packing: layout, 0-D normalization, 8-D limit, and unknown op", public=True)
def pack_meta_and_expr_validation(ctx):
    sol = ctx.solution

    # Worked example: shape=(2, 3) with 3 views -> 37 u32 words = 148 bytes
    vd = dd.View(None, 0, (2, 3), (3, 1))
    va = dd.View(None, 2, (2, 3), (6, 2))
    vb = dd.View(None, 1, (2, 3), (0, 1))
    packed = sol._pack_strided_meta((2, 3), (vd, va, vb))
    check.equal(len(packed), 37 * 4, label="packed metadata byte length for 3 views")
    words = struct.unpack("<37I", packed)
    check.equal(words[:5], (2, 6, 0, 2, 1), label="meta header (ndim, size, dst_off, a_off, b_off)")
    check.equal(words[5:13], (2, 3, 0, 0, 0, 0, 0, 0), label="meta padded shape")
    check.equal(words[13:21], (3, 1, 0, 0, 0, 0, 0, 0), label="meta padded dst strides")
    check.equal(words[21:29], (6, 2, 0, 0, 0, 0, 0, 0), label="meta padded a strides")
    check.equal(words[29:37], (0, 1, 0, 0, 0, 0, 0, 0), label="meta padded b strides")

    # 0-D normalization: ndim=1, size=1, shape=(1, 0..), strides=(0, 0..)
    v0 = dd.View(None, 5, (), ())
    packed0 = sol._pack_strided_meta((), (v0,))
    words0 = struct.unpack(f"<{len(packed0) // 4}I", packed0)
    check.equal(words0[:3], (1, 1, 5), label="0-D meta header (ndim=1, size=1, offset=5)")
    check.equal(words0[3:11], (1, 0, 0, 0, 0, 0, 0, 0), label="0-D normalized shape")
    check.equal(words0[11:19], (0, 0, 0, 0, 0, 0, 0, 0), label="0-D normalized strides")

    # 8-D succeeds; 9-D raises ValueError
    v8 = dd.View(None, 0, (1,) * 8, (1,) * 8)
    packed8 = sol._pack_strided_meta((1,) * 8, (v8,))
    check.equal(struct.unpack("<2I", packed8[:8]), (8, 1), label="8-D meta header")
    v9 = dd.View(None, 0, (1,) * 9, (1,) * 9)
    check.raises(
        ValueError,
        lambda: sol._pack_strided_meta((1,) * 9, (v9,)),
        label="_pack_strided_meta with 9 dimensions",
    )

    # Unknown binary op raises ValueError
    check.raises(
        ValueError,
        lambda: sol._wgsl_binary_expr("not_an_op", dd.float32),
        label="_wgsl_binary_expr on unknown op",
    )


@case("worked example: broadcast add, comparison, in-place aliasing, and pipeline cache", public=True, requires="webgpu")
def worked_example_and_pipeline_cache(ctx):
    dev = dd.device("webgpu")

    a = dd.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=dd.float32, device=dev)
    b = dd.tensor([10.0, 20.0, 30.0], dtype=dd.float32, device=dev)
    check.equal((a + b).tolist(), [[11.0, 22.0, 33.0], [14.0, 25.0, 36.0]], label="broadcast webgpu add")
    check.equal((a > 2.5).tolist(), [[False, False, True], [True, True, True]], label="webgpu comparison -> bool")

    # In-place buffer aliasing: x.add_(x) must copy on GPU without validation error or readback
    x = dd.tensor([1.0, 2.0, 3.0, 4.0], dtype=dd.float32, device=dev)
    dev.reset_stats()
    x.add_(x)
    check.equal(dev.readbacks, 0, label="x.add_(x) must perform 0 CPU readbacks")
    check.equal(dev.dispatches, 1, label="x.add_(x) must perform 1 GPU dispatch")
    check.equal(x.tolist(), [2.0, 4.0, 6.0, 8.0], label="x.add_(x) values")

    # Pipeline caching: repeated calls reuse cached pipeline and never re-invoke source_fn
    _ = a + b
    cached_before = len(dev._pipelines)
    dev.reset_stats()
    for _ in range(5):
        _ = a + b
    check.equal(len(dev._pipelines), cached_before, label="repeated a + b must reuse cached pipeline")
    check.equal(dev.dispatches, 5, label="5 binary ops must record 5 dispatches")
    check.equal(dev.readbacks, 0, label="pure GPU binary ops must perform 0 readbacks")

    calls = 0

    def make_source():
        nonlocal calls
        calls += 1
        return ctx.solution._wgsl_binary_source("add", dd.float32)

    p1 = dev._get_pipeline(("test_cache_probe", "add", "float32"), make_source)
    p2 = dev._get_pipeline(("test_cache_probe", "add", "float32"), make_source)
    check.that(p1 is p2, "_get_pipeline must return the exact cached pipeline object")
    check.equal(calls, 1, label="_get_pipeline must call source_fn only once on cache miss")


@case("all 19 binary ops across float32, int64, and bool match PyTorch", public=True, requires="webgpu")
def all_binary_ops_edge_cases(ctx):
    dev = dd.device("webgpu")

    # Float32 edge values
    a_edge = [0.0, -0.0, 1.0, -2.0, 2.0, -2.0, float("nan"), float("inf"), float("-inf")]
    b_edge = [0.0, -0.0, 2.0, 3.0, 0.5, 2.5, 1.0, -1.0, float("nan")]
    da = dd.tensor(a_edge, dtype=dd.float32, device=dev)
    db = dd.tensor(b_edge, dtype=dd.float32, device=dev)
    ta = torch.tensor(a_edge, dtype=torch.float32)
    tb = torch.tensor(b_edge, dtype=torch.float32)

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
        _check_torch(fn(da, db), fn(ta, tb), f"float32 {name}")
    _check_torch(
        dd.maximum(da, db),
        torch.maximum(ta, tb),
        "float32 maximum",
        rule="maximum must propagate NaN via fmax_nan",
    )
    _check_torch(
        dd.minimum(da, db),
        torch.minimum(ta, tb),
        "float32 minimum",
        rule="minimum must propagate NaN via fmin_nan",
    )
    # Also test NaN in the SECOND operand for maximum/minimum and comparisons
    da2 = dd.tensor([1.0, float("nan"), -5.0], dtype=dd.float32, device=dev)
    db2 = dd.tensor([float("nan"), float("nan"), 2.0], dtype=dd.float32, device=dev)
    ta2 = torch.tensor([1.0, float("nan"), -5.0], dtype=torch.float32)
    tb2 = torch.tensor([float("nan"), float("nan"), 2.0], dtype=torch.float32)
    _check_torch(dd.maximum(da2, db2), torch.maximum(ta2, tb2), "float32 maximum (NaN rhs)")
    _check_torch(dd.minimum(da2, db2), torch.minimum(ta2, tb2), "float32 minimum (NaN rhs)")
    _check_torch(da2 == db2, ta2 == tb2, "float32 eq (NaN rhs)")
    _check_torch(da2 != db2, ta2 != tb2, "float32 ne (NaN rhs)")

    # Int64 arithmetic, pow (negative/zero/positive exponents, base 1 and -1), comparisons, bitwise
    ia = [-3, -1, -1, 1, 0, 2, 7, -5]
    ib = [-2, -3, -4, -5, 0, 4, 2, 3]
    dia = dd.tensor(ia, dtype=dd.int64, device=dev)
    dib = dd.tensor(ib, dtype=dd.int64, device=dev)
    tia = torch.tensor(ia, dtype=torch.int64)
    tib = torch.tensor(ib, dtype=torch.int64)
    for name, fn in [
        ("add", lambda x, y: x + y),
        ("sub", lambda x, y: x - y),
        ("mul", lambda x, y: x * y),
        ("pow", lambda x, y: x**y),
        ("eq", lambda x, y: x == y),
        ("ne", lambda x, y: x != y),
        ("lt", lambda x, y: x < y),
        ("le", lambda x, y: x <= y),
        ("gt", lambda x, y: x > y),
        ("ge", lambda x, y: x >= y),
        ("bitwise_and", lambda x, y: x & y),
        ("bitwise_or", lambda x, y: x | y),
        ("bitwise_xor", lambda x, y: x ^ y),
    ]:
        _check_torch(fn(dia, dib), fn(tia, tib), f"int64 {name}")
    _check_torch(dd.maximum(dia, dib), torch.maximum(tia, tib), "int64 maximum")
    _check_torch(dd.minimum(dia, dib), torch.minimum(tia, tib), "int64 minimum")

    # Bool logical, comparison, maximum/minimum, and direct pow
    ba = dd.tensor([True, True, False, False], dtype=dd.bool, device=dev)
    bb = dd.tensor([True, False, True, False], dtype=dd.bool, device=dev)
    tba = torch.tensor([True, True, False, False], dtype=torch.bool)
    tbb = torch.tensor([True, False, True, False], dtype=torch.bool)
    for name, fn in [
        ("logical_and", lambda x, y: x & y),
        ("logical_or", lambda x, y: x | y),
        ("logical_xor", lambda x, y: x ^ y),
        ("eq", lambda x, y: x == y),
        ("ne", lambda x, y: x != y),
        ("lt", lambda x, y: x < y),
        ("le", lambda x, y: x <= y),
        ("gt", lambda x, y: x > y),
        ("ge", lambda x, y: x >= y),
    ]:
        _check_torch(fn(ba, bb), fn(tba, tbb), f"bool {name}")
    _check_torch(dd.maximum(ba, bb), torch.maximum(tba, tbb), "bool maximum")
    _check_torch(dd.minimum(ba, bb), torch.minimum(tba, tbb), "bool minimum")
    # Direct bool pow kernel: 0**0=1, 0**1=0, 1**0=1, 1**1=1
    b_dst = dev.allocate(4, dd.bool)
    dev.binary("pow", dd.View(b_dst, 0, (4,), (1,)), ba._operand(), bb._operand())
    check.equal(dev.download(b_dst), [True, True, False, True], label="direct bool pow kernel")


@case("strided, offset, aliased overlap, tail workgroup sizes, 0-D, and empty views", requires="webgpu")
def strided_aliasing_and_workgroup_edges(ctx):
    dev = dd.device("webgpu")
    rng = random.Random(71)

    # Asymmetric 3-D permuted + stepped + offset broadcast (catches reversed odometer axis order!)
    for dt in GPU_DTYPES:
        da, ta = _make_strided_pair(rng, (2, 3, 5), dt, dev)
        db, tb = _make_strided_pair(rng, (1, 3, 1), dt, dev)
        if dt is dd.bool:
            _check_torch(da ^ db, ta ^ tb, f"strided broadcast xor {dt.name}")
        else:
            _check_torch(da + db, ta + tb, f"strided broadcast add {dt.name}")
            _check_torch(da - db, ta - tb, f"strided broadcast sub {dt.name}")

    # Non-multiple-of-64 sizes + neighbor sentinel protection (catches missing i >= M.size and floor division!)
    for n in (1, 63, 64, 65, 130):
        sentinel = -999.0
        dst_buf = dev.upload([sentinel] * (n + 8), dd.float32)
        a_buf = dev.upload([float(i) for i in range(n)], dd.float32)
        b_buf = dev.upload([10.0] * n, dd.float32)
        dev.binary(
            "add",
            dd.View(dst_buf, 3, (n,), (1,)),
            dd.View(a_buf, 0, (n,), (1,)),
            dd.View(b_buf, 0, (n,), (1,)),
        )
        got = dev.download(dst_buf)
        expected = [sentinel] * 3 + [float(i) + 10.0 for i in range(n)] + [sentinel] * 5
        check.equal(
            got,
            expected,
            label=f"offset slice binary add of length {n} (tail elements and sentinel neighbors)",
        )

    # Strided in-place aliasing & shifted overlapping self-add
    ax = dd.tensor([[float(i * 5 + j) for j in range(5)] for i in range(4)], dtype=dd.float32, device=dev)
    tax = torch.tensor([[float(i * 5 + j) for j in range(5)] for i in range(4)], dtype=torch.float32)
    ax[::2].mul_(ax[1::2])
    tax[::2].mul_(tax[1::2])
    _check_torch(ax, tax, "strided in-place aliased mul_")

    sh = dd.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dtype=dd.float32, device=dev)
    dev.binary("add", sh[1:6]._operand(), sh[0:5]._operand(), sh[0:5]._operand())
    check.equal(
        sh.tolist(),
        [1.0, 2.0, 4.0, 6.0, 8.0, 10.0],
        label="shifted overlapping self-add must read clean GPU snapshot before writing",
    )

    # Direct aliasing where ONLY second read operand b aliases dst (a is a distinct buffer)
    al_x = dd.tensor([1.0, 2.0, 3.0, 4.0, 5.0], dtype=dd.float32, device=dev)
    al_y = dd.tensor([10.0, 20.0, 30.0, 40.0], dtype=dd.float32, device=dev)
    dev.binary("add", al_x[1:5]._operand(), al_y._operand(), al_x[0:4]._operand())
    check.equal(
        al_x.tolist(),
        [1.0, 11.0, 22.0, 33.0, 44.0],
        label="binary where only operand b aliases dst must snapshot b on GPU",
    )

    # 2-D workgroup grid split for > 65535 workgroups (verified via lightweight mock GPUDevice)
    dispatched = []

    class _MockBuf:
        def __init__(self, size):
            self.size = size

    class _MockPass:
        def set_pipeline(self, p):
            pass

        def set_bind_group(self, idx, bg, *args, **kwargs):
            pass

        def dispatch_workgroups(self, gx, gy=1, gz=1):
            dispatched.append((gx, gy, gz))

        def end(self):
            pass

    class _MockEnc:
        def copy_buffer_to_buffer(self, *args, **kwargs):
            pass

        def begin_compute_pass(self, *args, **kwargs):
            return _MockPass()

        def finish(self):
            return object()

    class _MockQueue:
        def submit(self, cmds):
            pass

    class _MockGPU:
        queue = _MockQueue()

        def create_buffer_with_data(self, *, data, usage):
            return _MockBuf(len(data))

        def create_buffer(self, *, size, usage):
            return _MockBuf(size)

        def create_command_encoder(self):
            return _MockEnc()

        def create_bind_group(self, *, layout, entries):
            return object()

    class _MockPipe:
        def get_bind_group_layout(self, idx):
            return object()

    sol = ctx.solution
    mock_dev = sol.WebGPUDevice(device=_MockGPU())
    mock_out = sol.WebGPUBuffer(_MockBuf(4), 1, dd.float32)
    big_count = 65535 * 64 + 64
    mock_dev._dispatch(_MockPipe(), (), mock_out, b"\x00" * 16, big_count)
    check.equal(len(dispatched), 1, label="_dispatch must invoke dispatch_workgroups once")
    gx, gy, gz = dispatched[0]
    check.that(
        1 <= gx <= 65535 and gy >= 2 and gx * gy * gz * 64 >= big_count,
        f"_dispatch with count={big_count} must split into a 2-D grid with gx <= 65535 and gy >= 2, got {(gx, gy, gz)}",
    )
    add_wgsl = sol._wgsl_binary_source("add", dd.float32)
    check.that(
        ".y" in add_wgsl,
        "_wgsl_binary_source must combine the y dimension of global_invocation_id for 2-D grids",
    )

    # 0-D scalar and empty tensors
    s1 = dd.tensor(3.5, dtype=dd.float32, device=dev)
    s2 = dd.tensor(-1.25, dtype=dd.float32, device=dev)
    _check_torch(s1 + s2, torch.tensor(3.5) + torch.tensor(-1.25), "0-D scalar add")
    _check_torch(s1 > s2, torch.tensor(3.5) > torch.tensor(-1.25), "0-D scalar gt")

    dev.reset_stats()
    e1 = dd.zeros((2, 0, 3), dtype=dd.float32, device=dev)
    e2 = dd.zeros((2, 0, 3), dtype=dd.float32, device=dev)
    er = e1 + e2
    check.equal(er.shape, (2, 0, 3), label="empty binary add shape")
    check.equal(dev.dispatches, 0, label="empty binary op must perform 0 GPU dispatches")


@case("random strided and broadcast binary ops match PyTorch with zero compute readbacks", requires="webgpu")
def random_strided_binary_property(ctx):
    dev = dd.device("webgpu")

    def prop(rng):
        py_rng = random.Random(int(rng.integers(0, 2**31 - 1)))
        dt = py_rng.choice(GPU_DTYPES)
        ndim = py_rng.randint(1, 3)
        shape = tuple(py_rng.randint(2, 3) for _ in range(ndim))
        b_shape = tuple(1 if py_rng.random() < 0.4 else s for s in shape)
        da, ta = _make_strided_pair(py_rng, shape, dt, dev)
        db, tb = _make_strided_pair(py_rng, b_shape, dt, dev)

        dev.reset_stats()
        if dt is dd.bool:
            r1, t1 = da & db, ta & tb
            r2, t2 = da | db, ta | tb
            r3, t3 = da ^ db, ta ^ tb
        else:
            r1, t1 = da + db, ta + tb
            r2, t2 = da * db, ta * tb
            r3, t3 = da <= db, ta <= tb
        check.equal(dev.readbacks, 0, label="GPU binary ops must cause 0 readbacks before tolist()")
        _check_torch(r1, t1, f"random binary op1 {dt.name} {shape}+{b_shape}")
        _check_torch(r2, t2, f"random binary op2 {dt.name} {shape}+{b_shape}")
        _check_torch(r3, t3, f"random binary op3 {dt.name} {shape}+{b_shape}")

    check.forall(prop, trials=8)

"""Tests for backend-numpy-memory, a lesson of the chain `backends`."""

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
NP_DTYPE = {
    dd.float32: np.dtype(np.float32),
    dd.float64: np.dtype(np.float64),
    dd.int64: np.dtype(np.int64),
    dd.bool: np.dtype(np.bool_),
}
PY_TYPE = {
    dd.float32: float,
    dd.float64: float,
    dd.int64: int,
    dd.bool: bool,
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


def _rand_values(rng, n, dtype):
    if dtype is dd.bool:
        return [rng.random() < 0.5 for _ in range(n)]
    if dtype is dd.int64:
        return [rng.randint(-8, 8) for _ in range(n)]
    return [round(rng.uniform(-4.0, 4.0), 3) for _ in range(n)]


def _make_strided_triple(rng, shape, dtype, dev_np):
    """Build identical permuted, stepped, nonzero-offset views on numpy, python, and torch."""
    if not shape:
        vals = _rand_values(rng, 1, dtype)[0]
        return (
            dd.tensor(vals, dtype=dtype, device=dev_np),
            dd.tensor(vals, dtype=dtype, device="python"),
            torch.tensor(vals, dtype=TORCH_DTYPE[dtype]),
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


@case("worked example: _view_positions, typed casts, and native scalars", public=True)
def worked_example(ctx):
    bk = ctx.solution
    dev = dd.device("numpy")
    check.that(
        isinstance(dev, bk.NumpyDevice) and dev.name == "numpy",
        "dd.device('numpy') must return a registered NumpyDevice with name='numpy'",
    )
    for dt in ALL_DTYPES:
        check.that(dev.supports(dt), f"NumpyDevice must support {dt}")

    buf = dev.upload(list(range(12)), dd.float32)
    v = dd.View(buf, 1, (2, 3), (5, 2))
    pos = bk._view_positions(v)
    check.that(
        isinstance(pos, np.ndarray) and pos.ndim == 1 and pos.dtype == np.intp,
        f"_view_positions must return a 1-D np.intp ndarray, got {type(pos).__name__} "
        f"ndim={getattr(pos, 'ndim', None)} dtype={getattr(pos, 'dtype', None)}",
    )
    check.equal(
        pos.tolist(),
        [1, 3, 5, 6, 8, 10],
        label="_view_positions(View(buf, 1, (2, 3), (5, 2)))",
    )

    b_int = dev.upload([-2.9, 2.9, 0.0], dd.int64)
    check.equal(dev.download(b_int), [-2, 2, 0], label="upload([-2.9, 2.9, 0.0], dd.int64)")

    b_f32 = dev.upload([0.1], dd.float32)
    v0 = dev.read(b_f32, 0)
    check.that(
        type(v0) is float,
        f"read on float32 buffer must return native Python float, got {type(v0).__name__}",
    )
    check.equal(v0, 0.10000000149011612, label="float32 rounding of 0.1 on store")

    src_buf = dev.upload([0.0, -0.0, 2.5, float("nan")], dd.float64)
    dst_buf = dev.allocate(4, dd.bool)
    dev.copy(dd.View(dst_buf, 0, (4,), (1,)), dd.View(src_buf, 0, (4,), (1,)))
    out_bool = dev.download(dst_buf)
    check.equal(out_bool, [False, False, True, True], label="copy float64 -> bool including NaN")
    check.that(
        all(type(x) is bool for x in out_bool),
        f"download on bool buffer must return native Python bools, got {[type(x).__name__ for x in out_bool]}",
    )


@case("memory round-trip: allocate, upload, download, read, write across all dtypes", public=True)
def memory_roundtrip(ctx):
    bk = ctx.solution
    dev = bk.NumpyDevice()
    samples = {
        dd.float32: [0.0, -1.5, 0.1, 3.25],
        dd.float64: [0.0, -1.5, 0.1, 3.25],
        dd.int64: [-10, 0, 7, 2**40],
        dd.bool: [False, True, False, True],
    }
    for dt in ALL_DTYPES:
        py_t = PY_TYPE[dt]
        z = dev.allocate(5, dt)
        check.that(
            isinstance(z, np.ndarray) and z.ndim == 1 and z.shape == (5,) and z.dtype == NP_DTYPE[dt],
            f"allocate(5, {dt}): expected 1-D {NP_DTYPE[dt]} ndarray of length 5, got "
            f"{type(z).__name__} shape={getattr(z, 'shape', None)} dtype={getattr(z, 'dtype', None)}",
        )
        z_list = dev.download(z)
        check.equal(z_list, [py_t(0)] * 5, label=f"allocate(5, {dt}) zeros")
        check.that(
            all(type(v) is py_t for v in z_list),
            f"download(allocate(5, {dt})) must return native {py_t.__name__} elements",
        )
        # Empty allocate and upload
        check.equal(dev.download(dev.allocate(0, dt)), [], label=f"allocate(0, {dt})")
        check.equal(dev.download(dev.upload([], dt)), [], label=f"upload([], {dt})")

        vals = samples[dt]
        want = torch.tensor(vals, dtype=TORCH_DTYPE[dt]).tolist()
        buf = dev.upload(vals, dt)
        check.that(
            isinstance(buf, np.ndarray) and buf.ndim == 1 and buf.dtype == NP_DTYPE[dt],
            f"upload(..., {dt}): expected 1-D {NP_DTYPE[dt]} ndarray, got dtype={getattr(buf, 'dtype', None)}",
        )
        got_list = dev.download(buf)
        check.equal(got_list, want, label=f"download(upload(..., {dt}))")
        check.that(
            all(type(v) is py_t for v in got_list),
            f"download({dt}) must return native {py_t.__name__} values",
        )
        r = dev.read(buf, 2)
        check.that(
            type(r) is py_t,
            f"read({dt}) must return native {py_t.__name__}, got {type(r).__name__}",
        )
        check.equal(r, want[2], label=f"read(buf, 2) for {dt}")

        # write casts and modifies only the target cell
        dev.write(buf, 1, 2.9 if dt is not dd.bool else 2.5)
        expected_written = py_t(2.9) if dt is dd.int64 else (True if dt is dd.bool else torch.tensor([2.9], dtype=TORCH_DTYPE[dt]).item())
        w_val = dev.read(buf, 1)
        check.that(type(w_val) is py_t, f"read after write({dt}) must return native {py_t.__name__}")
        check.equal(w_val, expected_written, label=f"write cast on {dt}")
        check.equal(dev.read(buf, 0), want[0], label=f"write left cell 0 untouched on {dt}")

    # Distinct allocations do not alias
    a = dev.allocate(3, dd.int64)
    b = dev.allocate(3, dd.int64)
    dev.write(a, 0, 42)
    check.equal(dev.download(b), [0, 0, 0], label="separate allocate calls must not share memory")

    # Bool truthiness: negative and NaN -> True; -0.0 and 0.0 -> False
    b_truth = dev.upload([-1.0, float("nan"), -0.0, 0.0], dd.bool)
    check.equal(
        dev.download(b_truth),
        [True, True, False, False],
        label="upload([-1.0, nan, -0.0, 0.0], dd.bool)",
    )
    b_w = dev.allocate(3, dd.bool)
    dev.write(b_w, 0, float("nan"))
    dev.write(b_w, 1, -2.5)
    dev.write(b_w, 2, -0.0)
    check.equal(
        dev.download(b_w),
        [True, True, False],
        label="write(nan / -2.5 / -0.0) into bool buffer",
    )

    # Overflow and NaN->int64 rules: int64 raises OverflowError/ValueError, float32 stores inf
    check.raises(OverflowError, lambda: dev.upload([2**63], dd.int64), label="upload int64 overflow")
    check.raises(ValueError, lambda: dev.upload([float("nan")], dd.int64), label="upload([nan], int64) raises ValueError")
    bi = dev.allocate(2, dd.int64)
    check.raises(OverflowError, lambda: dev.write(bi, 0, 2**63), label="write int64 overflow")
    bf = dev.upload([1e40], dd.float32)
    check.that(math.isinf(dev.read(bf, 0)), "upload([1e40], float32) must store inf")
    dev.write(bf, 0, -1e40)
    check.that(math.isinf(dev.read(bf, 0)) and dev.read(bf, 0) < 0, "write(-1e40, float32) must store -inf")


@case("_view_positions matches dd.strided_positions on 0-D, empty, strided, and broadcast views", public=True)
def view_positions_layouts(ctx):
    bk = ctx.solution
    cases = [
        ("0-D offset 0", dd.View(None, 0, (), ())),
        ("0-D offset 5", dd.View(None, 5, (), ())),
        ("empty 1-D", dd.View(None, 0, (0,), (1,))),
        ("empty middle axis", dd.View(None, 3, (2, 0, 4), (12, 4, 1))),
        ("contiguous 1-D", dd.View(None, 0, (5,), (1,))),
        ("offset contiguous 3-D", dd.View(None, 2, (2, 3, 4), (12, 4, 1))),
        ("permuted stepped 3-D", dd.View(None, 5, (3, 2, 4), (4, 12, 2))),
        ("broadcast stride-0 axis 0", dd.View(None, 1, (3, 4), (0, 2))),
        ("broadcast stride-0 axis 1", dd.View(None, 4, (2, 1, 3), (9, 0, 3))),
        ("all stride-0", dd.View(None, 7, (2, 3), (0, 0))),
    ]
    for name, view in cases:
        got = bk._view_positions(view)
        want = list(dd.strided_positions(view))
        check.that(
            isinstance(got, np.ndarray) and got.ndim == 1 and got.dtype == np.intp,
            f"_view_positions({name}) must return 1-D np.intp ndarray",
        )
        check.equal(
            got.tolist(),
            want,
            label=f"_view_positions on {name} (must match row-major offset + sum(i_d * stride_d))",
        )


@case("fill and copy work on contiguous, strided, offset, 0-D, empty, and broadcast views", public=True)
def fill_and_copy_views(ctx):
    dev = dd.device("numpy")
    for shape in [(), (0,), (2, 0, 3), (5,), (2, 3, 4)]:
        for dt in ALL_DTYPES:
            val = True if dt is dd.bool else (-7 if dt is dd.int64 else -2.5)
            d = dd.full(shape, val, dtype=dt, device=dev)
            t = torch.full(shape, val, dtype=TORCH_DTYPE[dt])
            _check_tensor(d, t, f"dd.full({shape}, {val}, {dt.name})")

    # Strided fill leaves uncovered cells untouched
    base_d = dd.arange(20, dtype=dd.float32, device=dev).reshape(4, 5)
    base_t = torch.arange(20, dtype=torch.float32).reshape(4, 5)
    base_d[1::2, ::2].fill_(99.5)
    base_t[1::2, ::2].fill_(99.5)
    _check_tensor(
        base_d,
        base_t,
        "strided fill_",
        rule="fill must only write cells at _view_positions(dst) and leave other cells untouched",
    )

    # Expanded stride-0 fill
    e = dd.zeros((3, 1), dtype=dd.float32, device=dev)
    e.expand(3, 4).fill_(4.25)
    check.equal(e.tolist(), [[4.25], [4.25], [4.25]], label="fill_ on stride-0 expanded view")

    # fill casts through dtype.python_type (truncates int64 toward zero, NaN -> True for bool)
    fi_buf = dev.allocate(3, dd.int64)
    dev.fill(dd.View(fi_buf, 0, (3,), (1,)), -2.9)
    check.equal(
        dev.download(fi_buf),
        [-2, -2, -2],
        label="fill(-2.9) on int64 must truncate toward zero to -2",
    )
    fb_buf = dev.allocate(2, dd.bool)
    dev.fill(dd.View(fb_buf, 0, (2,), (1,)), float("nan"))
    check.equal(
        dev.download(fb_buf),
        [True, True],
        label="fill(nan) on bool must store True",
    )

    # 0-D copy (with non-zero offsets)
    s0 = dev.upload([9.0, 3.5, 8.0], dd.float64)
    d0 = dev.upload([-1.0, -2.0, -3.0], dd.float64)
    dev.copy(dd.View(d0, 1, (), ()), dd.View(s0, 1, (), ()))
    check.equal(
        dev.download(d0),
        [-1.0, 3.5, -3.0],
        label="0-D dev.copy must copy the scalar element and leave neighbors untouched",
    )

    # Non-contiguous copy + clone + contiguous + device transfer
    dp = dd.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=dd.float32, device="python")
    dn = dp.to("numpy")
    check.that(dn.device is dev, "dp.to('numpy').device must be the registered numpy device")
    check.equal(dn.mT.contiguous().tolist(), dp.mT.contiguous().tolist(), label="transposed contiguous()")
    check.equal(dn.to("python").tolist(), dp.tolist(), label="numpy -> python transfer")
    check.equal(dd.cat([dn, dn], dim=1).tolist(), dd.cat([dp, dp], dim=1).tolist(), label="dd.cat on numpy")
    check.equal(dd.stack([dn, dn], dim=0).tolist(), dd.stack([dp, dp], dim=0).tolist(), label="dd.stack on numpy")


@case("all 16 cross-dtype copies on strided views match PyTorch and python device")
def all_cross_dtype_copies(ctx):
    rng = random.Random(ctx.seed + 101)
    dev = dd.device("numpy")
    for src_dt in ALL_DTYPES:
        d_np, d_py, t = _make_strided_triple(rng, (2, 3, 4), src_dt, dev)
        for dst_dt in ALL_DTYPES:
            got_np = d_np.to(dst_dt)
            got_py = d_py.to(dst_dt)
            got_t = t.to(TORCH_DTYPE[dst_dt])
            _check_tensor(got_np, got_t, f"strided cast {src_dt.name} -> {dst_dt.name}")
            check.equal(
                got_np.tolist(),
                got_py.tolist(),
                label=f"strided cast {src_dt.name} -> {dst_dt.name} matches python device",
            )


@case("same-buffer overlapping copy reads source values before writing destination")
def overlapping_same_buffer_copy(ctx):
    dev = dd.device("numpy")
    # Direct dev.copy on overlapping forward-shifted slice [0:5] -> [1:6]
    buf = dev.upload([10.0, 20.0, 30.0, 40.0, 50.0, 60.0], dd.float32)
    src = dd.View(buf, 0, (5,), (1,))
    dst = dd.View(buf, 1, (5,), (1,))
    dev.copy(dst, src)
    check.equal(
        dev.download(buf),
        [10.0, 10.0, 20.0, 30.0, 40.0, 50.0],
        label="overlapping forward-shifted dev.copy (must materialize src before writing dst)",
    )

    # Overlapping strided 2-D self-transpose in one buffer
    buf2 = dev.upload(list(range(9)), dd.int64)
    src2 = dd.View(buf2, 0, (3, 3), (1, 3))
    dst2 = dd.View(buf2, 0, (3, 3), (3, 1))
    dev.copy(dst2, src2)
    check.equal(
        dev.download(buf2),
        [0, 3, 6, 1, 4, 7, 2, 5, 8],
        label="in-buffer self-transpose dev.copy",
    )

    # Same-buffer disjoint slice copy via Tensor.copy_
    d = dd.arange(24, dtype=dd.float32, device=dev).reshape(6, 4)
    t = torch.arange(24, dtype=torch.float32).reshape(6, 4)
    d[:3].copy_(d[3:])
    t[:3].copy_(t[3:])
    _check_tensor(d, t, "d[:3].copy_(d[3:])")


@case("random strided views: _view_positions, fill, and copy match python device and PyTorch")
def random_strided_property(ctx):
    bk = ctx.solution
    dev = dd.device("numpy")

    def prop(rng):
        py_rng = random.Random(int(rng.integers(0, 2**31 - 1)))
        shape = tuple(py_rng.choice([1, 2, 3, 4]) for _ in range(py_rng.randint(1, 3)))
        dt = py_rng.choice(ALL_DTYPES)
        d_np, d_py, t = _make_strided_triple(py_rng, shape, dt, dev)
        v = dd.View(d_np._storage.buffer, d_np.storage_offset(), d_np.shape, d_np.stride())
        check.equal(
            bk._view_positions(v).tolist(),
            list(dd.strided_positions(v)),
            label=f"random _view_positions shape={shape}",
        )
        dst_dt = py_rng.choice(ALL_DTYPES)
        got_np = d_np.to(dst_dt)
        _check_tensor(got_np, t.to(TORCH_DTYPE[dst_dt]), f"random cast {dt.name}->{dst_dt.name}")
        check.equal(
            got_np.tolist(),
            d_py.to(dst_dt).tolist(),
            label=f"random cast {dt.name}->{dst_dt.name} matches python device",
        )
        # Strided fill_ into a fresh tensor slice
        pad_shape = tuple(2 * s + 1 for s in shape)
        f_np = dd.zeros(pad_shape, dtype=dt, device=dev)
        f_t = torch.zeros(pad_shape, dtype=TORCH_DTYPE[dt])
        sl = (slice(1, None, 2),) * len(shape)
        fill_v = True if dt is dd.bool else (py_rng.randint(-5, 5) if dt is dd.int64 else round(py_rng.uniform(-3, 3), 2))
        f_np[sl].fill_(fill_v)
        f_t[sl].fill_(fill_v)
        _check_tensor(f_np, f_t, f"random strided fill_ {shape} {dt.name}")

    check.forall(prop, trials=15)

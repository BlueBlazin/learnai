"""Tests for backend-webgpu-memory, a lesson of the chain `backends`."""

import math
import random

import wgpu

import dyad as dd
from learnai.judge import case, check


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


@case("worked example: registration, dtypes, buffer transfers, and readback count", public=True, requires="webgpu")
def worked_example(ctx):
    sol = ctx.solution
    dev = dd.device("webgpu")
    check.that(
        isinstance(dev, sol.WebGPUDevice),
        "dd.device('webgpu') must be an instance of WebGPUDevice",
    )
    check.equal(dev.name, "webgpu", label="WebGPUDevice.name")
    check.equal(
        dev.dtypes,
        (dd.float32, dd.int64, dd.bool),
        label="WebGPUDevice.dtypes must be (float32, int64, bool)",
    )
    check.that(dev.supports(dd.float32), "WebGPUDevice must support dd.float32")
    check.that(dev.supports(dd.int64), "WebGPUDevice must support dd.int64")
    check.that(dev.supports(dd.bool), "WebGPUDevice must support dd.bool")
    check.that(not dev.supports(dd.float64), "WebGPUDevice must reject dd.float64")
    check.raises(
        TypeError,
        lambda: dd.zeros(4, dtype=dd.float64, device="webgpu"),
        label="dd.zeros(..., dtype=dd.float64, device='webgpu')",
    )

    dev.reset_stats()
    z = dev.allocate(4, dd.float32)
    check.that(isinstance(z, sol.WebGPUBuffer), "allocate must return a WebGPUBuffer")
    check.equal(z.size, 4, label="allocated buffer size")
    check.that(z.dtype is dd.float32, "allocated buffer dtype must be dd.float32")
    check.equal(dev.readbacks, 0, label="allocate must not increment readbacks")
    check.equal(dev.download(z), [0.0, 0.0, 0.0, 0.0], label="zero-filled allocate download")
    check.equal(dev.readbacks, 1, label="download must increment readbacks by 1")

    b_f = dev.upload([0.1, -2.5, 3.0], dd.float32)
    check.equal(dev.readbacks, 1, label="upload must not increment readbacks")
    out_f = dev.download(b_f)
    check.equal(out_f, [0.10000000149011612, -2.5, 3.0], label="float32 upload/download")
    check.that(all(type(v) is float for v in out_f), "float32 download must return native Python floats")
    val = dev.read(b_f, 1)
    check.equal(val, -2.5, label="float32 read(1)")
    check.that(type(val) is float, "float32 read must return native Python float")
    check.equal(dev.readbacks, 3, label="read must increment readbacks by 1")

    dev.write(b_f, 1, 7.25)
    check.equal(dev.readbacks, 3, label="write must not increment readbacks")
    check.equal(dev.download(b_f), [0.10000000149011612, 7.25, 3.0], label="download after write(1, 7.25)")

    b_i = dev.upload([-2.9, 2.9, 0.0], dd.int64)
    check.equal(dev.download(b_i), [-2, 2, 0], label="int64 upload truncates floats toward zero")

    b_b = dev.upload([0.0, -0.0, -1.0, float("nan")], dd.bool)
    out_b = dev.download(b_b)
    check.equal(out_b, [False, False, True, True], label="bool upload truthiness including -1.0 and NaN")
    check.that(all(type(v) is bool for v in out_b), "bool download must return native Python bools")

    t = dd.tensor([[1.5, -2.25], [0.0, 4.0]], dtype=dd.float32, device="webgpu")
    dev.reset_stats()
    tp = t.to("python")
    check.equal(tp.tolist(), [[1.5, -2.25], [0.0, 4.0]], label="webgpu tensor .to('python') round-trip")
    check.equal(dev.readbacks, 1, label="contiguous .to('python') must perform 1 readback")


@case("allocate and empty buffers: usage flags, 4-byte GPU floor, and zero readbacks", public=True, requires="webgpu")
def allocate_and_empty_buffers(ctx):
    sol = ctx.solution
    dev = dd.device("webgpu")
    required_usage = wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC | wgpu.BufferUsage.COPY_DST

    for dt, py_type, zero in (
        (dd.float32, float, 0.0),
        (dd.int64, int, 0),
        (dd.bool, bool, False),
    ):
        dev.reset_stats()
        buf = dev.allocate(5, dt)
        check.that(isinstance(buf, sol.WebGPUBuffer), f"allocate({dt.name}) must return WebGPUBuffer")
        check.equal(buf.size, 5, label=f"allocate({dt.name}) size")
        check.that(buf.dtype is dt, f"allocate({dt.name}) dtype")
        check.that(
            buf.gpu_buffer.size >= 20,
            f"allocate(5, {dt.name}) GPU buffer size {buf.gpu_buffer.size} < 20 bytes",
        )
        check.that(
            (buf.gpu_buffer.usage & required_usage) == required_usage,
            f"allocate({dt.name}) GPU buffer must include STORAGE | COPY_SRC | COPY_DST usage",
        )
        vals = dev.download(buf)
        check.equal(vals, [zero] * 5, label=f"allocate(5, {dt.name}) zero values")
        check.that(
            all(type(v) is py_type for v in vals),
            f"download({dt.name}) must return native {py_type.__name__}",
        )
        check.equal(dev.readbacks, 1, label=f"download(5, {dt.name}) readbacks")

        # Empty allocation and empty upload: GPU buffer >= 4 bytes, logical size == 0, 0 readbacks on download
        dev.reset_stats()
        emp_a = dev.allocate(0, dt)
        check.equal(emp_a.size, 0, label=f"allocate(0, {dt.name}) logical size")
        check.that(
            emp_a.gpu_buffer.size >= 4,
            f"allocate(0, {dt.name}) must allocate at least 4 bytes on GPU, got {emp_a.gpu_buffer.size}",
        )
        check.that(
            (emp_a.gpu_buffer.usage & required_usage) == required_usage,
            f"allocate(0, {dt.name}) usage must include STORAGE | COPY_SRC | COPY_DST",
        )
        check.equal(dev.download(emp_a), [], label=f"download empty allocated {dt.name}")
        check.equal(dev.readbacks, 0, label=f"download empty allocated {dt.name} must not increment readbacks")

        emp_u = dev.upload([], dt)
        check.equal(emp_u.size, 0, label=f"upload([], {dt.name}) logical size")
        check.that(
            emp_u.gpu_buffer.size >= 4,
            f"upload([], {dt.name}) must allocate at least 4 bytes on GPU, got {emp_u.gpu_buffer.size}",
        )
        check.that(
            (emp_u.gpu_buffer.usage & required_usage) == required_usage,
            f"upload([], {dt.name}) usage must include STORAGE | COPY_SRC | COPY_DST",
        )
        check.equal(dev.download(emp_u), [], label=f"download empty uploaded {dt.name}")
        check.equal(dev.readbacks, 0, label=f"download empty uploaded {dt.name} must not increment readbacks")


@case("upload, download, read, and write across float32, int64, and bool edge cases", public=True, requires="webgpu")
def upload_download_read_write_edge_cases(ctx):
    dev = dd.device("webgpu")

    # float32: rounding, special IEEE values, overflow to inf, point read/write at odd and even positions
    f_vals = [0.0, -0.0, 1.25, -3.5, float("nan"), float("inf"), float("-inf"), 1e40]
    bf = dev.upload(f_vals, dd.float32)
    got_f = dev.download(bf)
    expected_f = [0.0, -0.0, 1.25, -3.5, float("nan"), float("inf"), float("-inf"), float("inf")]
    check.that(
        _close(got_f, expected_f, tol=1e-6),
        "float32 upload/download mismatch on special values and overflow",
        f"expected: {expected_f!r}\ngot:      {got_f!r}",
    )
    check.that(math.isnan(dev.read(bf, 4)), "read(bf, 4) must return NaN")
    check.that(math.isinf(dev.read(bf, 7)) and dev.read(bf, 7) > 0, "1e40 must overflow to +inf in float32")
    dev.write(bf, 3, -9.5)
    dev.write(bf, 6, 4.25)
    check.equal(dev.read(bf, 2), 1.25, label="write at index 3 must leave index 2 untouched")
    check.equal(dev.read(bf, 3), -9.5, label="write at odd index 3")
    check.equal(dev.read(bf, 6), 4.25, label="write at even index 6")
    dev.write(bf, 0, 1e40)
    w_inf = dev.read(bf, 0)
    check.that(
        math.isinf(w_inf) and w_inf > 0,
        "write(bf, 0, 1e40) must overflow to +inf in float32 without raising",
    )

    # int64 (i32 on GPU): boundaries, truncation, overflow raises OverflowError
    i_vals = [-(2**31), -17, 0, 42, 2**31 - 1]
    bi = dev.upload(i_vals, dd.int64)
    got_i = dev.download(bi)
    check.equal(got_i, i_vals, label="int32 boundary upload/download")
    check.that(all(type(v) is int for v in got_i), "int64 download must return native Python ints")
    dev.write(bi, 1, -8.9)
    dev.write(bi, 2, 7.9)
    check.equal(dev.read(bi, 1), -8, label="int64 write truncates negative float toward zero")
    check.equal(dev.read(bi, 2), 7, label="int64 write truncates positive float toward zero")
    check.that(type(dev.read(bi, 1)) is int, "int64 read must return native Python int")
    check.raises(OverflowError, lambda: dev.upload([2**31], dd.int64), label="upload(2**31, int64)")
    check.raises(OverflowError, lambda: dev.upload([-(2**31) - 1], dd.int64), label="upload(-2**31-1, int64)")
    check.raises(OverflowError, lambda: dev.write(bi, 0, 2**31), label="write(2**31, int64)")
    check.raises(OverflowError, lambda: dev.write(bi, 0, -(2**31) - 1), label="write(-2**31-1, int64)")

    # bool (u32 0/1 on GPU): truthiness on upload and write, native bool on download and read
    b_in = [False, True, 0, 1, -5, 0.0, -0.0, -1.0, float("nan"), float("inf")]
    b_exp = [False, True, False, True, True, False, False, True, True, True]
    bb = dev.upload(b_in, dd.bool)
    got_b = dev.download(bb)
    check.equal(got_b, b_exp, label="bool upload truthiness")
    check.that(all(type(v) is bool for v in got_b), "bool download must return native Python bools")
    dev.write(bb, 0, float("nan"))
    dev.write(bb, 1, -0.0)
    dev.write(bb, 2, -2.5)
    r0, r1, r2 = dev.read(bb, 0), dev.read(bb, 1), dev.read(bb, 2)
    check.equal([r0, r1, r2], [True, False, True], label="bool write truthiness")
    check.that(
        type(r0) is bool and type(r1) is bool and type(r2) is bool,
        "bool read must return native Python bools",
    )


@case("dyad tensor round-trips, strided reads/writes, float64 refusal, and _ensure_device caching", requires="webgpu")
def dyad_roundtrips_and_device_caching(ctx):
    sol = ctx.solution
    dev = dd.device("webgpu")

    # _ensure_device returns the same cached GPUDevice across calls
    gpu_dev1 = dev._ensure_device()
    gpu_dev2 = dev._ensure_device()
    check.that(gpu_dev1 is gpu_dev2, "_ensure_device must cache and reuse the logical GPUDevice")

    # Fresh instance with pre-supplied device reuses it
    fresh = sol.WebGPUDevice(device=gpu_dev1)
    check.that(fresh._ensure_device() is gpu_dev1, "WebGPUDevice(device=...) must reuse supplied GPUDevice")

    # Pre-supplied adapter is reused without requesting a new adapter; fallback and RuntimeError paths work
    orig_req = wgpu.gpu.request_adapter_sync
    adapter_calls = []
    fake_gpu_dev = object()

    class _FakeAdapter:
        def request_device_sync(self, *args, **kwargs):
            return fake_gpu_dev

    fake_adapter = _FakeAdapter()
    try:
        # 1. Passing adapter=dev._adapter must reuse _adapter without calling request_adapter_sync
        def fail_req(*args, **kwargs):
            adapter_calls.append((args, kwargs))
            raise AssertionError("request_adapter_sync must not be called when adapter is provided")

        wgpu.gpu.request_adapter_sync = fail_req
        with_real_adapter = sol.WebGPUDevice(adapter=dev._adapter)
        _ = with_real_adapter._ensure_device()
        check.that(
            with_real_adapter._adapter is dev._adapter,
            "WebGPUDevice(adapter=...) must keep and reuse the supplied adapter",
        )
        check.equal(len(adapter_calls), 0, label="WebGPUDevice(adapter=...) must not call request_adapter_sync")

        # 2. High-performance returning None must fall back to default request_adapter_sync()
        fallback_calls = []

        def fallback_req(*args, **kwargs):
            fallback_calls.append(kwargs.get("power_preference"))
            if kwargs.get("power_preference") == "high-performance":
                return None
            return fake_adapter

        wgpu.gpu.request_adapter_sync = fallback_req
        fb_dev = sol.WebGPUDevice()
        got_fb = fb_dev._ensure_device()
        check.that(got_fb is fake_gpu_dev, "_ensure_device fallback must use adapter returned by default call")
        check.that(fb_dev._adapter is fake_adapter, "_ensure_device must cache the fallback adapter")
        check.equal(
            len(fallback_calls),
            2,
            label="_ensure_device must try high-performance first and fall back to default request_adapter_sync()",
        )

        # 3. Both calls returning None must raise RuntimeError
        wgpu.gpu.request_adapter_sync = lambda *args, **kwargs: None
        no_gpu_dev = sol.WebGPUDevice()
        check.raises(
            RuntimeError,
            no_gpu_dev._ensure_device,
            label="_ensure_device when no WebGPU adapter is available",
        )
    finally:
        wgpu.gpu.request_adapter_sync = orig_req

    # Cross-device round-trips across 0-D, 1-D, 2-D, 3-D, and empty shapes
    for dt, sample in (
        (dd.float32, [[[1.25, -0.5], [3.0, 0.0]], [[-2.5, 4.75], [0.5, -1.0]]]),
        (dd.int64, [[[-3, 0], [5, 12]], [[7, -9], [1, 2]]]),
        (dd.bool, [[[True, False], [False, True]], [[True, True], [False, False]]]),
    ):
        t_gpu = dd.tensor(sample, dtype=dt, device="webgpu")
        check.that(t_gpu.device is dev, f"tensor device must be webgpu for {dt.name}")
        check.equal(t_gpu.to("python").tolist(), sample, label=f"3-D webgpu -> python ({dt.name})")
        check.equal(t_gpu.to("numpy").tolist(), sample, label=f"3-D webgpu -> numpy ({dt.name})")
        check.equal(
            dd.tensor(sample, dtype=dt, device="python").to("webgpu").to("python").tolist(),
            sample,
            label=f"python -> webgpu -> python ({dt.name})",
        )

        # Non-contiguous view .tolist(), .item(), and element assignment through view offsets
        t_view = t_gpu.permute(1, 0, 2)
        expected_perm = dd.tensor(sample, dtype=dt, device="python").permute(1, 0, 2)
        check.equal(t_view.tolist(), expected_perm.tolist(), label=f"permuted webgpu .tolist() ({dt.name})")
        dev.reset_stats()
        scalar_val = t_view[1, 0, 1].item()
        check.equal(scalar_val, expected_perm[1, 0, 1].item(), label=f"strided .item() ({dt.name})")
        check.equal(dev.readbacks, 1, label="single .item() must perform exactly 1 readback")

        # 0-D and empty tensors
        t0 = dd.tensor(sample[0][0][0], dtype=dt, device="webgpu")
        check.equal(t0.item(), sample[0][0][0], label=f"0-D webgpu .item() ({dt.name})")
        te = dd.zeros((2, 0, 3), dtype=dt, device="webgpu")
        check.equal(te.to("python").tolist(), [[], []], label=f"empty webgpu .to('python') ({dt.name})")

    # Element mutation through dyad __setitem__ uses write() at non-zero offsets
    m = dd.zeros((2, 3), dtype=dd.int64, device="webgpu")
    m[1, 2] = 99
    m[0, 1] = -7
    check.equal(m.tolist(), [[0, -7, 0], [0, 0, 99]], label="2-D element assignment on webgpu")

    # float64 rejected both directly and via .to('webgpu')
    check.raises(
        TypeError,
        lambda: dd.tensor([1.0, 2.0], dtype=dd.float64, device="webgpu"),
        label="dd.tensor(..., dtype=dd.float64, device='webgpu')",
    )
    check.raises(
        TypeError,
        lambda: dd.tensor([1.0, 2.0], dtype=dd.float64, device="python").to("webgpu"),
        label="float64 tensor .to('webgpu')",
    )


@case("random buffer sizes, dtypes, point reads, and point writes match reference state", requires="webgpu")
def random_buffers_property(ctx):
    dev = dd.device("webgpu")

    def prop(rng):
        py_rng = random.Random(int(rng.integers(0, 2**31 - 1)))
        dt = py_rng.choice((dd.float32, dd.int64, dd.bool))
        n = py_rng.randint(0, 48)
        if dt is dd.float32:
            raw = [round(py_rng.uniform(-50.0, 50.0), 2) for _ in range(n)]
            # Round through float32 via dd.tensor on python so comparison is exact
            expected = dd.tensor(raw, dtype=dd.float32, device="python").tolist()
        elif dt is dd.int64:
            expected = [py_rng.randint(-100_000, 100_000) for _ in range(n)]
        else:
            expected = [py_rng.random() < 0.5 for _ in range(n)]

        dev.reset_stats()
        buf = dev.upload(expected, dt)
        check.equal(buf.size, n, label=f"upload size ({dt.name}, n={n})")
        check.equal(dev.readbacks, 0, label="upload must cause 0 readbacks")

        expected_rb = 0
        if n > 0:
            for _ in range(min(5, n)):
                pos = py_rng.randrange(n)
                if dt is dd.float32:
                    new_v = dd.tensor(round(py_rng.uniform(-20.0, 20.0), 2), dtype=dd.float32).item()
                elif dt is dd.int64:
                    new_v = py_rng.randint(-50_000, 50_000)
                else:
                    new_v = py_rng.random() < 0.5
                dev.write(buf, pos, new_v)
                expected[pos] = new_v
                got_one = dev.read(buf, pos)
                expected_rb += 1
                check.equal(got_one, new_v, label=f"read after write at pos={pos} ({dt.name})")
        got_all = dev.download(buf)
        if n > 0:
            expected_rb += 1
        check.equal(got_all, expected, label=f"full download ({dt.name}, n={n})")
        check.equal(dev.readbacks, expected_rb, label=f"exact readback count ({dt.name}, n={n})")

    check.forall(prop, trials=12)

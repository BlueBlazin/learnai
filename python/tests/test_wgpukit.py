"""Tests for ``learnai.kit.wgpukit`` WebGPU compute runner (CPU-only + live GPU)."""

from __future__ import annotations

import struct
import time

import numpy as np
import pytest

from learnai.kit import wgpukit
from learnai.kit.wgpukit import (
    WGPUContext,
    compare_kernels,
    dispatch_wgsl,
    get_context,
    pack_struct,
    pack_u32,
    pack_uniforms,
    pack_uniforms_fmt,
    time_wgsl,
    webgpu_available,
)

# --------------------------------------------------------------------------------------
# CPU-only unit tests (always run, even on machines without wgpu or a GPU)
# --------------------------------------------------------------------------------------


def test_pack_uniforms_and_alignment():
    # Single u32 padded to 16 bytes
    raw = pack_uniforms(7)
    assert len(raw) == 16
    assert struct.unpack("<4I", raw) == (7, 0, 0, 0)

    # Mixed u32, negative i32, f32, bool -> 16 bytes exact
    mixed = pack_uniforms(128, -5, 1.5, True)
    assert len(mixed) == 16
    a, b, c, d = struct.unpack("<IifI", mixed)
    assert (a, b, d) == (128, -5, 1)
    assert np.isclose(c, 1.5)

    # 5 scalars (20 bytes) padded to 32 bytes
    five = pack_uniforms(1, 2, 3, 4, 5)
    assert len(five) == 32
    assert struct.unpack("<8I", five) == (1, 2, 3, 4, 5, 0, 0, 0)

    # Empty packs to 16 zero bytes
    assert pack_uniforms() == b"\x00" * 16

    # pack_u32 and pack_struct / pack_uniforms_fmt
    u = pack_u32(10, 20, 30)
    assert len(u) == 16 and struct.unpack("<4I", u) == (10, 20, 30, 0)

    s = pack_struct("IIf", 64, 32, 0.25)
    assert len(s) == 16
    assert s == pack_uniforms_fmt("<IIf", 64, 32, 0.25)
    m, n, scale, pad = struct.unpack("<IIfI", s)
    assert (m, n, pad) == (64, 32, 0) and np.isclose(scale, 0.25)


def test_pack_uniforms_errors():
    with pytest.raises(ValueError, match="32 bits"):
        pack_uniforms(1 << 40)
    with pytest.raises(TypeError, match="int, float, or bool"):
        pack_uniforms("bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="out of range"):
        pack_u32(-1)
    with pytest.raises(TypeError, match="integers"):
        pack_u32(1.5)  # type: ignore[arg-type]


def test_wgpukit_cpu_counters_and_compare_kernels():
    # Constructing WGPUContext without touching GPU must not import or require wgpu.
    ctx = WGPUContext()
    assert ctx.counters.snapshot() == {
        "dispatches": 0,
        "pipelines_compiled": 0,
        "buffers_allocated": 0,
        "bytes_allocated": 0,
        "peak_bytes": 0,
        "readbacks": 0,
    }
    ctx.counters.add("dispatches", 3)
    with ctx.fresh_counters() as scoped:
        assert scoped is ctx
        assert ctx.counters.dispatches == 0

    # Interleaved CPU-callable timing test
    cand_ms, base_ms, ratio = compare_kernels(
        lambda: time.sleep(0.0005),
        lambda: time.sleep(0.002),
        warmup=1,
        repeats=3,
    )
    assert cand_ms > 0.0 and base_ms > 0.0
    assert ratio < 0.7


def test_webgpu_available_handles_missing_package(monkeypatch):
    monkeypatch.setattr(wgpukit, "_import_wgpu", lambda: (_ for _ in ()).throw(RuntimeError("no")))
    assert webgpu_available() is False


# --------------------------------------------------------------------------------------
# Live WebGPU tests (skipped cleanly when no adapter is available)
# --------------------------------------------------------------------------------------

_SCALE_ADD_WGSL = """
struct Params {
    n: u32,
    alpha: f32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> b: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i < params.n) {
        out[i] = params.alpha * a[i] + b[i];
    }
}
"""


@pytest.mark.skipif(not webgpu_available(), reason="requires a WebGPU adapter")
def test_wgpu_upload_dispatch_read_and_counters():
    rng = np.random.default_rng(42)
    n = 257
    a = rng.standard_normal(n).astype(np.float32)
    b = rng.standard_normal(n).astype(np.float32)
    alpha = 2.5

    with WGPUContext() as ctx:
        buf_a = ctx.upload(a)
        buf_b = ctx.upload(b)
        buf_out = ctx.alloc((n,), dtype=np.float32)

        assert ctx.counters.buffers_allocated == 3
        assert ctx.counters.bytes_allocated == 3 * n * 4
        assert ctx.counters.peak_bytes == 3 * n * 4

        uniforms = pack_uniforms(n, alpha)
        wg = ((n + 63) // 64, 1, 1)
        ctx.dispatch(_SCALE_ADD_WGSL, [buf_a, buf_b, buf_out, uniforms], wg)
        assert ctx.counters.pipelines_compiled == 1
        assert ctx.counters.dispatches == 1

        # Second dispatch hits pipeline cache
        ctx.dispatch(_SCALE_ADD_WGSL, [buf_a, buf_b, buf_out, uniforms], wg)
        assert ctx.counters.pipelines_compiled == 1
        assert ctx.counters.dispatches == 2

        got = buf_out.read()
        assert ctx.counters.readbacks == 1
        np.testing.assert_allclose(got, alpha * a + b, rtol=1e-5, atol=1e-5)

        # Freeing lowers live bytes so a subsequent equal-size allocation does not raise peak_bytes
        buf_a.free()
        assert buf_a.freed
        buf_c = ctx.alloc((n,), dtype=np.float32)
        assert ctx.counters.bytes_allocated == 4 * n * 4
        assert ctx.counters.peak_bytes == 3 * n * 4
        buf_c.free()

        with pytest.raises(RuntimeError, match="freed"):
            buf_a.read()


@pytest.mark.skipif(not webgpu_available(), reason="requires a WebGPU adapter")
def test_wgpu_run_kernel_and_convenience_wrappers():
    rng = np.random.default_rng(7)
    n = 128
    a = rng.standard_normal(n).astype(np.float32)
    b = rng.standard_normal(n).astype(np.float32)
    uniforms = pack_uniforms(n, -1.25)

    ctx = get_context()
    with ctx.fresh_counters():
        (out,) = ctx.run_kernel(
            _SCALE_ADD_WGSL,
            inputs=[a, b],
            output_specs=[((n,), np.float32)],
            workgroups=(2, 1, 1),
            uniforms=uniforms,
        )
        np.testing.assert_allclose(out, -1.25 * a + b, rtol=1e-5, atol=1e-5)
        assert ctx.counters.dispatches == 1
        assert ctx.counters.readbacks == 1

    # dispatch_wgsl and time_wgsl convenience helpers
    buf_a = ctx.upload(a)
    buf_b = ctx.upload(b)
    buf_out = ctx.alloc((n,), dtype=np.float32)
    try:
        dispatch_wgsl(_SCALE_ADD_WGSL, [buf_a, buf_b, buf_out, uniforms], (2, 1, 1), ctx=ctx)
        np.testing.assert_allclose(buf_out.read(), -1.25 * a + b, rtol=1e-5, atol=1e-5)

        ms = time_wgsl(
            _SCALE_ADD_WGSL,
            [buf_a, buf_b, buf_out, uniforms],
            (2, 1, 1),
            warmup=2,
            iters=5,
            repeats=3,
            ctx=ctx,
        )
        assert ms > 0.0 and np.isfinite(ms)

        c_ms, b_ms, ratio = ctx.compare_kernels(
            lambda: ctx.dispatch(_SCALE_ADD_WGSL, [buf_a, buf_b, buf_out, uniforms], (2, 1, 1)),
            lambda: ctx.dispatch(_SCALE_ADD_WGSL, [buf_a, buf_b, buf_out, uniforms], (2, 1, 1)),
            warmup=2,
            repeats=5,
        )
        assert c_ms > 0.0 and b_ms > 0.0 and ratio > 0.0
    finally:
        buf_a.free()
        buf_b.free()
        buf_out.free()


@pytest.mark.skipif(not webgpu_available(), reason="requires a WebGPU adapter")
def test_wgpu_tiled_gemm_portable():
    """Smoke-test 16x16 workgroup-tiled GEMM across WebGPU backends."""
    gemm_wgsl = """
struct Dims { m: u32, k: u32, n: u32, _pad: u32 };
@group(0) @binding(0) var<storage, read> a_buf: array<f32>;
@group(0) @binding(1) var<storage, read> b_buf: array<f32>;
@group(0) @binding(2) var<storage, read_write> c_buf: array<f32>;
@group(0) @binding(3) var<uniform> dims: Dims;
var<workgroup> tile_a: array<f32, 256>;
var<workgroup> tile_b: array<f32, 256>;
@compute @workgroup_size(16, 16, 1)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let row: u32 = wid.y * 16u + lid.y;
    let col: u32 = wid.x * 16u + lid.x;
    var acc: f32 = 0.0;
    let num_tiles: u32 = (dims.k + 15u) / 16u;
    for (var t: u32 = 0u; t < num_tiles; t = t + 1u) {
        let a_col: u32 = t * 16u + lid.x;
        let b_row: u32 = t * 16u + lid.y;
        if (row < dims.m && a_col < dims.k) { tile_a[lid.y * 16u + lid.x] = a_buf[row * dims.k + a_col]; }
        else { tile_a[lid.y * 16u + lid.x] = 0.0; }
        if (b_row < dims.k && col < dims.n) { tile_b[lid.y * 16u + lid.x] = b_buf[b_row * dims.n + col]; }
        else { tile_b[lid.y * 16u + lid.x] = 0.0; }
        workgroupBarrier();
        for (var i: u32 = 0u; i < 16u; i = i + 1u) { acc = fma(tile_a[lid.y * 16u + i], tile_b[i * 16u + lid.x], acc); }
        workgroupBarrier();
    }
    if (row < dims.m && col < dims.n) { c_buf[row * dims.n + col] = acc; }
}
"""
    a = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)
    b = np.array([[1.0, 0.0, 2.0, -1.0], [0.0, 1.0, 1.0, 2.0], [2.0, -1.0, 0.0, 1.0]], dtype=np.float32)
    with WGPUContext() as ctx:
        (got_c,) = ctx.run_kernel(
            gemm_wgsl,
            inputs=[a, b],
            output_specs=[((2, 4), np.float32)],
            workgroups=(1, 1, 1),
            uniforms=pack_u32(2, 3, 4),
        )
        np.testing.assert_allclose(got_c, a @ b, rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(not webgpu_available(), reason="requires a WebGPU adapter")
def test_wgpu_uint32_quantized_gemv_portable():
    """Smoke-test uint32 nibble-unpack quantized GEMV across WebGPU backends."""
    gemv_wgsl = """
struct Params { N: u32, K: u32, group_size: u32, num_groups: u32 };
@group(0) @binding(0) var<storage, read> x_in: array<f32>;
@group(0) @binding(1) var<storage, read> w_packed: array<u32>;
@group(0) @binding(2) var<storage, read> scales: array<f32>;
@group(0) @binding(3) var<storage, read> biases: array<f32>;
@group(0) @binding(4) var<storage, read_write> y_out: array<f32>;
@group(0) @binding(5) var<uniform> params: Params;
var<workgroup> ssum: array<f32, 256>;
@compute @workgroup_size(256, 1, 1)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let row: u32 = wid.x;
    let tid: u32 = lid.x;
    let num_words: u32 = params.K / 8u;
    var acc: f32 = 0.0;
    if (row < params.N) {
        for (var w_idx: u32 = tid; w_idx < num_words; w_idx = w_idx + 256u) {
            let word: u32 = w_packed[row * num_words + w_idx];
            let k_base: u32 = w_idx * 8u;
            let g: u32 = k_base / params.group_size;
            let sc: f32 = scales[row * params.num_groups + g];
            let bi: f32 = biases[row * params.num_groups + g];
            acc = acc
                + x_in[k_base + 0u] * (f32(word & 0xFu) * sc + bi)
                + x_in[k_base + 1u] * (f32((word >> 4u) & 0xFu) * sc + bi)
                + x_in[k_base + 2u] * (f32((word >> 8u) & 0xFu) * sc + bi)
                + x_in[k_base + 3u] * (f32((word >> 12u) & 0xFu) * sc + bi)
                + x_in[k_base + 4u] * (f32((word >> 16u) & 0xFu) * sc + bi)
                + x_in[k_base + 5u] * (f32((word >> 20u) & 0xFu) * sc + bi)
                + x_in[k_base + 6u] * (f32((word >> 24u) & 0xFu) * sc + bi)
                + x_in[k_base + 7u] * (f32((word >> 28u) & 0xFu) * sc + bi);
        }
    }
    ssum[tid] = acc;
    workgroupBarrier();
    var s: u32 = 128u;
    loop {
        if (s == 0u) { break; }
        if (tid < s) { ssum[tid] = ssum[tid] + ssum[tid + s]; }
        workgroupBarrier();
        s = s >> 1u;
    }
    if (row < params.N && tid == 0u) { y_out[row] = ssum[0]; }
}
"""
    w_packed = np.array([[0x61C590E3, 0xAD7B482F], [0x76543210, 0xFEDCBA98]], dtype=np.uint32)
    scales = np.array([[0.25, 0.5], [0.1, 0.2]], dtype=np.float32)
    biases = np.array([[-1.0, -2.0], [-0.5, -1.5]], dtype=np.float32)
    x = np.arange(1, 17, dtype=np.float32) * np.float32(0.25)
    with WGPUContext() as ctx:
        (got_y,) = ctx.run_kernel(
            gemv_wgsl,
            inputs=[x, w_packed, scales, biases],
            output_specs=[((2,), np.float32)],
            workgroups=(2, 1, 1),
            uniforms=pack_u32(2, 16, 8, 2),
        )
        codes = np.array(
            [
                [3, 14, 0, 9, 5, 12, 1, 6, 15, 2, 8, 4, 11, 7, 13, 10],
                [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
            ],
            dtype=np.float32,
        )
        expected_y = (codes * np.repeat(scales, 8, axis=1) + np.repeat(biases, 8, axis=1)) @ x
        np.testing.assert_allclose(got_y, expected_y, rtol=1e-4, atol=1e-4)

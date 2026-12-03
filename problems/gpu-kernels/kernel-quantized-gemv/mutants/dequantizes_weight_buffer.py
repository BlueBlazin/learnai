# BUG: Allocates a full float32 (N, K) dequantized weight buffer on GPU and runs two dispatches instead of unpacking nibbles in registers.
from __future__ import annotations

import numpy as np

from learnai.kit.wgpukit import WGPUContext, get_context, pack_u32

_DEQUANT_WGSL = """
struct Params { N: u32, K: u32, group_size: u32, num_groups: u32 };
@group(0) @binding(0) var<storage, read> w_packed: array<u32>;
@group(0) @binding(1) var<storage, read> scales: array<f32>;
@group(0) @binding(2) var<storage, read> biases: array<f32>;
@group(0) @binding(3) var<storage, read_write> w_fp32: array<f32>;
@group(0) @binding(4) var<uniform> params: Params;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let total_words = params.N * (params.K / 8u);
    let idx = gid.x;
    if (idx >= total_words) { return; }
    let num_words = params.K / 8u;
    let row = idx / num_words;
    let w_idx = idx % num_words;
    let word = w_packed[idx];
    let k_base = w_idx * 8u;
    let g = k_base / params.group_size;
    let sc = scales[row * params.num_groups + g];
    let bi = biases[row * params.num_groups + g];
    for (var s: u32 = 0u; s < 8u; s = s + 1u) {
        let code = f32((word >> (4u * s)) & 0xFu);
        w_fp32[row * params.K + k_base + s] = code * sc + bi;
    }
}
"""

_GEMV_WGSL = """
struct Params { N: u32, K: u32, _p0: u32, _p1: u32 };
@group(0) @binding(0) var<storage, read> x_in: array<f32>;
@group(0) @binding(1) var<storage, read> w_fp32: array<f32>;
@group(0) @binding(2) var<storage, read_write> y_out: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;

var<workgroup> ssum: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let row = wid.x;
    if (row >= params.N) { return; }
    let tid = lid.x;
    let base = row * params.K;
    var acc: f32 = 0.0;
    for (var k: u32 = tid; k < params.K; k = k + 256u) {
        acc = acc + x_in[k] * w_fp32[base + k];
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
    if (tid == 0u) { y_out[row] = ssum[0]; }
}
"""


def pack_int4_weights(w_q: np.ndarray) -> np.ndarray:
    arr = np.asarray(w_q)
    if arr.ndim != 2 or not np.issubdtype(arr.dtype, np.integer) or arr.shape[1] % 8 != 0:
        raise ValueError("invalid w_q")
    n, k = arr.shape
    if n == 0 or k == 0:
        return np.empty((n, k // 8), dtype=np.uint32)
    if int(arr.min()) < 0 or int(arr.max()) > 15:
        raise ValueError("codes out of range")
    reshaped = arr.astype(np.uint32).reshape(n, k // 8, 8)
    packed = np.zeros((n, k // 8), dtype=np.uint32)
    for i in range(8):
        packed |= reshaped[:, :, i] << np.uint32(4 * i)
    return np.ascontiguousarray(packed, dtype=np.uint32)


def quantized_gemv_wgsl(
    x: np.ndarray,
    w_packed: np.ndarray,
    scales: np.ndarray,
    biases: np.ndarray,
    group_size: int = 64,
    *,
    ctx: WGPUContext | None = None,
) -> np.ndarray:
    x_arr = np.ascontiguousarray(np.asarray(x, dtype=np.float32))
    wp_arr = np.ascontiguousarray(np.asarray(w_packed))
    sc_arr = np.ascontiguousarray(np.asarray(scales, dtype=np.float32))
    bi_arr = np.ascontiguousarray(np.asarray(biases, dtype=np.float32))
    gs = int(group_size)
    n, num_words = wp_arr.shape
    k = x_arr.shape[0]
    if n == 0:
        return np.empty((0,), dtype=np.float32)
    if k == 0:
        return np.zeros((n,), dtype=np.float32)
    num_groups = k // gs
    gpu_ctx = ctx if ctx is not None else get_context()
    x_buf = gpu_ctx.upload(x_arr)
    wp_buf = gpu_ctx.upload(wp_arr)
    sc_buf = gpu_ctx.upload(sc_arr)
    bi_buf = gpu_ctx.upload(bi_arr)
    w_fp32_buf = gpu_ctx.alloc((n, k), dtype=np.float32)
    y_buf = gpu_ctx.alloc((n,), dtype=np.float32)
    try:
        total_words = n * num_words
        gpu_ctx.dispatch(
            _DEQUANT_WGSL,
            [wp_buf, sc_buf, bi_buf, w_fp32_buf, pack_u32(n, k, gs, num_groups)],
            workgroups=((total_words + 255) // 256, 1, 1),
        )
        gpu_ctx.dispatch(
            _GEMV_WGSL,
            [x_buf, w_fp32_buf, y_buf, pack_u32(n, k)],
            workgroups=(n, 1, 1),
        )
        return y_buf.read()
    finally:
        for b in (x_buf, wp_buf, sc_buf, bi_buf, w_fp32_buf, y_buf):
            b.free()

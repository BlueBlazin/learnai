from __future__ import annotations

import numpy as np

from learnai.kit.wgpukit import WGPUContext, get_context, pack_u32

_QUANTIZED_GEMV_WGSL = """
struct Params {
    N: u32,
    K: u32,
    group_size: u32,
    num_groups: u32,
};

@group(0) @binding(0) var<storage, read> x_in: array<f32>;
@group(0) @binding(1) var<storage, read> w_packed: array<u32>;
@group(0) @binding(2) var<storage, read> scales: array<f32>;
@group(0) @binding(3) var<storage, read> biases: array<f32>;
@group(0) @binding(4) var<storage, read_write> y_out: array<f32>;
@group(0) @binding(5) var<uniform> params: Params;

var<workgroup> ssum: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row: u32 = wid.x;
    let tid: u32 = lid.x;
    let num_words: u32 = params.K / 8u;
    let row_word_base: u32 = row * num_words;
    let row_group_base: u32 = row * params.num_groups;

    var acc: f32 = 0.0;
    if (row < params.N) {
        for (var w_idx: u32 = tid; w_idx < num_words; w_idx = w_idx + 256u) {
            let word: u32 = w_packed[row_word_base + w_idx];
            let k_base: u32 = w_idx * 8u;
            let g: u32 = k_base / params.group_size;
            let sc: f32 = scales[row_group_base + g];
            let bi: f32 = biases[row_group_base + g];

            let c0: f32 = f32(word & 0xFu);
            let c1: f32 = f32((word >> 4u) & 0xFu);
            let c2: f32 = f32((word >> 8u) & 0xFu);
            let c3: f32 = f32((word >> 12u) & 0xFu);
            let c4: f32 = f32((word >> 16u) & 0xFu);
            let c5: f32 = f32((word >> 20u) & 0xFu);
            let c6: f32 = f32((word >> 24u) & 0xFu);
            let c7: f32 = f32((word >> 28u) & 0xFu);

            acc = acc
                + x_in[k_base + 0u] * (c0 * sc + bi)
                + x_in[k_base + 1u] * (c1 * sc + bi)
                + x_in[k_base + 2u] * (c2 * sc + bi)
                + x_in[k_base + 3u] * (c3 * sc + bi)
                + x_in[k_base + 4u] * (c4 * sc + bi)
                + x_in[k_base + 5u] * (c5 * sc + bi)
                + x_in[k_base + 6u] * (c6 * sc + bi)
                + x_in[k_base + 7u] * (c7 * sc + bi);
        }
    }

    ssum[tid] = acc;
    workgroupBarrier();

    var s: u32 = 128u;
    loop {
        if (s == 0u) {
            break;
        }
        if (tid < s) {
            ssum[tid] = ssum[tid] + ssum[tid + s];
        }
        workgroupBarrier();
        s = s >> 1u;
    }

    if (row < params.N && tid == 0u) {
        y_out[row] = ssum[0];
    }
}
"""


def pack_int4_weights(w_q: np.ndarray) -> np.ndarray:
    """Pack ``(N, K)`` uint8 4-bit codes (``K % 8 == 0``) into ``(N, K // 8)`` uint32 words."""
    arr = np.asarray(w_q)
    if arr.ndim != 2:
        raise ValueError(f"w_q must be 2-D, got shape {arr.shape}")
    if not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(f"w_q must have an integer dtype, got {arr.dtype}")
    n, k = arr.shape
    if k % 8 != 0:
        raise ValueError(f"K must be a multiple of 8, got K={k}")
    if n == 0 or k == 0:
        return np.empty((n, k // 8), dtype=np.uint32)
    if int(arr.min()) < 0 or int(arr.max()) > 15:
        raise ValueError("w_q codes must lie in [0, 15]")

    reshaped = arr.astype(np.uint32, copy=False).reshape(n, k // 8, 8)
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
    """Compute ``y = x @ dequant(w_packed)^T`` in 1 WGSL dispatch with in-register unpacking."""
    x_arr = np.ascontiguousarray(np.asarray(x, dtype=np.float32))
    wp_arr = np.ascontiguousarray(np.asarray(w_packed))
    sc_arr = np.ascontiguousarray(np.asarray(scales, dtype=np.float32))
    bi_arr = np.ascontiguousarray(np.asarray(biases, dtype=np.float32))
    gs = int(group_size)

    if x_arr.ndim != 1:
        raise ValueError(f"x must be 1-D (K,), got shape {x_arr.shape}")
    if wp_arr.ndim != 2:
        raise ValueError(f"w_packed must be 2-D (N, K // 8), got shape {wp_arr.shape}")
    if wp_arr.dtype != np.uint32:
        raise ValueError(f"w_packed must have dtype uint32, got {wp_arr.dtype}")
    if gs <= 0 or gs % 8 != 0:
        raise ValueError(f"group_size must be a positive multiple of 8, got {gs}")

    k = x_arr.shape[0]
    n, num_words = wp_arr.shape
    if k % 8 != 0 or num_words * 8 != k:
        raise ValueError(f"w_packed shape {wp_arr.shape} is incompatible with K={k}")
    if k % gs != 0:
        raise ValueError(f"K={k} must be a multiple of group_size={gs}")
    num_groups = k // gs
    if sc_arr.shape != (n, num_groups):
        raise ValueError(f"scales shape {sc_arr.shape} must be {(n, num_groups)}")
    if bi_arr.shape != (n, num_groups):
        raise ValueError(f"biases shape {bi_arr.shape} must be {(n, num_groups)}")

    if n == 0:
        return np.empty((0,), dtype=np.float32)
    if k == 0:
        return np.zeros((n,), dtype=np.float32)

    gpu_ctx = ctx if ctx is not None else get_context()
    (y_out,) = gpu_ctx.run_kernel(
        _QUANTIZED_GEMV_WGSL,
        inputs=[x_arr, wp_arr, sc_arr, bi_arr],
        output_specs=[((n,), np.float32)],
        workgroups=(n, 1, 1),
        uniforms=pack_u32(n, k, gs, num_groups),
    )
    return y_out

from __future__ import annotations

import numpy as np

from learnai.kit.wgpukit import WGPUContext, get_context, pack_u32

_BLOCK_SIZE = 256
_ELEMS_PER_THREAD = 4

_VEC4_FUSED_WGSL = """
struct Params {
    n: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> bias: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
@group(0) @binding(4) var<uniform> params: Params;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let base = gid.x * 4u;
    if (base + 3u < params.n) {
        let av = vec4<f32>(a[base], a[base + 1u], a[base + 2u], a[base + 3u]);
        let xv = vec4<f32>(x[base], x[base + 1u], x[base + 2u], x[base + 3u]);
        let bv = vec4<f32>(bias[base], bias[base + 1u], bias[base + 2u], bias[base + 3u]);
        let yv = max(fma(av, xv, bv), vec4<f32>(0.0));
        out[base] = yv.x;
        out[base + 1u] = yv.y;
        out[base + 2u] = yv.z;
        out[base + 3u] = yv.w;
    } else {
        var k = base;
        while (k < params.n) {
            out[k] = max(fma(a[k], x[k], bias[k]), 0.0);
            k = k + 1u;
        }
    }
}
"""


def coarsened_grid(
    n: int,
    block_size: int = 256,
    elems_per_thread: int = 4,
) -> int:
    """Compute the number of workgroups needed when each thread processes elems_per_thread items."""
    if n < 0:
        raise ValueError(f"n must be non-negative, got {n}")
    if block_size < 1:
        raise ValueError(f"block_size must be >= 1, got {block_size}")
    if elems_per_thread < 1:
        raise ValueError(f"elems_per_thread must be >= 1, got {elems_per_thread}")
    if n == 0:
        return 0
    span = block_size * elems_per_thread
    return (n + span - 1) // span


def fused_axpy_bias_relu_vec4(
    a: np.ndarray,
    x: np.ndarray,
    bias: np.ndarray,
    *,
    ctx: WGPUContext | None = None,
) -> np.ndarray:
    """Compute relu(a * x + bias) on GPU in 1 dispatch with vec4 register tiling and tail handling."""
    a_arr = np.ascontiguousarray(np.asarray(a, dtype=np.float32))
    x_arr = np.ascontiguousarray(np.asarray(x, dtype=np.float32))
    b_arr = np.ascontiguousarray(np.asarray(bias, dtype=np.float32))
    if a_arr.ndim != 1 or x_arr.ndim != 1 or b_arr.ndim != 1:
        raise ValueError(
            f"a, x, and bias must be 1-D arrays, got shapes {a_arr.shape}, {x_arr.shape}, {b_arr.shape}"
        )
    if not (a_arr.shape == x_arr.shape == b_arr.shape):
        raise ValueError(
            f"a, x, and bias must have matching shapes, got {a_arr.shape}, {x_arr.shape}, {b_arr.shape}"
        )

    n = int(a_arr.shape[0])
    if n == 0:
        return np.empty((0,), dtype=np.float32)

    wg = coarsened_grid(n, _BLOCK_SIZE, _ELEMS_PER_THREAD)
    gpu_ctx = ctx if ctx is not None else get_context()
    (out,) = gpu_ctx.run_kernel(
        _VEC4_FUSED_WGSL,
        inputs=[a_arr, x_arr, b_arr],
        output_specs=[((n,), np.float32)],
        workgroups=(wg, 1, 1),
        uniforms=pack_u32(n),
    )
    return out

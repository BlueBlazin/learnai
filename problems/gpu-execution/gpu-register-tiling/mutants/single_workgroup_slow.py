# BUG: launches only 1 workgroup of 16 threads in a scalar loop over all N elements, failing the 3.0x GPU speed limit.
from __future__ import annotations

import numpy as np

from learnai.kit.wgpukit import WGPUContext, get_context, pack_u32

_SINGLE_WG_SLOW_WGSL = """
struct Params { n: u32, _p0: u32, _p1: u32, _p2: u32 };
@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> bias: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
@group(0) @binding(4) var<uniform> params: Params;
@compute @workgroup_size(16, 1, 1)
fn main(@builtin(local_invocation_id) lid_v: vec3<u32>) {
    var i = lid_v.x;
    while (i < params.n) {
        out[i] = max(fma(a[i], x[i], bias[i]), 0.0);
        i = i + 16u;
    }
}
"""


def coarsened_grid(n: int, block_size: int = 256, elems_per_thread: int = 4) -> int:
    if n < 0 or block_size < 1 or elems_per_thread < 1:
        raise ValueError("invalid arguments")
    if n == 0:
        return 0
    span = block_size * elems_per_thread
    return (n + span - 1) // span


def fused_axpy_bias_relu_vec4(
    a: np.ndarray, x: np.ndarray, bias: np.ndarray, *, ctx: WGPUContext | None = None
) -> np.ndarray:
    a_arr = np.ascontiguousarray(np.asarray(a, dtype=np.float32))
    x_arr = np.ascontiguousarray(np.asarray(x, dtype=np.float32))
    b_arr = np.ascontiguousarray(np.asarray(bias, dtype=np.float32))
    if a_arr.ndim != 1 or x_arr.ndim != 1 or b_arr.ndim != 1 or not (a_arr.shape == x_arr.shape == b_arr.shape):
        raise ValueError("invalid shapes")
    n = int(a_arr.shape[0])
    if n == 0:
        return np.empty((0,), dtype=np.float32)
    gpu_ctx = ctx if ctx is not None else get_context()
    (out,) = gpu_ctx.run_kernel(
        _SINGLE_WG_SLOW_WGSL, [a_arr, x_arr, b_arr], [((n,), np.float32)], (1, 1, 1), pack_u32(n)
    )
    return out

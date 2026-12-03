# BUG: splits multiply, bias add, and ReLU into 3 separate GPU dispatches instead of fusing into 1 dispatch.
from __future__ import annotations

import numpy as np

from learnai.kit.wgpukit import WGPUContext, get_context, pack_u32

_MUL_WGSL = """
struct Params { n: u32, _p0: u32, _p1: u32, _p2: u32 };
@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;
@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x < params.n) { out[gid.x] = a[gid.x] * x[gid.x]; }
}
"""

_ADD_WGSL = """
struct Params { n: u32, _p0: u32, _p1: u32, _p2: u32 };
@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> b: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;
@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x < params.n) { out[gid.x] = a[gid.x] + b[gid.x]; }
}
"""

_RELU_WGSL = """
struct Params { n: u32, _p0: u32, _p1: u32, _p2: u32 };
@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read_write> out: array<f32>;
@group(0) @binding(2) var<uniform> params: Params;
@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x < params.n) { out[gid.x] = max(a[gid.x], 0.0); }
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
    wg = (n + 255) // 256
    gpu_ctx = ctx if ctx is not None else get_context()
    ab = gpu_ctx.upload(a_arr)
    xb = gpu_ctx.upload(x_arr)
    bb = gpu_ctx.upload(b_arr)
    t1 = gpu_ctx.alloc((n,), dtype=np.float32)
    t2 = gpu_ctx.alloc((n,), dtype=np.float32)
    ob = gpu_ctx.alloc((n,), dtype=np.float32)
    try:
        u = pack_u32(n)
        gpu_ctx.dispatch(_MUL_WGSL, [ab, xb, t1, u], (wg, 1, 1))
        gpu_ctx.dispatch(_ADD_WGSL, [t1, bb, t2, u], (wg, 1, 1))
        gpu_ctx.dispatch(_RELU_WGSL, [t2, ob, u], (wg, 1, 1))
        return ob.read()
    finally:
        for buf in (ob, t2, t1, bb, xb, ab):
            buf.free()

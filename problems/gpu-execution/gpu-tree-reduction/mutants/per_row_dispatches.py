# BUG: dispatches one separate GPU kernel per row instead of reducing all rows in a single dispatch.
from __future__ import annotations

import numpy as np

from learnai.kit.wgpukit import WGPUContext, get_context, pack_u32

_PER_ROW_WGSL = """
struct Params { row: u32, n_cols: u32, _pad0: u32, _pad1: u32 };
@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> out: array<f32>;
@group(0) @binding(2) var<uniform> params: Params;
var<workgroup> sdata: array<f32, 256>;
@compute @workgroup_size(256, 1, 1)
fn main(@builtin(local_invocation_id) lid_v: vec3<u32>) {
    let lid = lid_v.x;
    var acc: f32 = 0.0;
    let base = params.row * params.n_cols;
    var idx = lid;
    while (idx < params.n_cols) { acc = acc + src[base + idx]; idx = idx + 256u; }
    sdata[lid] = acc;
    workgroupBarrier();
    var s: u32 = 128u;
    while (s > 0u) {
        if (lid < s) { sdata[lid] = sdata[lid] + sdata[lid + s]; }
        workgroupBarrier();
        s = s >> 1u;
    }
    if (lid == 0u) { out[params.row] = sdata[0]; }
}
"""


def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def reduction_step_accesses(block_size: int, stride: int) -> tuple[list[int], list[int], list[bool]]:
    if block_size < 2 or not _is_power_of_two(block_size):
        raise ValueError("invalid block_size")
    if stride < 1 or stride > block_size // 2 or not _is_power_of_two(stride):
        raise ValueError("invalid stride")
    return (
        [t if t < stride else 0 for t in range(block_size)],
        [t + stride if t < stride else 0 for t in range(block_size)],
        [t < stride for t in range(block_size)],
    )


def block_reduce_sum(x: np.ndarray, *, ctx: WGPUContext | None = None) -> np.ndarray:
    arr = np.ascontiguousarray(np.asarray(x, dtype=np.float32))
    if arr.ndim != 2:
        raise ValueError("x must be 2-D")
    n_rows, n_cols = arr.shape
    if n_rows == 0:
        return np.empty((0,), dtype=np.float32)
    if n_cols == 0:
        return np.zeros((n_rows,), dtype=np.float32)
    gpu_ctx = ctx if ctx is not None else get_context()
    b_src = gpu_ctx.upload(arr)
    b_out = gpu_ctx.alloc((n_rows,), np.float32)
    try:
        for r in range(n_rows):
            gpu_ctx.dispatch(_PER_ROW_WGSL, [b_src, b_out, pack_u32(r, n_cols)], (1, 1, 1))
        return b_out.read()
    finally:
        b_src.free()
        b_out.free()

# BUG: reduction_step_accesses uses interleaved strided addressing (idx = 2 * step * tid), causing multi-way shared-memory bank conflicts.
from __future__ import annotations

import numpy as np

from learnai.kit.wgpukit import WGPUContext, get_context, pack_u32

_REDUCE_WGSL = """
struct Params { n_rows: u32, n_cols: u32, _pad0: u32, _pad1: u32 };
@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> out: array<f32>;
@group(0) @binding(2) var<uniform> params: Params;
var<workgroup> sdata: array<f32, 256>;
@compute @workgroup_size(256, 1, 1)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid_v: vec3<u32>) {
    let row = wid.x;
    let lid = lid_v.x;
    var acc: f32 = 0.0;
    if (row < params.n_rows) {
        let base = row * params.n_cols;
        var idx = lid;
        while (idx < params.n_cols) { acc = acc + src[base + idx]; idx = idx + 256u; }
    }
    sdata[lid] = acc;
    workgroupBarrier();
    var s: u32 = 128u;
    while (s > 0u) {
        if (lid < s) { sdata[lid] = sdata[lid] + sdata[lid + s]; }
        workgroupBarrier();
        s = s >> 1u;
    }
    if (lid == 0u && row < params.n_rows) { out[row] = sdata[0]; }
}
"""


def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def reduction_step_accesses(block_size: int, stride: int) -> tuple[list[int], list[int], list[bool]]:
    if block_size < 2 or not _is_power_of_two(block_size):
        raise ValueError("invalid block_size")
    if stride < 1 or stride > block_size // 2 or not _is_power_of_two(stride):
        raise ValueError("invalid stride")
    step = block_size // (2 * stride)
    left, right, active = [], [], []
    for tid in range(block_size):
        idx = 2 * step * tid
        if idx < block_size:
            left.append(idx)
            right.append(idx + step)
            active.append(True)
        else:
            left.append(0)
            right.append(0)
            active.append(False)
    return left, right, active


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
    (out,) = gpu_ctx.run_kernel(
        _REDUCE_WGSL, [arr], [((n_rows,), np.float32)], (n_rows, 1, 1), pack_u32(n_rows, n_cols)
    )
    return out

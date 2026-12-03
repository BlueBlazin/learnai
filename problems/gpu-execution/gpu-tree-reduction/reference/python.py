from __future__ import annotations

import numpy as np

from learnai.kit.wgpukit import WGPUContext, get_context, pack_u32

_WG_SIZE = 256

_REDUCE_WGSL = """
struct Params {
    n_rows: u32,
    n_cols: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> out: array<f32>;
@group(0) @binding(2) var<uniform> params: Params;

var<workgroup> sdata: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let row = wid.x;
    let lid = lid_v.x;

    // First-add-on-load (and strided loop for rows longer than 512) in registers.
    var acc: f32 = 0.0;
    if (row < params.n_rows) {
        let base = row * params.n_cols;
        var idx = lid;
        while (idx < params.n_cols) {
            acc = acc + src[base + idx];
            idx = idx + 256u;
        }
    }
    sdata[lid] = acc;
    workgroupBarrier();

    // Sequential addressing: conflict-free shared reads, zero divergence while s >= 32.
    var s: u32 = 128u;
    while (s > 0u) {
        if (lid < s) {
            sdata[lid] = sdata[lid] + sdata[lid + s];
        }
        workgroupBarrier();
        s = s >> 1u;
    }

    if (lid == 0u && row < params.n_rows) {
        out[row] = sdata[0];
    }
}
"""


def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def reduction_step_accesses(
    block_size: int,
    stride: int,
) -> tuple[list[int], list[int], list[bool]]:
    """Return shared-memory word indices and active mask for one sequential reduction step."""
    if block_size < 2 or not _is_power_of_two(block_size):
        raise ValueError(f"block_size must be a power of two >= 2, got {block_size}")
    if stride < 1 or stride > block_size // 2 or not _is_power_of_two(stride):
        raise ValueError(
            f"stride must be a power of two in [1, {block_size // 2}], got {stride}"
        )

    left_words: list[int] = []
    right_words: list[int] = []
    active_mask: list[bool] = []
    for tid in range(block_size):
        if tid < stride:
            left_words.append(tid)
            right_words.append(tid + stride)
            active_mask.append(True)
        else:
            left_words.append(0)
            right_words.append(0)
            active_mask.append(False)
    return left_words, right_words, active_mask


def block_reduce_sum(
    x: np.ndarray,
    *,
    ctx: WGPUContext | None = None,
) -> np.ndarray:
    """Sum each row of a 2-D float32 array on GPU via sequential workgroup tree reduction."""
    arr = np.ascontiguousarray(np.asarray(x, dtype=np.float32))
    if arr.ndim != 2:
        raise ValueError(f"x must be 2-D, got shape {arr.shape}")
    n_rows, n_cols = arr.shape
    if n_rows == 0:
        return np.empty((0,), dtype=np.float32)
    if n_cols == 0:
        return np.zeros((n_rows,), dtype=np.float32)

    gpu_ctx = ctx if ctx is not None else get_context()
    (out,) = gpu_ctx.run_kernel(
        _REDUCE_WGSL,
        inputs=[arr],
        output_specs=[((n_rows,), np.float32)],
        workgroups=(n_rows, 1, 1),
        uniforms=pack_u32(n_rows, n_cols),
    )
    return out

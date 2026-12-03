from __future__ import annotations

import numpy as np

from learnai.kit.wgpukit import WGPUBuffer, WGPUContext, get_context, pack_u32

_BLOCK_ELEMS = 512

_BLELLOCH_SCAN_WGSL = """
struct ScanParams {
    n: u32,
    inclusive: u32,
    write_sums: u32,
    _pad0: u32,
};

@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> out: array<f32>;
@group(0) @binding(2) var<storage, read_write> block_sums: array<f32>;
@group(0) @binding(3) var<uniform> params: ScanParams;

// 512 elements + 16 padding slots (max index 511 + (511 >> 5) = 526 < 528).
var<workgroup> temp: array<f32, 528>;

fn cfo(idx: u32) -> u32 {
    return idx + (idx >> 5u);
}

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let lid = lid_v.x;
    let block_start = wid.x * 512u;
    let ai = lid;
    let bi = lid + 256u;
    let g_ai = block_start + ai;
    let g_bi = block_start + bi;

    var val_a: f32 = 0.0;
    var val_b: f32 = 0.0;
    if (g_ai < params.n) {
        val_a = src[g_ai];
    }
    if (g_bi < params.n) {
        val_b = src[g_bi];
    }
    temp[cfo(ai)] = val_a;
    temp[cfo(bi)] = val_b;

    // Up-sweep (reduce) phase.
    var offset: u32 = 1u;
    var d: u32 = 256u;
    while (d > 0u) {
        workgroupBarrier();
        if (lid < d) {
            let idx_a = offset * (2u * lid + 1u) - 1u;
            let idx_b = offset * (2u * lid + 2u) - 1u;
            temp[cfo(idx_b)] = temp[cfo(idx_b)] + temp[cfo(idx_a)];
        }
        offset = offset << 1u;
        d = d >> 1u;
    }

    // Save block total and clear the root before down-sweep.
    workgroupBarrier();
    if (lid == 0u) {
        if (params.write_sums != 0u) {
            block_sums[wid.x] = temp[cfo(511u)];
        }
        temp[cfo(511u)] = 0.0;
    }

    // Down-sweep phase.
    d = 1u;
    while (d < 512u) {
        offset = offset >> 1u;
        workgroupBarrier();
        if (lid < d) {
            let idx_a = offset * (2u * lid + 1u) - 1u;
            let idx_b = offset * (2u * lid + 2u) - 1u;
            let ca = cfo(idx_a);
            let cb = cfo(idx_b);
            let t = temp[ca];
            temp[ca] = temp[cb];
            temp[cb] = temp[cb] + t;
        }
        d = d << 1u;
    }
    workgroupBarrier();

    if (g_ai < params.n) {
        let base_a = temp[cfo(ai)];
        out[g_ai] = select(base_a, base_a + val_a, params.inclusive != 0u);
    }
    if (g_bi < params.n) {
        let base_b = temp[cfo(bi)];
        out[g_bi] = select(base_b, base_b + val_b, params.inclusive != 0u);
    }
}
"""

_ADD_OFFSETS_WGSL = """
struct AddParams {
    n: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<storage, read_write> data: array<f32>;
@group(0) @binding(1) var<storage, read> block_offsets: array<f32>;
@group(0) @binding(2) var<uniform> params: AddParams;

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let off = block_offsets[wid.x];
    let base = wid.x * 512u;
    let i0 = base + lid_v.x;
    let i1 = i0 + 256u;
    if (i0 < params.n) {
        data[i0] = data[i0] + off;
    }
    if (i1 < params.n) {
        data[i1] = data[i1] + off;
    }
}
"""


def conflict_free_index(idx: int) -> int:
    """Return the bank-conflict-free shared-memory word index for 32 banks."""
    if idx < 0:
        raise ValueError(f"idx must be non-negative, got {idx}")
    return idx + (idx >> 5)


def _scan_gpu_buffer(
    gpu_ctx: WGPUContext,
    src_buf: WGPUBuffer,
    n: int,
    *,
    inclusive: bool,
) -> WGPUBuffer:
    num_blocks = (n + _BLOCK_ELEMS - 1) // _BLOCK_ELEMS
    out_buf = gpu_ctx.alloc((n,), dtype=np.float32)
    sums_buf = gpu_ctx.alloc((num_blocks,), dtype=np.float32)
    try:
        gpu_ctx.dispatch(
            _BLELLOCH_SCAN_WGSL,
            [
                src_buf,
                out_buf,
                sums_buf,
                pack_u32(n, 1 if inclusive else 0, 1 if num_blocks > 1 else 0),
            ],
            workgroups=(num_blocks, 1, 1),
        )
        if num_blocks > 1:
            offsets_buf = _scan_gpu_buffer(gpu_ctx, sums_buf, num_blocks, inclusive=False)
            try:
                gpu_ctx.dispatch(
                    _ADD_OFFSETS_WGSL,
                    [out_buf, offsets_buf, pack_u32(n)],
                    workgroups=(num_blocks, 1, 1),
                )
            finally:
                offsets_buf.free()
    except Exception:
        out_buf.free()
        raise
    finally:
        sums_buf.free()
    return out_buf


def _run_scan(
    x: np.ndarray,
    *,
    inclusive: bool,
    ctx: WGPUContext | None = None,
) -> np.ndarray:
    arr = np.ascontiguousarray(np.asarray(x, dtype=np.float32))
    if arr.ndim != 1:
        raise ValueError(f"x must be 1-D, got shape {arr.shape}")
    n = int(arr.shape[0])
    if n == 0:
        return np.empty((0,), dtype=np.float32)

    gpu_ctx = ctx if ctx is not None else get_context()
    src_buf = gpu_ctx.upload(arr)
    out_buf: WGPUBuffer | None = None
    try:
        out_buf = _scan_gpu_buffer(gpu_ctx, src_buf, n, inclusive=inclusive)
        return out_buf.read()
    finally:
        if out_buf is not None:
            out_buf.free()
        src_buf.free()


def exclusive_scan_wgsl(
    x: np.ndarray,
    *,
    ctx: WGPUContext | None = None,
) -> np.ndarray:
    """Compute the exclusive prefix sum of a 1-D float32 array on GPU via Blelloch scan."""
    return _run_scan(x, inclusive=False, ctx=ctx)


def inclusive_scan_wgsl(
    x: np.ndarray,
    *,
    ctx: WGPUContext | None = None,
) -> np.ndarray:
    """Compute the inclusive prefix sum of a 1-D float32 array on GPU via Blelloch scan."""
    return _run_scan(x, inclusive=True, ctx=ctx)

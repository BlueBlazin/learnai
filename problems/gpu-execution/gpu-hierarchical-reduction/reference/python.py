from __future__ import annotations

import numpy as np

from learnai.kit.wgpukit import WGPUBuffer, WGPUContext, get_context, pack_u32

_BLOCK_SIZE = 256
_ELEMS_PER_THREAD = 2

_PASS1_REDUCE_WGSL = """
struct Params {
    n: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> partials: array<f32>;
@group(0) @binding(2) var<uniform> params: Params;

var<workgroup> sdata: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let lid = lid_v.x;
    let base = wid.x * 512u;
    let i0 = base + lid;
    let i1 = i0 + 256u;

    var acc: f32 = 0.0;
    if (i0 < params.n) {
        acc = acc + src[i0];
    }
    if (i1 < params.n) {
        acc = acc + src[i1];
    }
    sdata[lid] = acc;
    workgroupBarrier();

    var s: u32 = 128u;
    while (s > 0u) {
        if (lid < s) {
            sdata[lid] = sdata[lid] + sdata[lid + s];
        }
        workgroupBarrier();
        s = s >> 1u;
    }

    if (lid == 0u) {
        partials[wid.x] = sdata[0];
    }
}
"""

_PASS2_REDUCE_WGSL = """
struct Params {
    n: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<storage, read> partials: array<f32>;
@group(0) @binding(1) var<storage, read_write> out: array<f32>;
@group(0) @binding(2) var<uniform> params: Params;

var<workgroup> sdata: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(local_invocation_id) lid_v: vec3<u32>) {
    let lid = lid_v.x;
    var acc: f32 = 0.0;
    var idx = lid;
    while (idx < params.n) {
        acc = acc + partials[idx];
        idx = idx + 256u;
    }
    sdata[lid] = acc;
    workgroupBarrier();

    var s: u32 = 128u;
    while (s > 0u) {
        if (lid < s) {
            sdata[lid] = sdata[lid] + sdata[lid + s];
        }
        workgroupBarrier();
        s = s >> 1u;
    }

    if (lid == 0u) {
        out[0] = sdata[0];
    }
}
"""

_PRIVATIZED_ATOMIC_I32_WGSL = """
struct Params {
    n: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<storage, read> src: array<i32>;
@group(0) @binding(1) var<storage, read_write> out_sum: array<atomic<i32>>;
@group(0) @binding(2) var<storage, read_write> atomic_count: array<atomic<u32>>;
@group(0) @binding(3) var<uniform> params: Params;

var<workgroup> sdata: array<i32, 256>;

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let lid = lid_v.x;
    let base = wid.x * 512u;
    let i0 = base + lid;
    let i1 = i0 + 256u;

    var acc: i32 = 0;
    if (i0 < params.n) {
        acc = acc + src[i0];
    }
    if (i1 < params.n) {
        acc = acc + src[i1];
    }
    sdata[lid] = acc;
    workgroupBarrier();

    var s: u32 = 128u;
    while (s > 0u) {
        if (lid < s) {
            sdata[lid] = sdata[lid] + sdata[lid + s];
        }
        workgroupBarrier();
        s = s >> 1u;
    }

    if (lid == 0u) {
        atomicAdd(&out_sum[0], sdata[0]);
        atomicAdd(&atomic_count[0], 1u);
    }
}
"""


def two_pass_workgroups(
    n: int,
    block_size: int = 256,
    elems_per_thread: int = 2,
) -> tuple[int, int]:
    """Compute (pass1_workgroups, pass2_workgroups) for a two-pass GPU reduction."""
    if n < 0:
        raise ValueError(f"n must be non-negative, got {n}")
    if block_size < 1:
        raise ValueError(f"block_size must be >= 1, got {block_size}")
    if elems_per_thread < 1:
        raise ValueError(f"elems_per_thread must be >= 1, got {elems_per_thread}")
    if n == 0:
        return (0, 0)
    span = block_size * elems_per_thread
    pass1 = (n + span - 1) // span
    pass2 = 0 if pass1 <= 1 else 1
    return (pass1, pass2)


def two_pass_reduce_sum(
    x: np.ndarray,
    *,
    ctx: WGPUContext | None = None,
) -> float:
    """Sum a 1-D float32 array on GPU in at most 2 dispatches and 1 scalar readback."""
    arr = np.ascontiguousarray(np.asarray(x, dtype=np.float32))
    if arr.ndim != 1:
        raise ValueError(f"x must be 1-D, got shape {arr.shape}")
    n = int(arr.shape[0])
    if n == 0:
        return 0.0

    pass1, pass2 = two_pass_workgroups(n, _BLOCK_SIZE, _ELEMS_PER_THREAD)
    gpu_ctx = ctx if ctx is not None else get_context()

    src_buf = gpu_ctx.upload(arr)
    partials_buf = gpu_ctx.alloc((pass1,), dtype=np.float32)
    out_buf: WGPUBuffer | None = None
    try:
        gpu_ctx.dispatch(
            _PASS1_REDUCE_WGSL,
            [src_buf, partials_buf, pack_u32(n)],
            workgroups=(pass1, 1, 1),
        )
        if pass2 == 0:
            return float(partials_buf.read()[0])

        out_buf = gpu_ctx.alloc((1,), dtype=np.float32)
        gpu_ctx.dispatch(
            _PASS2_REDUCE_WGSL,
            [partials_buf, out_buf, pack_u32(pass1)],
            workgroups=(1, 1, 1),
        )
        return float(out_buf.read()[0])
    finally:
        if out_buf is not None:
            out_buf.free()
        partials_buf.free()
        src_buf.free()


def privatized_atomic_sum_i32(
    x: np.ndarray,
    *,
    ctx: WGPUContext | None = None,
    counter: WGPUBuffer | None = None,
) -> int:
    """Sum a 1-D int32 array on GPU in 1 dispatch via workgroup-privatized atomicAdd."""
    arr = np.ascontiguousarray(np.asarray(x, dtype=np.int32))
    if arr.ndim != 1:
        raise ValueError(f"x must be 1-D, got shape {arr.shape}")
    n = int(arr.shape[0])
    if n == 0:
        return 0

    pass1, _ = two_pass_workgroups(n, _BLOCK_SIZE, _ELEMS_PER_THREAD)
    gpu_ctx = ctx if ctx is not None else get_context()

    src_buf = gpu_ctx.upload(arr)
    out_buf = gpu_ctx.alloc((1,), dtype=np.int32)
    own_counter = counter is None
    cnt_buf = gpu_ctx.alloc((1,), dtype=np.uint32) if own_counter else counter
    assert cnt_buf is not None
    try:
        gpu_ctx.dispatch(
            _PRIVATIZED_ATOMIC_I32_WGSL,
            [src_buf, out_buf, cnt_buf, pack_u32(n)],
            workgroups=(pass1, 1, 1),
        )
        return int(out_buf.read()[0])
    finally:
        if own_counter:
            cnt_buf.free()
        out_buf.free()
        src_buf.free()

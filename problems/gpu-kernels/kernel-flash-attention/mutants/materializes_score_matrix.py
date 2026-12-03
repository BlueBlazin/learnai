# BUG: Allocates an O(B*H*S*S) global score buffer and runs separate score/softmax/value GPU dispatches instead of tiled FlashAttention.
from __future__ import annotations

import math

import numpy as np

from learnai.kit.wgpukit import WGPUContext, get_context, pack_struct

_SCORE_SOFTMAX_WGSL = """
struct Params {
    bh_count: u32,
    S: u32,
    D: u32,
    causal: u32,
    scale: f32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
};
@group(0) @binding(0) var<storage, read> Q: array<f32>;
@group(0) @binding(1) var<storage, read> K: array<f32>;
@group(0) @binding(2) var<storage, read_write> P: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;

var<workgroup> dummy: array<f32, 16>;

@compute @workgroup_size(16, 1, 1)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let row = wid.x * 16u + lid.x;
    let bh = wid.y;
    dummy[lid.x] = 0.0;
    workgroupBarrier();
    if (bh >= params.bh_count || row >= params.S) { return; }
    let S = params.S;
    let D = params.D;
    let q_off = bh * S * D + row * D;
    let k_base = bh * S * D;
    let p_off = bh * S * S + row * S;
    let max_c = select(S, row + 1u, params.causal != 0u);
    var m: f32 = -3.402823466e+38;
    for (var c: u32 = 0u; c < max_c; c = c + 1u) {
        var dot: f32 = 0.0;
        for (var d: u32 = 0u; d < D; d = d + 1u) {
            dot = dot + Q[q_off + d] * K[k_base + c * D + d];
        }
        let sc = dot * params.scale;
        P[p_off + c] = sc;
        m = max(m, sc);
    }
    var sum_e: f32 = 0.0;
    for (var c: u32 = 0u; c < max_c; c = c + 1u) {
        let e = exp(P[p_off + c] - m);
        P[p_off + c] = e;
        sum_e = sum_e + e;
    }
    for (var c: u32 = 0u; c < S; c = c + 1u) {
        if (c < max_c) {
            P[p_off + c] = P[p_off + c] / sum_e;
        } else {
            P[p_off + c] = 0.0;
        }
    }
}
"""

_PV_WGSL = """
struct Params {
    bh_count: u32,
    S: u32,
    D: u32,
    _p0: u32,
};
@group(0) @binding(0) var<storage, read> P: array<f32>;
@group(0) @binding(1) var<storage, read> V: array<f32>;
@group(0) @binding(2) var<storage, read_write> Out: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;

@compute @workgroup_size(16, 1, 1)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let row = wid.x * 16u + lid.x;
    let bh = wid.y;
    if (bh >= params.bh_count || row >= params.S) { return; }
    let S = params.S;
    let D = params.D;
    let p_off = bh * S * S + row * S;
    let v_base = bh * S * D;
    let o_off = bh * S * D + row * D;
    for (var d: u32 = 0u; d < D; d = d + 1u) {
        var acc: f32 = 0.0;
        for (var c: u32 = 0u; c < S; c = c + 1u) {
            acc = acc + P[p_off + c] * V[v_base + c * D + d];
        }
        Out[o_off + d] = acc;
    }
}
"""


def flash_kv_tile_count(seq_len: int, br: int = 16, bc: int = 16, causal: bool = True) -> int:
    s, r, c = int(seq_len), int(br), int(bc)
    if s < 0 or r <= 0 or c <= 0:
        raise ValueError("invalid dims")
    if s == 0:
        return 0
    nq = (s + r - 1) // r
    nk = (s + c - 1) // c
    if not causal:
        return nq * nk
    return sum((min((i + 1) * r, s) - 1) // c + 1 for i in range(nq))


def flash_attention_wgsl(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    *,
    causal: bool = False,
    scale: float | None = None,
    ctx: WGPUContext | None = None,
) -> np.ndarray:
    q_arr = np.ascontiguousarray(np.asarray(q, dtype=np.float32))
    k_arr = np.ascontiguousarray(np.asarray(k, dtype=np.float32))
    v_arr = np.ascontiguousarray(np.asarray(v, dtype=np.float32))
    b, h, s, d = q_arr.shape
    if b == 0 or h == 0 or s == 0 or d == 0:
        return np.empty((b, h, s, d), dtype=np.float32)
    sc = float(scale) if scale is not None else 1.0 / math.sqrt(d)
    bh = b * h
    n_q_tiles = (s + 15) // 16
    gpu_ctx = ctx if ctx is not None else get_context()
    q_buf = gpu_ctx.upload(q_arr)
    k_buf = gpu_ctx.upload(k_arr)
    v_buf = gpu_ctx.upload(v_arr)
    p_buf = gpu_ctx.alloc((b, h, s, s), dtype=np.float32)
    o_buf = gpu_ctx.alloc((b, h, s, d), dtype=np.float32)
    try:
        gpu_ctx.dispatch(
            _SCORE_SOFTMAX_WGSL,
            [q_buf, k_buf, p_buf, pack_struct("IIIIfIII", bh, s, d, 1 if causal else 0, sc, 0, 0, 0)],
            workgroups=(n_q_tiles, bh, 1),
        )
        gpu_ctx.dispatch(
            _PV_WGSL,
            [p_buf, v_buf, o_buf, pack_struct("IIII", bh, s, d, 0)],
            workgroups=(n_q_tiles, bh, 1),
        )
        return o_buf.read()
    finally:
        for buf in (q_buf, k_buf, v_buf, p_buf, o_buf):
            buf.free()

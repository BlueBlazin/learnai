from __future__ import annotations

import math

import numpy as np

from learnai.kit.wgpukit import WGPUContext, get_context, pack_struct

_FLASH_ATTN_WGSL = """
struct Params {
    bh_count: u32,
    S: u32,
    D: u32,
    causal: u32,
    scale: f32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<storage, read> Q: array<f32>;
@group(0) @binding(1) var<storage, read> K: array<f32>;
@group(0) @binding(2) var<storage, read> V: array<f32>;
@group(0) @binding(3) var<storage, read_write> Out: array<f32>;
@group(0) @binding(4) var<uniform> params: Params;

const BR: u32 = 16u;
const BC: u32 = 16u;
const MAX_D: u32 = 64u;

var<workgroup> sK: array<f32, 1024>;
var<workgroup> sV: array<f32, 1024>;

@compute @workgroup_size(16, 1, 1)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let q_tile = wid.x;
    let bh = wid.y;
    if (bh >= params.bh_count) {
        return;
    }
    let tid = lid.x;
    let S = params.S;
    let D = params.D;
    let bh_off = bh * S * D;
    let q_row = q_tile * BR + tid;

    var q_reg: array<f32, 64>;
    var o_acc: array<f32, 64>;
    for (var d: u32 = 0u; d < D; d = d + 1u) {
        o_acc[d] = 0.0;
        if (q_row < S) {
            q_reg[d] = Q[bh_off + q_row * D + d];
        } else {
            q_reg[d] = 0.0;
        }
    }

    var m_i: f32 = -3.402823466e+38;
    var l_i: f32 = 0.0;

    let total_kv_tiles = (S + BC - 1u) / BC;
    let tile_end = min((q_tile + 1u) * BR, S) - 1u;
    let max_kv_tiles = select(total_kv_tiles, (tile_end / BC) + 1u, params.causal != 0u);

    for (var j: u32 = 0u; j < max_kv_tiles; j = j + 1u) {
        let kv_row = j * BC + tid;
        for (var d: u32 = 0u; d < D; d = d + 1u) {
            if (kv_row < S) {
                sK[tid * MAX_D + d] = K[bh_off + kv_row * D + d];
                sV[tid * MAX_D + d] = V[bh_off + kv_row * D + d];
            } else {
                sK[tid * MAX_D + d] = 0.0;
                sV[tid * MAX_D + d] = 0.0;
            }
        }
        workgroupBarrier();

        if (q_row < S) {
            var scores: array<f32, 16>;
            var valid_mask: array<u32, 16>;
            var tile_max: f32 = -3.402823466e+38;
            var any_valid: bool = false;

            for (var c: u32 = 0u; c < BC; c = c + 1u) {
                let k_col = j * BC + c;
                let ok = (k_col < S) && ((params.causal == 0u) || (k_col <= q_row));
                if (ok) {
                    var dot: f32 = 0.0;
                    for (var d: u32 = 0u; d < D; d = d + 1u) {
                        dot = dot + q_reg[d] * sK[c * MAX_D + d];
                    }
                    let sc = dot * params.scale;
                    scores[c] = sc;
                    valid_mask[c] = 1u;
                    tile_max = max(tile_max, sc);
                    any_valid = true;
                } else {
                    scores[c] = -3.402823466e+38;
                    valid_mask[c] = 0u;
                }
            }

            if (any_valid) {
                let m_new = max(m_i, tile_max);
                let alpha = select(0.0, exp(m_i - m_new), l_i > 0.0);
                l_i = l_i * alpha;
                for (var d: u32 = 0u; d < D; d = d + 1u) {
                    o_acc[d] = o_acc[d] * alpha;
                }
                for (var c: u32 = 0u; c < BC; c = c + 1u) {
                    if (valid_mask[c] == 1u) {
                        let p = exp(scores[c] - m_new);
                        l_i = l_i + p;
                        for (var d: u32 = 0u; d < D; d = d + 1u) {
                            o_acc[d] = o_acc[d] + p * sV[c * MAX_D + d];
                        }
                    }
                }
                m_i = m_new;
            }
        }
        workgroupBarrier();
    }

    if (q_row < S) {
        let inv_l = 1.0 / l_i;
        for (var d: u32 = 0u; d < D; d = d + 1u) {
            Out[bh_off + q_row * D + d] = o_acc[d] * inv_l;
        }
    }
}
"""


def flash_kv_tile_count(
    seq_len: int,
    br: int = 16,
    bc: int = 16,
    causal: bool = True,
) -> int:
    """Return total K/V tile visits across all query blocks for one head."""
    s = int(seq_len)
    r = int(br)
    c = int(bc)
    if s < 0:
        raise ValueError(f"seq_len must be non-negative, got {s}")
    if r <= 0 or c <= 0:
        raise ValueError(f"br and bc must be positive, got br={r}, bc={c}")
    if s == 0:
        return 0
    n_q_tiles = (s + r - 1) // r
    n_kv_tiles = (s + c - 1) // c
    if not causal:
        return n_q_tiles * n_kv_tiles
    total = 0
    for i in range(n_q_tiles):
        i_end = min((i + 1) * r, s) - 1
        total += (i_end // c) + 1
    return total


def flash_attention_wgsl(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    *,
    causal: bool = False,
    scale: float | None = None,
    ctx: WGPUContext | None = None,
) -> np.ndarray:
    """Compute tiled FlashAttention-2 forward on ``(B, H, S, D)`` in 1 WGSL dispatch."""
    q_arr = np.ascontiguousarray(np.asarray(q, dtype=np.float32))
    k_arr = np.ascontiguousarray(np.asarray(k, dtype=np.float32))
    v_arr = np.ascontiguousarray(np.asarray(v, dtype=np.float32))
    if q_arr.ndim != 4 or k_arr.ndim != 4 or v_arr.ndim != 4:
        raise ValueError(f"q, k, v must be 4-D (B, H, S, D), got {q_arr.shape}, {k_arr.shape}, {v_arr.shape}")
    if q_arr.shape != k_arr.shape or q_arr.shape != v_arr.shape:
        raise ValueError(f"q, k, v shapes must match, got {q_arr.shape}, {k_arr.shape}, {v_arr.shape}")
    b, h, s, d = q_arr.shape
    if d > 64:
        raise ValueError(f"head dimension D must be <= 64, got {d}")
    if b == 0 or h == 0 or s == 0 or d == 0:
        return np.empty((b, h, s, d), dtype=np.float32)

    sc = float(scale) if scale is not None else 1.0 / math.sqrt(d)
    n_q_tiles = (s + 15) // 16
    bh_count = b * h
    gpu_ctx = ctx if ctx is not None else get_context()
    (out,) = gpu_ctx.run_kernel(
        _FLASH_ATTN_WGSL,
        inputs=[q_arr, k_arr, v_arr],
        output_specs=[((b, h, s, d), np.float32)],
        workgroups=(n_q_tiles, bh_count, 1),
        uniforms=pack_struct("IIIIfIII", bh_count, s, d, 1 if causal else 0, sc, 0, 0, 0),
    )
    return out

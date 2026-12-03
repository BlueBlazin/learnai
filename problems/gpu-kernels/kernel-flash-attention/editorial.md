## The idea

FlashAttention-2 avoids allocating the $S \times S$ attention score matrix by tiling along the sequence axis and fusing the $Q K^T$ dot products, causal masking, online softmax, and $P V$ accumulation into a single GPU dispatch:

1. **Grid mapping:** Launch `(ceil(S / 16), B * H, 1)` workgroups of `@workgroup_size(16, 1, 1)`. Each workgroup handles a $B_r = 16$ query block for one `(batch, head)` slice; thread `tid` holds its entire query row `q_reg[0..D-1]` and unnormalized output accumulator `o_acc[0..D-1]` in registers.
2. **Cooperative shared-memory streaming:** In each K/V tile iteration `j`, thread `tid` loads row `j * 16 + tid` of `K` and `V` into `sK` and `sV` (`var<workgroup>`, 8 KB total). Two uniform `workgroupBarrier()` calls per iteration synchronize loads before reading and reads before the next tile overwrites `sK`/`sV`.
3. **Causal tile skipping:** For causal attention, the last valid query row in tile `q_tile` is `tile_end = min((q_tile + 1) * 16, S) - 1`. Any K/V tile with `j * 16 > tile_end` is strictly upper-triangular and skipped by bounding the uniform loop at `(tile_end / 16) + 1`. On the diagonal tile, entries with `k_col > q_row` are masked out.
4. **Online rescaling and deferred epilogue divide:** When a new tile raises the running row maximum from `m_i` to `m_new`, rescaling `l_i` and `o_acc` by `alpha = exp(m_i - m_new)` keeps the unnormalized sum exact without dividing per tile. A single divide `o_acc[d] / l_i` runs in the epilogue after all K/V tiles complete.

## Reference solution (Python)

```python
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
    if (bh >= params.bh_count) { return; }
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
```

## Common mistakes

- **Materializing the $S \times S$ score matrix in a global buffer.** Exceeds the 1-dispatch, 4-buffer, and $O(B H S D)$ `peak_bytes` limits on long sequences (`S = 256`).
- **Ignoring the causal mask.** Leaks future tokens into earlier positions whenever `causal=True`.
- **Forgetting to rescale `o_acc` and `l_i` by `exp(m_i - m_new)`.** Works on single-tile sequences (`S <= 16`) or flat scores, but diverges whenever a later K/V tile contains a larger attention logit.
- **Omitting the deferred epilogue divide `o_acc / l_i`.** Leaves outputs scaled by the unnormalized sum of exponentials.
- **Counting upper-triangular blocks in `flash_kv_tile_count(..., causal=True)`.** Misses the ~50% causal work reduction.
- **Running attention in NumPy on CPU.** Fails dispatch, shared-memory shader, and GPU readback verification.

## Complexity

`flash_kv_tile_count` runs in $O(\lceil S / B_r \rceil)$ time. `flash_attention_wgsl` performs $O(B H S^2 D)$ arithmetic (halved for causal attention) using only $O(B H S D)$ global GPU memory and 8 KB of workgroup shared memory.

## In the wild

Tri Dao (2023), *"FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning"*, established the deferred epilogue rescale and query-parallel work partitioning used in PyTorch's `F.scaled_dot_product_attention`, vLLM, and SGLang.

Implement the causal tile-visit counter (`flash_kv_tile_count`) and a single-dispatch WGSL FlashAttention-2 forward kernel (`flash_attention_wgsl`). Streaming key and value tiles through workgroup shared memory with online softmax rescaling computes exact scaled dot-product attention in $O(B H S D)$ GPU memory without ever allocating an $S \times S$ score matrix.

## Specification

```python
import numpy as np
from learnai.kit.wgpukit import WGPUContext

def flash_kv_tile_count(
    seq_len: int,
    br: int = 16,
    bc: int = 16,
    causal: bool = True,
) -> int: ...

def flash_attention_wgsl(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    *,
    causal: bool = False,
    scale: float | None = None,
    ctx: WGPUContext | None = None,
) -> np.ndarray: ...
```

### 1. `flash_kv_tile_count(seq_len, br=16, bc=16, causal=True)`

For a single attention head of sequence length `seq_len` ($S$), partition queries into $T_r = \lceil S / B_r \rceil$ blocks of height `br` ($B_r$) and keys/values into $T_c = \lceil S / B_c \rceil$ blocks of width `bc` ($B_c$). Return the total number of K/V tile visits summed across all query blocks:

- When `causal=False`, every query block visits every K/V block: $T_r \cdot T_c$.
- When `causal=True`, query block $i \in \{0, \dots, T_r - 1\}$ covers rows $[i B_r,\, \min((i + 1) B_r, S) - 1]$. Denote its last valid row by $i_{\text{end}}$. K/V block $j$ starts at column $j_{\text{start}} = j B_c$. Strictly upper-triangular blocks ($j_{\text{start}} > i_{\text{end}}$) contain no valid causal pairs and are skipped, leaving $\lfloor i_{\text{end}} / B_c \rfloor + 1$ K/V tiles for query block $i$.

Validation: raise `ValueError` if `seq_len < 0`, `br <= 0`, or `bc <= 0`. Return `0` when `seq_len == 0`.

### 2. `flash_attention_wgsl(q, k, v, *, causal=False, scale=None, ctx=None)`

Compute scaled dot-product attention on 4-D float32 tensors `q`, `k`, and `v` of identical shape `(B, H, S, D)`, where `B` is batch size, `H` is number of heads, `S` is sequence length, and `D` is head dimension (`D <= 64`). Use `scale = 1 / sqrt(D)` when `scale is None`. Return a C-contiguous float32 array of shape `(B, H, S, D)`:

$$\text{Out} = \text{softmax}\!\left(Q K^T \cdot \text{scale} + M\right) V,$$

where $M_{r, c} = 0$ for all valid entries when `causal=False`, and $M_{r, c} = -\infty$ for $c > r$ when `causal=True`.

Implement FlashAttention-2 Algorithm 1 in **one WGSL compute dispatch**:

- Use tile sizes $B_r = 16$ and $B_c = 16$ with workgroup size `@workgroup_size(16, 1, 1)` (one thread per query row in the tile) and grid `workgroups = (ceil(S / 16), B * H, 1)`.
- Keep each thread's query vector $Q_i$ and unnormalized output accumulator $O_i$ in registers (`array<f32, 64>`), along with running scalar state $(m_i, l_i)$ initialized to `(-3.402823466e+38, 0.0)`.
- Stream $B_c \times D$ tiles of `K` and `V` into `var<workgroup>` shared memory (`sK` and `sV`), synchronizing with two uniform `workgroupBarrier()` calls per K/V tile.
- When `causal=True`, bound the K/V tile loop uniformly at `(tile_end / 16u) + 1u` so strictly upper-triangular blocks are never loaded, and mask `k_col > q_row` on diagonal tiles.
- Update the running state across each K/V tile $j$:
  $$m_{\text{new}} = \max(m_i, \text{rowmax}(S_{ij})), \qquad \alpha = e^{m_i - m_{\text{new}}}, \qquad l_i \leftarrow \alpha \, l_i + \sum_c e^{S_{ij, c} - m_{\text{new}}}, \qquad O_i \leftarrow \alpha \, O_i + \sum_c e^{S_{ij, c} - m_{\text{new}}} V_{j, c}.$$
- **Deferred epilogue divide:** divide $O_i$ by $l_i$ once after the K/V loop finishes and write `Out`.

Validation and edge behavior:

- Raise `ValueError` if any input is not 4-D, if shapes do not match, or if `D > 64`.
- If any dimension is `0`, return an empty float32 array of shape `(B, H, S, D)` with zero GPU dispatches.
- Allocate at most 4 GPU storage buffers (`q`, `k`, `v`, `out`) with peak GPU memory strictly $O(B H S D)$ (`peak_bytes <= 4 * q.nbytes`).

## Mental model

Standard attention materializes the full $(B, H, S, S)$ score matrix in global memory before running softmax and multiplying by $V$. FlashAttention-2 fuses the entire computation into one pass per query block by combining tiled shared-memory streaming with the associative online softmax update.

| implementation | GPU dispatches | storage buffers | peak GPU memory (`B=2, H=4, S=256, D=16`) |
|---|---:|---:|---:|
| Materialized $S \times S$ attention | `3` | `>= 5` | `>= 2.5 MiB` ($O(B H S^2)$) |
| Tiled FlashAttention-2 (`Br=16, Bc=16`) | `1` | `4` | `0.5 MiB` ($O(B H S D)$) |

> [!WARNING]
> WGSL enforces strict static uniformity on `workgroupBarrier()`. Never place `workgroupBarrier()` inside `if (q_row < S)`. Instead, keep every thread in the workgroup executing the `j` loop and both barriers uniformly, and guard only the global loads, score math, and final output store with `q_row < S`.

> [!CHECK Why is `max_kv_tiles = (tile_end / 16u) + 1u` legal as the `for` loop bound around `workgroupBarrier()`?]
> Because `tile_end` depends only on `wid.x` and uniform `S`, which are identical for every thread in the workgroup. The loop trip count is therefore workgroup-uniform, satisfying WGSL's barrier uniformity rules while skipping all strictly upper-triangular K/V blocks.

## Toolkit

- `gpu_ctx = ctx if ctx is not None else get_context()` selects the active `WGPUContext`.
- `pack_struct("IIIIfIII", bh_count, S, D, 1 if causal else 0, sc, 0, 0, 0)` packs a 32-byte (16-byte-aligned) uniform buffer matching `struct Params { bh_count: u32, S: u32, D: u32, causal: u32, scale: f32, _pad0: u32, _pad1: u32, _pad2: u32 };`.
- `gpu_ctx.run_kernel(wgsl, inputs=[q_arr, k_arr, v_arr], output_specs=[((B, H, S, D), np.float32)], workgroups=(n_q_tiles, B * H, 1), uniforms=...)` allocates exactly 4 storage buffers and frees them after reading back `Out`.

## Example

```python
import numpy as np

flash_kv_tile_count(64, br=16, bc=16, causal=True)   # 10 (vs 16 full)
flash_kv_tile_count(17, br=16, bc=16, causal=True)   # 3  (vs 4 full)
flash_kv_tile_count(35, br=16, bc=8, causal=True)    # 11 (vs 15 full)

q = np.array([[[[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]]], dtype=np.float32)
k = np.array([[[[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]]], dtype=np.float32)
v = np.array([[[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]]], dtype=np.float32)

flash_attention_wgsl(q, k, v, causal=True)
# array([[[[1.      , 2.      ],
#          [2.339523, 3.339523],
#          [3.51047 , 4.51047 ]]]], dtype=float32)
```

## Constraints

- `flash_kv_tile_count` is checked exactly on CPU.
- `flash_attention_wgsl` must match `torch.nn.functional.scaled_dot_product_attention` within `rtol = 1e-4` and `atol = 1e-4` across causal and non-causal modes, non-multiple sequence lengths (`S = 17, 35, 48, 64, 128, 256`), head dimensions up to `D = 64`, and custom `scale` values.
- Every non-empty GPU call must use **exactly 1 dispatch**, **1 readback**, **at most 4 storage buffers**, `peak_bytes <= 4 * q.nbytes` (strictly below `B * H * S * S * 4` at `S = 256`), `var<workgroup>`, `workgroupBarrier()`, and workgroup size `> 1`.

## Why this matters

Attention memory scales quadratically with sequence length if the score matrix is written to HBM, making long-context training and prefill impossible on real GPUs. FlashAttention-2 eliminates the $O(S^2)$ allocation completely, halves causal work by skipping upper-triangular blocks, and turns attention from a memory-bound bottleneck into a high-utilization tiled kernel.

Implement the FlashAttention-2 forward pass as a Triton kernel (`flash_attn_fwd_kernel`) with a PyTorch wrapper (`triton_flash_attention`). Each program keeps one `BLOCK_M` by `HEAD_DIM` query tile and its unnormalized output accumulator in registers, streams `BLOCK_N` by `HEAD_DIM` key and value tiles with `tl.dot` and online softmax rescaling, and skips strictly upper-triangular key/value tiles when causal masking is enabled.

## Background

Standard attention materializes the full $S \times S$ score matrix $Q K^\top \cdot \text{scale}$ in GPU global memory, consuming $O(S^2)$ memory and bandwidth. FlashAttention-2 computes the exact same output in $O(S)$ memory by streaming blocks of `K` and `V` against a resident `Q` block while tracking three per-row states: the running maximum $m_i$, the running softmax denominator $l_i$, and the unnormalized output accumulator $O_i$. Dividing $O_i$ by $l_i$ happens once at the end of the loop (the deferred epilogue divide of FlashAttention-2).

In causal attention, query `r` attends only to keys `c <= r`. For a query tile spanning rows `[start_m, start_m + BLOCK_M - 1]`, any key/value tile starting at `start_n >= min(start_m + BLOCK_M, S)` sits strictly above the diagonal. Stopping the loop at `hi = min(start_m + BLOCK_M, S)` avoids loading those upper-triangular `K` and `V` tiles altogether, cutting both FLOPs and global memory reads nearly in half.

## Specification

```python
from learnai.kit import tritonshim as tl


@tl.jit
def flash_attn_fwd_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    o_ptr,
    stride_bh,
    stride_s,
    stride_d,
    seq_len,
    scale,
    CAUSAL: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
): ...


def triton_flash_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    causal: bool = False,
    scale: float | None = None,
    block_m: int = 16,
    block_n: int = 16,
) -> torch.Tensor: ...
```

### `flash_attn_fwd_kernel`

Launch `flash_attn_fwd_kernel` on a 2-D grid `(cdiv(seq_len, BLOCK_M), B * H)`, where `B` is the batch size, `H` is the number of attention heads, `seq_len` is the sequence length `S`, and `HEAD_DIM` is the head dimension `D`. The pointers `q_ptr`, `k_ptr`, `v_ptr`, and `o_ptr` reference `float32` tensors laid out as `(B * H, S, D)` with element strides `stride_bh`, `stride_s`, and `stride_d`.

Program `(pid_m, pid_bh)` with `pid_m = tl.program_id(0)` and `pid_bh = tl.program_id(1)` computes query rows `offs_m = start_m + tl.arange(0, BLOCK_M)` (where `start_m = pid_m * BLOCK_M`) for slice `pid_bh`:

1. Load `Q_i` of shape `(BLOCK_M, HEAD_DIM)` with mask `offs_m[:, None] < seq_len` and `other=0.0`.
2. Initialize `m_i = tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32)`, `l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)`, and `acc = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)`.
3. Set the loop bound `hi = min(start_m + BLOCK_M, seq_len)` if `CAUSAL` is `True`, else `seq_len`.
4. For `start_n` in `range(0, hi, BLOCK_N)`:
   - Form `offs_n = start_n + tl.arange(0, BLOCK_N)` and load `K_j` and `V_j` of shape `(BLOCK_N, HEAD_DIM)` with mask `offs_n[:, None] < seq_len` and `other=0.0`.
   - Compute scaled tile scores $S_{ij} = \text{tl.dot}(Q_i, \text{tl.trans}(K_j)) \cdot \text{scale}$.
   - Build the validity mask `valid = offs_n[None, :] < seq_len`. If `CAUSAL` is `True`, combine with `offs_n[None, :] <= offs_m[:, None]`. Replace invalid entries of `scores` with `float("-inf")`.
   - Update the online softmax state:

$$
m_{\text{new}} = \max(m_i,\; \text{rowmax}(S_{ij})), \qquad \alpha = \exp(m_i - m_{\text{new}})
$$

$$
P_{ij} = \exp(S_{ij} - m_{\text{new}}[:, \text{None}])
$$

$$
l_i \leftarrow \alpha \cdot l_i + \text{rowsum}(P_{ij}), \qquad O_i \leftarrow O_i \cdot \alpha[:, \text{None}] + \text{tl.dot}(P_{ij}, V_j), \qquad m_i \leftarrow m_{\text{new}}
$$

5. After the loop finishes, apply the deferred epilogue divide `out = acc / l_i[:, None]` and store `out` to `o_ptr` with mask `offs_m[:, None] < seq_len`.

### `triton_flash_attention`

`triton_flash_attention(q, k, v, *, causal=False, scale=None, block_m=16, block_n=16)` computes scaled dot-product attention with one launch of `flash_attn_fwd_kernel`.

- If `scale` is `None`, set `scale = 1.0 / math.sqrt(D)`.
- `q`, `k`, and `v` may be non-contiguous views (such as `(B, S, H, D).transpose(1, 2)`). Make contiguous copies if needed and flatten `(B, H)` into `B * H` before launching. Do not modify `q`, `k`, or `v` in place.
- Return a new `float32` tensor of shape `(B, H, S, D)` on the same device as `q`.

## Shapes

| name | shape | dtype |
|---|---|---|
| `q`, `k`, `v` | `(B, H, S, D)` | `float32` |
| return value `o` | `(B, H, S, D)` | `float32` |

## Toolkit

- `tl.trans(k)` transposes a 2-D `(BLOCK_N, HEAD_DIM)` block to `(HEAD_DIM, BLOCK_N)` for `tl.dot(q, tl.trans(k))`.
- `tl.dot(p, v, acc)` multiplies `(BLOCK_M, BLOCK_N)` by `(BLOCK_N, HEAD_DIM)` and adds into `acc`. All three dimensions must be powers of two and at least 16.
- `tl.max(scores, axis=1)` and `tl.sum(p, axis=1)` reduce across columns to a 1-D `(BLOCK_M,)` block.
- `tl.maximum(m_i, m_ij)`, `tl.exp(...)`, and `tl.where(valid, scores, float("-inf"))` operate elementwise.

## Example

Let `B = 1`, `H = 1`, `S = 3`, `D = 16`, `causal = True`, `scale = 1.0`, `block_m = 16`, and `block_n = 16`. Set channel 0 of `Q` to `[1.0, 1.0, 1.0]`, channel 0 of `K` to `[0.0, 1.0, 2.0]`, channel 0 of `V` to `[10.0, 20.0, 30.0]`, channel 1 of `V` to `[1.0, 0.0, 1.0]`, and all other entries to `0.0`.

- Raw score rows are `[0.0, 1.0, 2.0]` for keys `0, 1, 2`, with tail keys `3..15` masked to `-inf`.
- Row 0 attends only to key 0: weights `[1.0]`, output `[10.0, 1.0, 0, ...]`.
- Row 1 attends to keys `0, 1`: weights `[0.268941, 0.731059]`, output `[17.310586, 0.268941, 0, ...]`.
- Row 2 attends to keys `0, 1, 2`: weights `[0.090031, 0.244728, 0.665241]`, output `[25.752104, 0.755272, 0, ...]`.

For `B = 2`, `H = 2`, `S = 64`, `block_m = 16`, `block_n = 16`, causal attention visits `1 + 2 + 3 + 4 = 10` key/value tiles per `(batch, head)` slice (`40` total `K` loads and `40` total `V` loads), compared to `4 * 4 = 16` per slice (`64` total) for full attention.

## Constraints

- $1 \le B \le 4$, $1 \le H \le 4$, $1 \le S \le 128$, and `D`, `block_m`, `block_n` are powers of two with $16 \le \text{dim} \le 64$.
- Tolerance against `torch.nn.functional.scaled_dot_product_attention`: `rtol=1e-4`, `atol=1e-4` (`rtol=1e-3` on high-magnitude score tests).
- **Cost limits:** On `B = 2`, `H = 2`, `S = 64`, `D = 16`, `block_m = 16`, `block_n = 16`, `causal = True`, `tl.TileLoadTracker` must record exactly `40` `K` tile loads, `40` `V` tile loads, and `80` `tl.dot` calls (strictly skipping all 24 upper-triangular tiles).
- **Forbidden calls:** Do not call `F.scaled_dot_product_attention`, `F.softmax`, `torch.softmax`, `torch.matmul`, `torch.mm`, `torch.bmm`, `torch.einsum`, `torch.linalg.matmul`, or `learnai.kit.ops.attention`/`softmax`.
- **CPU and CUDA portability:** Validated locally on CPU via `learnai.kit.tritonshim` and portable to real CUDA Triton on GPU tensors without modifying the kernel.

## Why this matters

FlashAttention-2 is the standard attention kernel in every modern LLM training and serving stack (PyTorch SDPA, vLLM, SGLang, and Triton's fused attention tutorials). Keeping `Q`, `m_i`, `l_i`, and `O_i` in registers eliminates the $O(S^2)$ HBM round trip, and skipping upper-triangular causal blocks delivers roughly a 1.7x to 1.8x speedup on long causal prompts by cutting both Tensor Core work and HBM traffic in half.

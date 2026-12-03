## The idea

FlashAttention-2 parallelizes over `(query_block, batch * head)` so every Triton program owns one `(BLOCK_M, HEAD_DIM)` query tile `Q_i` and never touches another program's output rows. Rather than forming the $S \times S$ attention matrix in HBM, each program loops over `(BLOCK_N, HEAD_DIM)` tiles of `K` and `V` and maintains an exact running softmax in registers.

**Online softmax with deferred epilogue divide.** Suppose after processing previous key/value tiles we hold the running row maximum $m_i$, the running denominator $l_i = \sum_{c \text{ seen}} e^{s_{rc} - m_i}$, and the unnormalized output $O_i = \sum_{c \text{ seen}} e^{s_{rc} - m_i} v_c$. When tile $j$ arrives with scores $S_{ij}$ and row maxima $m_{ij} = \max_c S_{ij}$, the new joint maximum is $m_{\text{new}} = \max(m_i, m_{ij})$. Multiplying both $l_i$ and $O_i$ by $\alpha = \exp(m_i - m_{\text{new}})$ re-bases all earlier terms to $m_{\text{new}}$, allowing us to add $P_{ij} = \exp(S_{ij} - m_{\text{new}})$ and $P_{ij} V_j$ directly via `tl.dot(p, v, acc * alpha[:, None])`. Initializing `m_i = -inf` and `l_i = 0.0` works cleanly on the first iteration because `exp(-inf - m_new) = 0.0`, so `alpha * 0.0 = 0.0` with no special-case branch. Dividing `acc / l_i[:, None]` happens once after the loop, avoiding $O(S / B_N)$ divisions.

**Strict causal tile skipping.** When `CAUSAL` is `True`, row `r` may attend only to keys `c <= r`. For a query tile spanning rows `[start_m, min(start_m + BLOCK_M, seq_len) - 1]`, no valid query can attend to any key index `>= min(start_m + BLOCK_M, seq_len)`. Setting `hi = min(start_m + BLOCK_M, seq_len)` skips every strictly upper-triangular `K`/`V` tile without issuing a single `tl.load` or `tl.dot`. Inside the loop, masking `valid = (offs_n[None, :] < seq_len) & (offs_n[None, :] <= offs_m[:, None])` to `float("-inf")` zeroes out both diagonal upper-triangle entries and out-of-bounds tail keys.

## Reference solution (PyTorch)

```python
import math

import torch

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
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    start_m = pid_m * BLOCK_M
    offs_m = start_m + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)

    bh_off = pid_bh * stride_bh
    q_base = q_ptr + bh_off
    k_base = k_ptr + bh_off
    v_base = v_ptr + bh_off
    o_base = o_ptr + bh_off

    q = tl.load(
        q_base + offs_m[:, None] * stride_s + offs_d[None, :] * stride_d,
        mask=offs_m[:, None] < seq_len,
        other=0.0,
    )

    m_i = tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)

    hi = min(start_m + BLOCK_M, seq_len) if CAUSAL else seq_len
    for start_n in range(0, hi, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        kv_mask = offs_n[:, None] < seq_len
        k = tl.load(
            k_base + offs_n[:, None] * stride_s + offs_d[None, :] * stride_d,
            mask=kv_mask,
            other=0.0,
        )
        v = tl.load(
            v_base + offs_n[:, None] * stride_s + offs_d[None, :] * stride_d,
            mask=kv_mask,
            other=0.0,
        )

        scores = tl.dot(q, tl.trans(k)) * scale
        valid = offs_n[None, :] < seq_len
        if CAUSAL:
            valid = valid & (offs_n[None, :] <= offs_m[:, None])
        scores = tl.where(valid, scores, float("-inf"))

        m_ij = tl.max(scores, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(scores - m_new[:, None])

        l_i = alpha * l_i + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]
        acc = tl.dot(p, v, acc)
        m_i = m_new

    out = acc / l_i[:, None]
    tl.store(
        o_base + offs_m[:, None] * stride_s + offs_d[None, :] * stride_d,
        out,
        mask=offs_m[:, None] < seq_len,
    )


def triton_flash_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    causal: bool = False,
    scale: float | None = None,
    block_m: int = 16,
    block_n: int = 16,
) -> torch.Tensor:
    b, h, seq_len, head_dim = q.shape
    if scale is None:
        scale = 1.0 / math.sqrt(head_dim)
    bh = b * h
    q_c = q.contiguous().reshape(bh, seq_len, head_dim)
    k_c = k.contiguous().reshape(bh, seq_len, head_dim)
    v_c = v.contiguous().reshape(bh, seq_len, head_dim)
    o_c = torch.empty_like(q_c)
    grid = (tl.cdiv(seq_len, block_m), bh)
    flash_attn_fwd_kernel[grid](
        q_c,
        k_c,
        v_c,
        o_c,
        seq_len * head_dim,
        head_dim,
        1,
        seq_len,
        float(scale),
        CAUSAL=causal,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        HEAD_DIM=head_dim,
    )
    return o_c.reshape(b, h, seq_len, head_dim)
```

## Common mistakes

- **Masking upper-triangular tiles instead of skipping them (`no_causal_tile_skipping`).** Looping `start_n` to `seq_len` produces the right numbers but loads all $16$ KV tiles per head instead of $10$ on `S = 64`, wasting nearly half of total attention FLOPs and bandwidth.
- **Forgetting the online rescale factor (`missing_online_rescale`).** Updating `l_i` and `acc` without multiplying previous accumulators by `exp(m_i - m_new)` corrupts weights whenever a later tile has a higher score maximum.
- **Omitting the deferred epilogue divide (`forgets_epilogue_divide`).** Writing `acc` directly leaves outputs unnormalized by `l_i`.
- **Off-by-one causal mask (`causal_off_by_one`).** Using `offs_n < offs_m` instead of `offs_n <= offs_m` masks out token 0's self-attention, producing `0 / 0 = NaN` on row 0.
- **Forgetting the `offs_n < seq_len` score mask (`missing_seq_mask`).** Zero-padded keys have dot product `0.0`, whose exponential is `1.0`; without masking scores to `-inf`, padded keys steal probability mass whenever `S` is not a multiple of `BLOCK_N`.
- **Calling `F.scaled_dot_product_attention` (`uses_builtin`).** Bypasses the Triton kernel and fails the `forbidden` guard.

## Complexity

Attention FLOPs are $4 B H S^2 D$ for full attention and roughly $2 B H S^2 D$ for causal attention with tile skipping. Intermediate HBM memory is $O(1)$ beyond the inputs and output (`(B, H, S, D)`), while on-chip SRAM / register state per program is $O((B_M + B_N) D + B_M B_N)$.

## In the wild

This kernel implements Algorithm 1 of FlashAttention-2 (Tri Dao, 2023, arXiv:2307.08691) and mirrors Triton's official `06-fused-attention.py` tutorial. Production GPU kernels additionally split the causal loop into an unmasked lower-triangular stage (`0 .. (start_m // BLOCK_N) * BLOCK_N`) and a masked diagonal stage (`(start_m // BLOCK_N) * BLOCK_N .. hi`), and often use `tl.exp2` with `scale * log2(e)` to map directly to NVIDIA's single-instruction `ex2.approx` hardware unit. On CPU, `learnai.kit.tritonshim` validates exact numerical parity and tile-load counts; on CUDA, `tl.launch` compiles the kernel with real Triton.

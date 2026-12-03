# BUG: Loops over all key/value tiles up to seq_len even when CAUSAL=True, masking upper-triangular blocks instead of skipping them.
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

    # Bug: iterates all the way to seq_len instead of stopping at min(start_m + BLOCK_M, seq_len).
    for start_n in range(0, seq_len, BLOCK_N):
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

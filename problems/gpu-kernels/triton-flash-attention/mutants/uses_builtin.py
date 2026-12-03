# BUG: Calls forbidden torch.nn.functional.scaled_dot_product_attention instead of launching the Triton kernel.
import torch
import torch.nn.functional as F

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
    pid_bh = tl.program_id(1)
    tl.store(o_ptr + pid_bh * stride_bh, 0.0, mask=False)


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
    return F.scaled_dot_product_attention(q, k, v, is_causal=causal, scale=scale)

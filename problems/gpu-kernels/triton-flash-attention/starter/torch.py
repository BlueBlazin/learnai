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
    """FlashAttention-2 forward kernel with online softmax and strict causal tile skipping.

    q_ptr, k_ptr, v_ptr, o_ptr: pointers to contiguous float32 (B * H, S, D) buffers.
    stride_bh, stride_s, stride_d: element strides along flattened (B * H), S, and D axes.
    seq_len: sequence length S.
    scale: attention score scaling factor.
    CAUSAL: compile-time bool enabling causal masking and upper-triangular tile skipping.
    BLOCK_M, BLOCK_N, HEAD_DIM: power-of-two tile/head dimensions >= 16.
    Launched on a 2-D grid of (cdiv(S, BLOCK_M), B * H).
    """
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    # TODO: load Q tile, iterate KV tiles up to hi = min(start_m + BLOCK_M, seq_len) if CAUSAL,
    # apply online softmax rescaling with tl.dot, and store acc / l_i[:, None].
    tl.store(o_ptr + pid_bh * stride_bh + pid_m * 0, 0.0, mask=False)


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
    """Compute scaled dot-product attention via one launch of flash_attn_fwd_kernel.

    q, k, v: float32 tensors of shape (B, H, S, D), where D is a power of two >= 16.
    Returns a float32 tensor of shape (B, H, S, D) on the same device as q.
    """
    raise NotImplementedError

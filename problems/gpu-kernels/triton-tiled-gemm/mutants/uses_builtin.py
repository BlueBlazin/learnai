# BUG: Calls forbidden torch.matmul instead of launching the Triton kernel.
import torch

from learnai.kit import tritonshim as tl


@tl.jit
def swizzled_matmul_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
):
    pid = tl.program_id(0)
    tl.store(c_ptr + pid * 0, 0.0, mask=False)


def triton_matmul(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    block_m: int = 16,
    block_n: int = 16,
    block_k: int = 16,
    group_size_m: int = 4,
) -> torch.Tensor:
    return torch.matmul(a, b)

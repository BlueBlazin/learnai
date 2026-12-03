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
    """Blocked matrix multiplication C = A @ B with GROUP_SIZE_M L2 PID swizzling.

    a_ptr, b_ptr, c_ptr: pointers to contiguous float32 matrices of shapes
        (M, K), (K, N), and (M, N).
    stride_am, stride_ak, stride_bk, stride_bn, stride_cm, stride_cn: element strides.
    BLOCK_M, BLOCK_N, BLOCK_K: power-of-two tile sizes >= 16.
    GROUP_SIZE_M: number of M-tile rows grouped together for L2 reuse (>= 1).
    Launched on a 1-D grid of (cdiv(M, BLOCK_M) * cdiv(N, BLOCK_N),).
    """
    pid = tl.program_id(0)
    # TODO: map pid to (pid_m, pid_n), loop over K in BLOCK_K tiles with tl.dot, store C.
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
    """Compute a @ b using one launch of swizzled_matmul_kernel.

    a: float32 tensor of shape (M, K).
    b: float32 tensor of shape (K, N).
    Returns a new float32 tensor of shape (M, N) on the same device as a.
    """
    raise NotImplementedError

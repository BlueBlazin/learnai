from __future__ import annotations

import numpy as np

from learnai.kit.wgpukit import WGPUContext, get_context, pack_u32


def coarsened_grid(
    n: int,
    block_size: int = 256,
    elems_per_thread: int = 4,
) -> int:
    """Compute the 1-D workgroup count for a thread-coarsened kernel.

    Args:
        n: Number of input elements (>= 0).
        block_size: Threads per workgroup (>= 1).
        elems_per_thread: Elements processed per thread (>= 1).

    Returns:
        Number of workgroups ``ceil(n / (block_size * elems_per_thread))``
        (``0`` when ``n == 0``).
    """
    raise NotImplementedError


def fused_axpy_bias_relu_vec4(
    a: np.ndarray,
    x: np.ndarray,
    bias: np.ndarray,
    *,
    ctx: WGPUContext | None = None,
) -> np.ndarray:
    """Compute ``relu(a * x + bias)`` on GPU in 1 dispatch using vec4 register tiling.

    Args:
        a: 1-D float32 array of shape ``(N,)``.
        x: 1-D float32 array of shape ``(N,)``.
        bias: 1-D float32 array of shape ``(N,)``.
        ctx: Optional ``WGPUContext``; defaults to ``get_context()``.

    Returns:
        1-D float32 ``np.ndarray`` of shape ``(N,)`` holding ``max(a * x + bias, 0.0)``.
    """
    raise NotImplementedError

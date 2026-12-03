from __future__ import annotations

import numpy as np

from learnai.kit.wgpukit import WGPUContext, get_context, pack_u32


def tiled_gemm_grid(m: int, n: int, tile: int = 16) -> tuple[int, int, int]:
    """Return the 2-D WebGPU workgroup grid ``(wg_x, wg_y, 1)`` for an ``(m, n)`` output."""
    raise NotImplementedError


def tiled_gemm_wgsl(
    a: np.ndarray,
    b: np.ndarray,
    *,
    ctx: WGPUContext | None = None,
) -> np.ndarray:
    """Compute ``C = A @ B`` on GPU using a ``16x16`` shared-memory tiled WGSL kernel."""
    raise NotImplementedError

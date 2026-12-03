from __future__ import annotations

import numpy as np

from learnai.kit.wgpukit import WGPUContext, get_context, pack_u32


def reg_gemm_grid(m: int, n: int, bm: int = 64, bn: int = 64) -> tuple[int, int, int]:
    """Return the 2-D WebGPU workgroup grid ``(wg_x, wg_y, 1)`` for ``(bm, bn)`` output tiles."""
    raise NotImplementedError


def register_gemm_wgsl(
    a: np.ndarray,
    b: np.ndarray,
    *,
    ctx: WGPUContext | None = None,
) -> np.ndarray:
    """Compute ``C = A @ B`` on GPU using a ``64x64x16`` 2-D ``4x4`` register-blocked WGSL kernel."""
    raise NotImplementedError

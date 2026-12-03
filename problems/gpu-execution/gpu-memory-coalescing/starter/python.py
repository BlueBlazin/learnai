from __future__ import annotations

import numpy as np

from learnai.kit.wgpukit import WGPUContext, get_context, pack_u32


def aos_to_soa(x_aos: np.ndarray) -> np.ndarray:
    """Convert an Array-of-Structures ``(N, C)`` array to a contiguous SoA ``(C, N)`` array.

    Args:
        x_aos: 2-D numeric array of shape ``(N, C)``.

    Returns:
        C-contiguous float32 ``np.ndarray`` of shape ``(C, N)`` where ``out[c, i] == x_aos[i, c]``.
    """
    raise NotImplementedError


def warp_channel_byte_addrs(
    n_items: int,
    n_channels: int,
    channel: int,
    warp_id: int,
    *,
    layout: str = "soa",
    elem_bytes: int = 4,
    warp_size: int = 32,
) -> tuple[list[int], list[bool]]:
    """Compute per-lane byte addresses and active mask for one warp reading a single channel.

    Args:
        n_items: Total number of items ``N`` (>= 0).
        n_channels: Total number of channels ``C`` (> 0).
        channel: Channel index to read, in ``[0, n_channels)``.
        warp_id: Zero-based warp index along the item axis (>= 0).
        layout: ``"soa"`` for ``(C, N)`` row-major or ``"aos"`` for ``(N, C)`` row-major.
        elem_bytes: Element size in bytes (> 0).
        warp_size: Threads per warp (> 0).

    Returns:
        ``(byte_addrs, active_mask)``, each a list of length ``warp_size``. Inactive lanes
        (``item >= n_items``) have byte address ``0`` and mask ``False``.
    """
    raise NotImplementedError


def scale_channels_soa_wgsl(
    x_soa: np.ndarray,
    scales: np.ndarray,
    *,
    ctx: WGPUContext | None = None,
) -> np.ndarray:
    """Scale each channel of an SoA ``(C, N)`` float32 array in one coalesced WGSL dispatch.

    Args:
        x_soa: 2-D float32 array of shape ``(C, N)``.
        scales: 1-D float32 array of shape ``(C,)``.
        ctx: Optional ``WGPUContext``; defaults to ``get_context()``.

    Returns:
        Float32 ``np.ndarray`` of shape ``(C, N)`` where ``out[c, i] = x_soa[c, i] * scales[c]``.
    """
    raise NotImplementedError

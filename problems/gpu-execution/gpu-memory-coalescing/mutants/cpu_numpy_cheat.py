# BUG: computes scale_channels_soa_wgsl in NumPy on CPU without dispatching any GPU kernel.
from __future__ import annotations

import numpy as np

from learnai.kit.wgpukit import WGPUContext


def aos_to_soa(x_aos: np.ndarray) -> np.ndarray:
    arr = np.asarray(x_aos, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError("x_aos must be 2-D")
    return np.ascontiguousarray(arr.T, dtype=np.float32)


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
    if n_items < 0 or n_channels <= 0 or not (0 <= channel < n_channels):
        raise ValueError("invalid bounds")
    if warp_id < 0 or elem_bytes <= 0 or warp_size <= 0 or layout not in ("soa", "aos"):
        raise ValueError("invalid parameter")
    addrs, mask = [], []
    base = warp_id * warp_size
    for lane in range(warp_size):
        item = base + lane
        if item < n_items:
            idx = channel * n_items + item if layout == "soa" else item * n_channels + channel
            addrs.append(idx * elem_bytes)
            mask.append(True)
        else:
            addrs.append(0)
            mask.append(False)
    return addrs, mask


def scale_channels_soa_wgsl(
    x_soa: np.ndarray, scales: np.ndarray, *, ctx: WGPUContext | None = None
) -> np.ndarray:
    x_arr = np.ascontiguousarray(np.asarray(x_soa, dtype=np.float32))
    s_arr = np.ascontiguousarray(np.asarray(scales, dtype=np.float32))
    if x_arr.ndim != 2 or s_arr.ndim != 1 or s_arr.shape[0] != x_arr.shape[0]:
        raise ValueError("invalid shapes")
    return (x_arr * s_arr[:, None]).astype(np.float32)

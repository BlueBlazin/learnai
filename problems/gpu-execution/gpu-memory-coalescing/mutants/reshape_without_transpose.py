# BUG: aos_to_soa reshapes (N, C) directly to (C, N) without transposing, scrambling items across channels.
from __future__ import annotations

import numpy as np

from learnai.kit.wgpukit import WGPUContext, get_context, pack_u32

_SCALE_SOA_WGSL = """
struct Params { n_channels: u32, n_items: u32, _pad0: u32, _pad1: u32 };
@group(0) @binding(0) var<storage, read> x_soa: array<f32>;
@group(0) @binding(1) var<storage, read> scales: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;
@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let item = gid.x;
    let ch = gid.y;
    if (ch < params.n_channels && item < params.n_items) {
        let idx = ch * params.n_items + item;
        out[idx] = x_soa[idx] * scales[ch];
    }
}
"""


def aos_to_soa(x_aos: np.ndarray) -> np.ndarray:
    arr = np.asarray(x_aos, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError("x_aos must be 2-D")
    n_items, n_channels = arr.shape
    return np.ascontiguousarray(arr.reshape(n_channels, n_items), dtype=np.float32)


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
    c, n = x_arr.shape
    if c == 0 or n == 0:
        return np.empty((c, n), dtype=np.float32)
    gpu_ctx = ctx if ctx is not None else get_context()
    (out,) = gpu_ctx.run_kernel(
        _SCALE_SOA_WGSL, [x_arr, s_arr], [((c, n), np.float32)], ((n + 63) // 64, c, 1), pack_u32(c, n)
    )
    return out

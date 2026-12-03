from __future__ import annotations

import numpy as np

from learnai.kit.wgpukit import WGPUContext, get_context, pack_u32

_WG_X = 64

_SCALE_SOA_WGSL = """
struct Params {
    n_channels: u32,
    n_items: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<storage, read> x_soa: array<f32>;
@group(0) @binding(1) var<storage, read> scales: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let item = gid.x;
    let ch = gid.y;
    if (ch < params.n_channels && item < params.n_items) {
        // Adjacent lanes along gid.x access adjacent items in channel ch (unit stride).
        let idx = ch * params.n_items + item;
        out[idx] = x_soa[idx] * scales[ch];
    }
}
"""


def aos_to_soa(x_aos: np.ndarray) -> np.ndarray:
    """Convert an Array-of-Structures ``(N, C)`` array to a contiguous SoA ``(C, N)`` array."""
    arr = np.asarray(x_aos, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"x_aos must be 2-D, got shape {arr.shape}")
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
    """Compute per-lane byte addresses and active mask for one warp reading a single channel."""
    if n_items < 0:
        raise ValueError(f"n_items must be non-negative, got {n_items}")
    if n_channels <= 0:
        raise ValueError(f"n_channels must be positive, got {n_channels}")
    if not (0 <= channel < n_channels):
        raise ValueError(f"channel must be in [0, {n_channels}), got {channel}")
    if warp_id < 0:
        raise ValueError(f"warp_id must be non-negative, got {warp_id}")
    if elem_bytes <= 0 or warp_size <= 0:
        raise ValueError("elem_bytes and warp_size must be positive")
    if layout not in ("soa", "aos"):
        raise ValueError(f"layout must be 'soa' or 'aos', got {layout!r}")

    addrs: list[int] = []
    mask: list[bool] = []
    base_item = warp_id * warp_size
    for lane in range(warp_size):
        item = base_item + lane
        if item < n_items:
            if layout == "soa":
                elem_idx = channel * n_items + item
            else:
                elem_idx = item * n_channels + channel
            addrs.append(elem_idx * elem_bytes)
            mask.append(True)
        else:
            addrs.append(0)
            mask.append(False)
    return addrs, mask


def scale_channels_soa_wgsl(
    x_soa: np.ndarray,
    scales: np.ndarray,
    *,
    ctx: WGPUContext | None = None,
) -> np.ndarray:
    """Scale each channel of an SoA ``(C, N)`` float32 array in one coalesced WGSL dispatch."""
    x_arr = np.ascontiguousarray(np.asarray(x_soa, dtype=np.float32))
    s_arr = np.ascontiguousarray(np.asarray(scales, dtype=np.float32))
    if x_arr.ndim != 2:
        raise ValueError(f"x_soa must be 2-D, got shape {x_arr.shape}")
    if s_arr.ndim != 1 or s_arr.shape[0] != x_arr.shape[0]:
        raise ValueError(
            f"scales must have shape ({x_arr.shape[0]},), got {s_arr.shape}"
        )
    n_channels, n_items = x_arr.shape
    if n_channels == 0 or n_items == 0:
        return np.empty((n_channels, n_items), dtype=np.float32)

    gpu_ctx = ctx if ctx is not None else get_context()
    wg_x = (n_items + _WG_X - 1) // _WG_X
    (out,) = gpu_ctx.run_kernel(
        _SCALE_SOA_WGSL,
        inputs=[x_arr, s_arr],
        output_specs=[((n_channels, n_items), np.float32)],
        workgroups=(wg_x, n_channels, 1),
        uniforms=pack_u32(n_channels, n_items),
    )
    return out

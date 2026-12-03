## The idea

GPU memory controllers coalesce requests issued simultaneously by all 32 lanes of a warp into 128-byte L1 cache lines and 32-byte L2 sectors.

1. **AoS to SoA (`aos_to_soa`).** Transposing `(N, C)` to `(C, N)` and copying into C-contiguous order places all `N` items of channel `c` consecutively in memory. A bare `.T` only swaps NumPy stride metadata without rearranging bytes, which leaves GPU uploads uncoalesced.
2. **Warp byte-address trace (`warp_channel_byte_addrs`).** Comparing `(channel * n_items + item) * elem_bytes` (SoA) against `(item * n_channels + channel) * elem_bytes` (AoS) makes the hardware cost concrete: at `C = 8` floats, SoA transfers 4 sectors per warp (100% efficiency), while AoS transfers 32 sectors per warp (12.5% efficiency). Inactive tail lanes (`item >= n_items`) are masked off so out-of-bounds guards do not fetch extra sectors.
3. **Coalesced 2-D WGSL kernel (`scale_channels_soa_wgsl`).** Mapping `gid.x` to `item` (the innermost contiguous axis) and `gid.y` to `channel` ensures adjacent threads within every workgroup read `x_soa[ch * n_items + item]` at unit stride while broadcasting `scales[ch]`. Launching `workgroups = (ceil(N / 64), C, 1)` processes all channels in a single GPU dispatch.

## Reference solution (Python)

```python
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
        let idx = ch * params.n_items + item;
        out[idx] = x_soa[idx] * scales[ch];
    }
}
"""


def aos_to_soa(x_aos: np.ndarray) -> np.ndarray:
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
    if n_items < 0 or n_channels <= 0 or not (0 <= channel < n_channels):
        raise ValueError("invalid item or channel bounds")
    if warp_id < 0 or elem_bytes <= 0 or warp_size <= 0 or layout not in ("soa", "aos"):
        raise ValueError("invalid warp or layout parameter")

    addrs: list[int] = []
    mask: list[bool] = []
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
    x_soa: np.ndarray,
    scales: np.ndarray,
    *,
    ctx: WGPUContext | None = None,
) -> np.ndarray:
    x_arr = np.ascontiguousarray(np.asarray(x_soa, dtype=np.float32))
    s_arr = np.ascontiguousarray(np.asarray(scales, dtype=np.float32))
    if x_arr.ndim != 2 or s_arr.ndim != 1 or s_arr.shape[0] != x_arr.shape[0]:
        raise ValueError("x_soa must be (C, N) and scales must be (C,)")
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
```

## Common mistakes

- **Reshaping instead of transposing in `aos_to_soa`.** Calling `arr.reshape(C, N)` preserves the memory order and scrambles items across channels whenever `N > 1` and `C > 1`.
- **Using AoS strides for `"soa"` addresses.** Computing `item * n_channels + channel` for SoA yields strided accesses that drop 32-byte sector efficiency from 100% to 12.5%.
- **Returning element indices instead of byte addresses.** Omitting `* elem_bytes` undercounts byte strides by 4x for float32 and breaks cache-line sector accounting.
- **Wrong channel index in the WGSL shader.** Indexing `scales[item % params.n_channels]` instead of `scales[ch]` applies the wrong scale factor across items whenever channels have distinct scales.
- **Dispatching one kernel per channel.** Launching a loop of `C` separate 1-D kernels produces the right numbers but multiplies GPU launch overhead and fails the single-dispatch cost check.
- **Computing on CPU with NumPy.** Returning `x_soa * scales[:, None]` records 0 GPU dispatches and fails the dispatch cost check.

## Complexity

`aos_to_soa` runs in $O(NC)$ time and memory. `warp_channel_byte_addrs` runs in $O(\text{warp\_size})$ time and memory. `scale_channels_soa_wgsl` performs $O(NC)$ parallel work across one GPU dispatch with $O(NC)$ global memory traffic.

## In the wild

Deep learning frameworks choose tensor layouts around coalescing. PyTorch's `channels_last` (NHWC) vs `contiguous` (NCHW) tradeoffs, cuDNN tensor layouts, and FlashAttention's head-major `(B, H, T, d)` buffers all exist so the axis iterated by warp lanes sits contiguous in memory.

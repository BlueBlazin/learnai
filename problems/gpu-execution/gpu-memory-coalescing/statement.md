Implement memory layout conversion (`aos_to_soa`), per-warp global memory address tracing (`warp_channel_byte_addrs`), and a coalesced WebGPU compute shader (`scale_channels_soa_wgsl`) that scales every channel of a Structure-of-Arrays tensor in a single GPU dispatch.

## Specification

```python
import numpy as np
from learnai.kit.wgpukit import WGPUContext

def aos_to_soa(x_aos: np.ndarray) -> np.ndarray: ...

def warp_channel_byte_addrs(
    n_items: int,
    n_channels: int,
    channel: int,
    warp_id: int,
    *,
    layout: str = "soa",
    elem_bytes: int = 4,
    warp_size: int = 32,
) -> tuple[list[int], list[bool]]: ...

def scale_channels_soa_wgsl(
    x_soa: np.ndarray,
    scales: np.ndarray,
    *,
    ctx: WGPUContext | None = None,
) -> np.ndarray: ...
```

### 1. `aos_to_soa(x_aos)`

Convert a 2-D Array-of-Structures (AoS) array `x_aos` of shape `(N, C)` into a C-contiguous float32 Structure-of-Arrays (SoA) array of shape `(C, N)` where `out[c, i] == x_aos[i, c]`. Here `N` is the number of items and `C` is the number of channels. Raise `ValueError` if `x_aos` is not 2-D.

### 2. `warp_channel_byte_addrs(n_items, n_channels, channel, warp_id, *, layout="soa", elem_bytes=4, warp_size=32)`

Model a 1-D launch where thread `item = warp_id * warp_size + lane` (for `lane = 0, ..., warp_size - 1`) reads element `(item, channel)` of an `(n_items, n_channels)` dataset. A lane is active when `item < n_items`.

Compute the byte address for each active lane in row-major order:

- When `layout == "soa"`, memory stores `(n_channels, n_items)` contiguously, so element index is `channel * n_items + item` and byte address is `(channel * n_items + item) * elem_bytes`.
- When `layout == "aos"`, memory stores `(n_items, n_channels)` contiguously, so element index is `item * n_channels + channel` and byte address is `(item * n_channels + channel) * elem_bytes`.
- For inactive lanes (`item >= n_items`), set byte address to `0` and active mask to `False`.

Return `(byte_addrs, active_mask)`, where both are Python lists of length `warp_size`. Raise `ValueError` if `n_items < 0`, `n_channels <= 0`, `channel` is outside `[0, n_channels)`, `warp_id < 0`, `elem_bytes <= 0`, `warp_size <= 0`, or `layout` is not `"soa"` or `"aos"`.

### 3. `scale_channels_soa_wgsl(x_soa, scales, *, ctx=None)`

Execute a WGSL compute shader on the GPU that computes:

$$\text{out}[c, i] = x_{\text{soa}}[c, i] \cdot \text{scales}[c]$$

for a 2-D float32 array `x_soa` of shape `(C, N)` and a 1-D float32 vector `scales` of shape `(C,)`. Raise `ValueError` if `x_soa` is not 2-D or `scales.shape != (C,)`. If `C == 0` or `N == 0`, return an empty float32 array of shape `(C, N)` with zero GPU dispatches.

Use the passed `ctx` when provided (falling back to `get_context()` when `ctx is None`) so the judge can verify dispatch counts. Complete the entire `(C, N)` scaling in **exactly 1 GPU dispatch** and **1 readback**, mapping adjacent `gid.x` threads to adjacent items `i` so global reads and writes are coalesced.

## Mental model

Global memory transfers run in 128-byte L1 cache lines divided into four 32-byte L2 sectors. For a 32-thread warp loading 4-byte `f32` values (128 useful bytes):

| layout | lane `t` byte address (channel `c`) | stride | 32 B sectors (`C = 8`) | sector efficiency |
|---|---|---|---:|---:|
| SoA `(C, N)` | `(c * N + t) * 4` | 4 B (unit) | 4 | 100.0% |
| AoS `(N, C)` | `(t * C + c) * 4` | `4 * C` B | 32 | 12.5% |

> [!CHECK Why can channel 1 of an SoA `(4, 130)` float32 array touch 5 sectors instead of 4 for warp 0?]
> Row 0 holds 130 floats (`520` bytes), which is not a multiple of 32 bytes (`520 = 16 * 32 + 8`). Channel 1 begins 8 bytes inside sector 16 and spills 8 bytes into sector 20, touching 5 sectors (`80%` efficiency) instead of 4.

## Toolkit

`learnai.kit.wgpukit` compiles, caches, and dispatches WGSL compute shaders with automatic positional bind groups:

- `gpu_ctx = ctx if ctx is not None else get_context()` gets the active `WGPUContext`.
- `pack_u32(n_channels, n_items)` packs little-endian `u32` uniforms and zero-pads to 16 bytes for `naga`.
- `gpu_ctx.run_kernel(wgsl, inputs=[x_arr, s_arr], output_specs=[((C, N), np.float32)], workgroups=(wg_x, C, 1), uniforms=pack_u32(C, N))` binds `inputs` at `@binding(0)`, `@binding(1)`, `output` at `@binding(2)`, and `uniforms` at `@binding(3)`, dispatches once, reads back, and frees temporary buffers.
- In WGSL, declare uniform structs with flat scalar fields padded to 16 bytes (for example `n_channels: u32, n_items: u32, _pad0: u32, _pad1: u32`) and use `@builtin(global_invocation_id) gid: vec3<u32>` with `gid.x` along the contiguous `N` axis and `gid.y` along `C`.

## Example

```python
import numpy as np

x_aos = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)
x_soa = aos_to_soa(x_aos)
# array([[1., 4.],
#        [2., 5.],
#        [3., 6.]], dtype=float32)

addrs, mask = warp_channel_byte_addrs(64, 4, channel=1, warp_id=0, layout="soa")
# addrs = [256, 260, 264, ..., 380]   # 1 cache line, 4 sectors, 100% efficiency
# mask  = [True, True, ..., True]

scales = np.array([10.0, -1.0, 0.5], dtype=np.float32)
scale_channels_soa_wgsl(x_soa, scales)
# array([[10., 40.],
#        [-2., -5.],
#        [ 1.5, 3. ]], dtype=float32)
```

## Constraints

- `aos_to_soa` must return a C-contiguous float32 `np.ndarray` (not a transposed view).
- `warp_channel_byte_addrs` is checked on CPU with `CacheLineAnalyzer` for exact addresses, active masks, and 100% 32 B sector efficiency on aligned SoA inputs.
- `scale_channels_soa_wgsl` runs on WebGPU (`requires = "webgpu"`), is checked to `rtol = 1e-5` and `atol = 1e-6`, and must use **exactly 1 dispatch** and **1 readback** on the provided `ctx` for non-empty inputs.
- Do not bypass the GPU by computing the output in NumPy on CPU.

## Why this matters

Global memory bandwidth is the bottleneck for almost every elementwise, normalization, and activation kernel in neural network inference. When consecutive threads in a warp stride across memory by `C` channels, the memory controller fetches up to 8x more 32-byte sectors than the kernel consumes, leaving arithmetic units starved.

Laying out tensors so the innermost contiguous axis matches `gid.x` (the warp lane index) and launching a 2-D grid `(ceil(N / 64), C, 1)` turns every warp load and store into a single 128-byte coalesced transaction while keeping launch overhead to one dispatch.

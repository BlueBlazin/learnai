Implement sequential-addressing reduction tracing (`reduction_step_accesses`) and a WebGPU workgroup tree reduction (`block_reduce_sum`) that sums every row of a 2-D float32 matrix in a single GPU dispatch without bank conflicts or warp divergence.

## Specification

```python
import numpy as np
from learnai.kit.wgpukit import WGPUContext

def reduction_step_accesses(
    block_size: int,
    stride: int,
) -> tuple[list[int], list[int], list[bool]]: ...

def block_reduce_sum(
    x: np.ndarray,
    *,
    ctx: WGPUContext | None = None,
) -> np.ndarray: ...
```

### 1. `reduction_step_accesses(block_size, stride)`

Model one iteration of sequential-addressing parallel tree reduction inside a 1-D workgroup of `block_size` threads. Validate that `block_size` is a power of two at least `2` and `stride` is a power of two in `[1, block_size // 2]`, raising `ValueError` otherwise.

In sequential addressing, thread `tid` (`0 <= tid < block_size`) is active when `tid < stride`. Active threads read shared-memory words `left = tid` and `right = tid + stride` and write their sum back to `tid`. Inactive threads (`tid >= stride`) record `(0, 0, False)`.

Return `(left_words, right_words, active_mask)`, where all three are Python lists of length `block_size`.

### 2. `block_reduce_sum(x, *, ctx=None)`

Sum each row of a 2-D float32 array `x` of shape `(R, N)` on the GPU and return a 1-D float32 array `out` of shape `(R,)` where:

$$\text{out}[r] = \sum_{j=0}^{N-1} x[r, j].$$

Raise `ValueError` if `x` is not 2-D. When `R == 0`, return an empty float32 array of shape `(0,)` with zero GPU dispatches. When `N == 0`, return a zero-filled float32 array of shape `(R,)` with zero GPU dispatches.

Use one workgroup of `256` threads per row (`workgroups = (R, 1, 1)`, `@workgroup_size(256, 1, 1)`):

1. Accumulate strided elements for row `r = wid.x` into a register (`var idx = lid; while (idx < n_cols) { acc += src[base + idx]; idx += 256u; }`), which performs first-add-on-load for `N <= 512` and handles longer rows cleanly.
2. Store `sdata[lid] = acc` in `var<workgroup> sdata: array<f32, 256>` and call `workgroupBarrier()`.
3. Halve `s` from `128u` down to `1u`: if `lid < s`, add `sdata[lid + s]` into `sdata[lid]`, then execute `workgroupBarrier()` in **uniform control flow** (outside `if (lid < s)`).
4. Have thread `lid == 0u` write `out[row] = sdata[0]`.

Dispatch through the passed `ctx` (falling back to `get_context()` when `ctx is None`) in **exactly 1 GPU dispatch** and **1 readback**.

## Mental model

Mark Harris's classic GPU reduction progression compares three shared-memory addressing patterns for a 256-thread block:

| variant | active condition and indices | intra-warp divergence (`s >= 32`) | shared-memory bank conflicts |
|---|---|---|---|
| interleaved modulo | `if (tid % (2*s) == 0)`: `sdata[tid] += sdata[tid + s]` | every warp diverges | 1-way |
| interleaved strided | `idx = 2*s*tid; if (idx < B)`: `sdata[idx] += sdata[idx + s]` | 0 divergent warps | up to 32-way conflicts |
| sequential addressing | `if (tid < s)`: `sdata[tid] += sdata[tid + s]` | 0 divergent warps | 1-way (conflict-free) |

> [!CHECK Why does sequential addressing eliminate both warp divergence (for `stride >= 32`) and bank conflicts at the same time?]
> Active threads occupy the contiguous prefix `0..stride - 1`. For `stride >= 32`, every 32-thread warp is either completely active or completely idle (zero divergence), and consecutive lanes access consecutive words `tid` and `tid + stride` (stride 1, hitting 32 distinct banks).

## Toolkit

- `gpu_ctx = ctx if ctx is not None else get_context()` gets the active `WGPUContext`.
- `pack_u32(n_rows, n_cols)` builds a 16-byte-aligned uniform buffer matching `struct Params { n_rows: u32, n_cols: u32, _pad0: u32, _pad1: u32 };`.
- `gpu_ctx.run_kernel(wgsl, inputs=[arr], output_specs=[((n_rows,), np.float32)], workgroups=(n_rows, 1, 1), uniforms=pack_u32(n_rows, n_cols))` binds `src` (`@binding(0)`), `out` (`@binding(1)`), and `params` (`@binding(2)`), dispatches once, reads back, and frees temporary GPU buffers.
- Keep `workgroupBarrier()` directly inside the `while (s > 0u)` loop (outside `if (lid < s)`) so all 256 threads execute every barrier uniformly.

## Example

```python
import numpy as np

left, right, active = reduction_step_accesses(block_size=8, stride=4)
# left   = [0, 1, 2, 3, 0, 0, 0, 0]
# right  = [4, 5, 6, 7, 0, 0, 0, 0]
# active = [True, True, True, True, False, False, False, False]

x = np.array([[1.0, 2.0, 3.0, 4.0], [-2.5, 5.0, 0.5, 1.0]], dtype=np.float32)
block_reduce_sum(x)
# array([10.,  4.], dtype=float32)
```

## Constraints

- `reduction_step_accesses` is verified on CPU with `BankConflictAnalyzer` for `1`-way (zero) bank conflicts across all strides and `0` divergent warps whenever `stride >= 32`.
- `block_reduce_sum` runs on WebGPU (`requires = "webgpu"`), is checked to `rtol = 1e-4` and `atol = 1e-4` across row lengths from `1` to `768`, and must use **exactly 1 dispatch** and **1 readback** on the provided `ctx` for non-empty inputs.
- Do not bypass the GPU by summing in NumPy on CPU.

## Why this matters

Row-wise reductions sit inside RMSNorm, LayerNorm, Softmax, and cross-entropy loss on every transformer layer. A divergent or bank-conflicted reduction leaves half the warp stalled and serializes shared-memory reads by up to 32x. Combining a register-level strided load loop with a conflict-free sequential workgroup tree reduction is the exact building block used in fused normalization and softmax kernels.

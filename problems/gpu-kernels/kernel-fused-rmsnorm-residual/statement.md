Implement the global memory traffic helper (`rmsnorm_residual_bytes`), a single-dispatch WGSL fused RMSNorm plus residual addition forward kernel (`fused_rmsnorm_residual_fwd`), and a WGSL fused backward kernel (`fused_rmsnorm_residual_bwd`). Fusing the residual addition with normalization avoids an extra full-matrix round trip through global memory.

## Specification

```python
import numpy as np
from learnai.kit.wgpukit import WGPUContext

def rmsnorm_residual_bytes(n_rows: int, d_model: int) -> tuple[int, int]: ...

def fused_rmsnorm_residual_fwd(
    x: np.ndarray,
    residual: np.ndarray,
    weight: np.ndarray,
    eps: float = 1e-5,
    *,
    ctx: WGPUContext | None = None,
) -> tuple[np.ndarray, np.ndarray]: ...

def fused_rmsnorm_residual_bwd(
    dy: np.ndarray,
    h: np.ndarray,
    weight: np.ndarray,
    eps: float = 1e-5,
    *,
    ctx: WGPUContext | None = None,
) -> tuple[np.ndarray, np.ndarray]: ...
```

### 1. `rmsnorm_residual_bytes(n_rows, d_model)`

Compute the logical float32 (`4` bytes per element) global memory traffic `(unfused_bytes, fused_bytes)` for a batch of `n_rows` ($M$) tokens of width `d_model` ($D$) and a 1-D weight vector of length $D$:

- **Unfused (two kernels):**
  - Kernel 1 (residual add) reads `x` and `residual` and writes `h`, moving $3 M D \cdot 4$ bytes.
  - Kernel 2 (RMSNorm) reads `h` and `weight` and writes `y`, moving $(2 M D + D) \cdot 4$ bytes.
  - Total: $\text{unfused\_bytes} = (5 M D + D) \cdot 4$.
- **Fused (one kernel):**
  - Reads `x`, `residual`, and `weight`, and writes `h` and `y` without rereading `h` from global memory across kernel launches.
  - Total: $\text{fused\_bytes} = (4 M D + D) \cdot 4$.

Validation: raise `ValueError` if `n_rows < 0` or `d_model < 0`. Return `(0, 0)` when `n_rows == 0` or `d_model == 0`.

### 2. `fused_rmsnorm_residual_fwd(x, residual, weight, eps=1e-5, *, ctx=None)`

Given 2-D float32 arrays `x` and `residual` of shape `(M, D)`, 1-D float32 `weight` ($w$) of shape `(D,)`, and positive scalar `eps` ($\varepsilon$), return `(y, h)` as C-contiguous float32 arrays of shape `(M, D)`:

$$h_{r, c} = x_{r, c} + \text{residual}_{r, c}, \qquad \text{rstd}_r = \left(\frac{1}{D}\sum_{j=0}^{D-1} h_{r, j}^2 + \varepsilon\right)^{-1/2}, \qquad y_{r, c} = h_{r, c} \cdot \text{rstd}_r \cdot w_c.$$

Execute the forward pass in **one WGSL compute dispatch** with one multi-thread workgroup per row:

- Use a strided loop (`col = tid; col < D; col += WORKGROUP_SIZE`) so arbitrary widths $D$ (including $D > 256$) work inside one workgroup.
- Write `h` and accumulate $\sum_j h_{r, j}^2$ in the first sweep, reduce the squared sum across the workgroup in `var<workgroup>` shared memory with uniform `workgroupBarrier()` calls, then compute and write `y`.
- Allocate at most 5 storage buffers (`x`, `residual`, `weight`, `y`, `h`) with zero intermediate global buffers.

### 3. `fused_rmsnorm_residual_bwd(dy, h, weight, eps=1e-5, *, ctx=None)`

Given upstream gradient `dy` ($\partial L / \partial y$) and saved residual sum `h` of shape `(M, D)`, 1-D `weight` of shape `(D,)`, and positive `eps`, return `(dx, dweight)` as C-contiguous float32 arrays of shapes `(M, D)` and `(D,)`. Because $h = x + \text{residual}$, the gradients with respect to `x` and `residual` are identical ($\partial L / \partial x = \partial L / \partial \text{residual} = \partial L / \partial h$):

$$c_r = \frac{\text{rstd}_r^2}{D} \sum_{j=0}^{D-1} \text{dy}_{r, j} \, w_j \, h_{r, j}, \qquad \text{dx}_{r, c} = \text{rstd}_r \left(\text{dy}_{r, c} \, w_c - c_r \, h_{r, c}\right), \qquad \text{dweight}_c = \sum_{r=0}^{M-1} \text{dy}_{r, c} \, h_{r, c} \, \text{rstd}_r.$$

Execute the backward pass on GPU in **1 or 2 dispatches**:

- Dispatch 1 runs one multi-thread workgroup per row using `var<workgroup>` and `workgroupBarrier()` to reduce both $\sum_j h_{r, j}^2$ and $\sum_j \text{dy}_{r, j} w_j h_{r, j}$, writing `dx` and per-row partial weight gradients $\text{dy}_{r, c} \, h_{r, c} \, \text{rstd}_r$.
- Dispatch 2 (recommended) reduces the per-row partial weight gradients across rows on GPU into `dweight`.

Validation and edge behavior for both GPU functions:

- Raise `ValueError` if shapes mismatch, `weight` is not 1-D of length `D`, or `eps <= 0`.
- For `M == 0`, return empty `(0, D)` matrices (and a zero `(D,)` vector for `dweight`) with zero GPU dispatches. For `D == 0`, return empty arrays of the corresponding shapes with zero GPU dispatches.

## Mental model

In a pre-norm Transformer block, each sublayer adds its output to the residual stream and feeds the sum into the next RMSNorm. Running the two ops separately writes `h` to global HBM and reads it straight back.

| kernel layout | passes over `(M, D)` | forward dispatches | extra global buffers |
|---|---:|---:|---:|
| Unfused add + RMSNorm | `5` | `2` | `0` (extra round trip of `h`) |
| Fused add + RMSNorm | `4` | `1` | `0` |

In the backward pass, each element $h_{r, c}$ shifts the shared row scalar $\text{rstd}_r$, producing the coupling term $-c_r \, h_{r, c}$ in `dx` via one extra shared-memory dot-product reduction.

> [!CHECK Why does `fused_rmsnorm_residual_bwd` return a single `dx` instead of separate `dx` and `dresidual`?]
> Since $h = x + \text{residual}$, the chain rule gives $\partial h / \partial x = 1$ and $\partial h / \partial \text{residual} = 1$, so both inputs receive the exact same gradient `dx`.

## Toolkit

- `gpu_ctx = ctx if ctx is not None else get_context()` selects the active `WGPUContext`.
- `pack_struct("IIfI", rows, cols, eps, 0)` packs a 16-byte uniform struct matching `struct Params { rows: u32, cols: u32, eps: f32, _pad: u32 };`.
- `pack_u32(rows, cols)` packs a 16-byte uniform struct of two `u32` dimensions and two padding words.
- `gpu_ctx.run_kernel(wgsl, inputs=[...], output_specs=[...], workgroups=..., uniforms=...)` uploads inputs, allocates outputs, dispatches once, reads outputs back, and frees temporary buffers.
- For multi-dispatch backward, use `gpu_ctx.upload`, `gpu_ctx.alloc`, `gpu_ctx.dispatch`, `buf.read()`, and `buf.free()` in a `try ... finally` block.
- WGSL provides `inverseSqrt(v)` (equivalent to `1.0 / sqrt(v)`).

## Example

```python
import numpy as np

rmsnorm_residual_bytes(4, 16)
# (1344, 1088)

x = np.array([[1.0, -1.0, 2.0, 0.0], [0.5, 1.5, -0.5, 0.5]], dtype=np.float32)
r = np.array([[0.0, 2.0, -1.0, 1.0], [0.5, -0.5, 1.5, -0.5]], dtype=np.float32)
w = np.array([1.0, 0.5, 2.0, 1.5], dtype=np.float32)
dy = np.array([[1.0, 0.0, -1.0, 2.0], [0.5, -1.0, 0.5, 1.0]], dtype=np.float32)

y, h = fused_rmsnorm_residual_fwd(x, r, w, eps=1e-5)
# h = [[1.0, 1.0, 1.0, 1.0],
#      [1.0, 1.0, 1.0, 0.0]]
# y = [[0.999995,  0.4999975,  1.99999,   1.4999925],
#      [1.1546929, 0.57734644, 2.3093858, 0.0      ]]

dx, dweight = fused_rmsnorm_residual_bwd(dy, h, w, eps=1e-5)
# dx = [[0.5000025,  -0.4999925,  -2.4999826, 2.4999924],
#       [0.19245394, -0.96223897,  0.76980036, 1.7320393]]
# dweight = [1.5773414, -1.1546929, -0.42264855, 1.99999]
```

## Constraints

- `rmsnorm_residual_bytes` is checked exactly on CPU.
- Forward and backward GPU outputs must match PyTorch autograd within `rtol = 1e-4` and `atol = 1e-4` (`rtol = 1e-5`, `atol = 1e-5` for `h`) across widths `D` from `1` to `1024`.
- Non-empty forward calls must use **exactly 1 GPU dispatch**, **2 readbacks**, **at most 5 allocated storage buffers**, `bytes_allocated <= (4 * M * D + D) * 4`, `var<workgroup>`, `workgroupBarrier()`, and workgroup size `> 1`.
- Non-empty backward calls must use **at most 2 GPU dispatches** (`1 <= dispatches <= 2`), with `var<workgroup>`, `workgroupBarrier()`, and workgroup size `> 1`.

## Why this matters

Elementwise and normalization layers dominate wall-clock time on memory-bound batch sizes because their arithmetic intensity is well below the GPU ridge point. Fusing residual addition with RMSNorm is standard in FlashAttention, vLLM, and Liger-Kernel, cutting global memory traffic by 20% in the forward pass and keeping backward variance reductions inside on-chip shared memory.

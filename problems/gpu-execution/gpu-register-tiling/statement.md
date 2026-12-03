Implement thread-coarsened grid sizing (`coarsened_grid`) and a fused WebGPU elementwise kernel (`fused_axpy_bias_relu_vec4`) that computes $\text{ReLU}(a \cdot x + \text{bias})$ in a single dispatch using `vec4<f32>` register tiling and clean scalar tail handling.

## Specification

```python
import numpy as np
from learnai.kit.wgpukit import WGPUContext

def coarsened_grid(
    n: int,
    block_size: int = 256,
    elems_per_thread: int = 4,
) -> int: ...

def fused_axpy_bias_relu_vec4(
    a: np.ndarray,
    x: np.ndarray,
    bias: np.ndarray,
    *,
    ctx: WGPUContext | None = None,
) -> np.ndarray: ...
```

### 1. `coarsened_grid(n, block_size=256, elems_per_thread=4)`

Compute the number of 1-D workgroups required to cover `n` elements when each workgroup has `block_size` threads and each thread processes `elems_per_thread` elements:

$$\text{workgroups} = \left\lceil \frac{n}{\text{block\_size} \cdot \text{elems\_per\_thread}} \right\rceil.$$

Raise `ValueError` if `n < 0`, `block_size < 1`, or `elems_per_thread < 1`. Return `0` when `n == 0`.

### 2. `fused_axpy_bias_relu_vec4(a, x, bias, *, ctx=None)`

Given three 1-D float32 arrays `a`, `x`, and `bias` of equal length `N`, compute:

$$\text{out}[i] = \max\!\left(a[i] \cdot x[i] + \text{bias}[i],\; 0.0\right), \quad 0 \le i < N$$

and return a 1-D float32 array `out` of shape `(N,)`.

Raise `ValueError` if any input is not 1-D or if `a.shape`, `x.shape`, and `bias.shape` do not all match. When `N == 0`, return an empty float32 array of shape `(0,)` with zero GPU dispatches.

Launch a single WGSL compute shader (`@workgroup_size(256, 1, 1)`) with `coarsened_grid(N, 256, 4)` workgroups:

1. Each thread computes `base = gid.x * 4u`.
2. **Vectorized fast path (`base + 3u < params.n`):** Load four contiguous elements of `a`, `x`, and `bias` into `vec4<f32>` registers, compute `max(fma(av, xv, bv), vec4<f32>(0.0))`, and write the four outputs back. (Padding inputs to a multiple of 4 when `N % 4 != 0` and binding `array<vec4<f32>>` directly, then slicing `[:N]`, is also valid as long as it runs in 1 dispatch.)
3. **Scalar tail path (`else`):** Loop `k` from `base` while `k < params.n`, computing `max(fma(a[k], x[k], bias[k]), 0.0)` so lengths with `N % 4 != 0` produce exact outputs without out-of-bounds accesses.

Dispatch through the passed `ctx` (falling back to `get_context()` when `ctx is None`) in **exactly 1 GPU dispatch**.

## Mental model

Elementwise operations such as multiply-add plus activation have arithmetic intensity well below 1 FLOP/byte and are strictly memory-bandwidth bound. Fusing multiply, bias add, and ReLU into one kernel avoids writing and re-reading two intermediate arrays in global memory, cutting global traffic from 7 array transfers (3 separate kernels) down to 4 (3 reads + 1 write).

Thread coarsening (`elems_per_thread = 4`) cuts grid launch size by 4x, amortizes index arithmetic across 4 elements, and packs 4 consecutive floats into 128-bit `vec4<f32>` register operations:

| implementation | global array transfers | workgroups for $N = 4\text{M}$ | memory efficiency |
|---|---:|---:|---|
| 3 unfused scalar kernels | 7 (112 MB) | $3 \times 16{,}384$ | wastes 43% of memory bandwidth |
| 1-workgroup serial loop | 4 (64 MB) | 1 | underutilizes GPU SMs (> 8x slower) |
| fused `vec4<f32>` coarsened kernel | 4 (64 MB) | 4,096 | full memory bandwidth, 1 dispatch |

> [!CHECK For `N = 1025`, `block_size = 256`, `elems_per_thread = 4`, how many threads execute the scalar tail path?]
> `coarsened_grid(1025, 256, 4) = 2` workgroups (512 threads). Threads `0..255` cover indices `0..1023` via the `vec4` path. Thread `256` has `base = 1024`, enters the `else` branch, and computes index `1024`. Threads `257..511` have `base >= 1028 >= 1025` and exit immediately.

## Toolkit

- `gpu_ctx = ctx if ctx is not None else get_context()` gets the active `WGPUContext`.
- `gpu_ctx.run_kernel(wgsl, inputs=[a_arr, x_arr, b_arr], output_specs=[((n,), np.float32)], workgroups=(wg, 1, 1), uniforms=pack_u32(n))` runs the single fused kernel and returns `[out]`.
- WGSL built-in `fma(av, xv, bv)` computes fused multiply-add elementwise on `vec4<f32>` or scalar `f32`.

## Example

```python
import numpy as np

coarsened_grid(1024)       # 1
coarsened_grid(1025)       # 2
coarsened_grid(4_194_304)  # 4096

a = np.array([2.0, -1.0, 0.5, 3.0, -2.0, 4.0], dtype=np.float32)
x = np.array([1.0, 4.0, 6.0, -2.0, -3.0, 0.25], dtype=np.float32)
bias = np.array([-0.5, 1.0, -4.0, 7.0, -1.0, -2.0], dtype=np.float32)
fused_axpy_bias_relu_vec4(a, x, bias)
# array([1.5, 0. , 0. , 1. , 5. , 0. ], dtype=float32)
```

## Constraints

- `fused_axpy_bias_relu_vec4` must execute in **exactly 1 GPU dispatch** for every non-empty input and match `np.maximum(a * x + bias, 0.0)` to `rtol = 1e-5`, `atol = 1e-5` across aligned and non-multiple-of-4 lengths.
- On `N = 4,194,304` float32 elements (16 MB per array), end-to-end execution must finish within `3.0x` of the reference kernel's median latency.
- Do not bypass the GPU by computing in NumPy on CPU.

## Why this matters

Every modern deep learning compiler (TorchInductor, OpenXLA, TensorRT) fuses chains of elementwise ops (`mul -> add -> bias -> activation`) into vectorized `float4` / `vec4<f32>` kernels with tail handling. Thread coarsening and register tiling are also the first step toward 2-D register-blocked GEMM kernels, where each thread holds an entire 4x4 accumulator tile in registers to maximize arithmetic intensity.

## The idea

Fusing `a * x + bias` and `ReLU` into one thread-coarsened `vec4<f32>` kernel removes redundant global memory round trips and maximizes memory-bus utilization:

1. **Coarsened grid sizing (`coarsened_grid`).** When each thread handles `elems_per_thread` elements, one workgroup covers `span = block_size * elems_per_thread` elements. Ceiling division `(n + span - 1) // span` launches the exact minimum number of workgroups needed to cover `n` (returning `0` for `n == 0`).
2. **Kernel fusion and `vec4<f32>` register tiling (`fused_axpy_bias_relu_vec4`).** Splitting `a * x`, `+ bias`, and `max(..., 0)` into three dispatches writes and reads two 16 MB intermediate arrays on a 4M-element vector. Fusing all three into one shader keeps intermediate values in `vec4<f32>` registers (`fma(av, xv, bv)` followed by `max(..., vec4<f32>(0.0))`) and moves each array across global memory only once.
3. **Clean scalar tail handling.** Checking `base + 3u < params.n` lets full 4-element groups run through the `vec4<f32>` fast path while the final partial group (when `N % 4 != 0`) runs a 1-to-3 iteration scalar loop without out-of-bounds reads or host-side padding copies.

## Reference solution (Python)

```python
import numpy as np

from learnai.kit.wgpukit import WGPUContext, get_context, pack_u32

_BLOCK_SIZE = 256
_ELEMS_PER_THREAD = 4

_VEC4_FUSED_WGSL = """
struct Params { n: u32, _pad0: u32, _pad1: u32, _pad2: u32 };
@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> bias: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
@group(0) @binding(4) var<uniform> params: Params;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let base = gid.x * 4u;
    if (base + 3u < params.n) {
        let av = vec4<f32>(a[base], a[base + 1u], a[base + 2u], a[base + 3u]);
        let xv = vec4<f32>(x[base], x[base + 1u], x[base + 2u], x[base + 3u]);
        let bv = vec4<f32>(bias[base], bias[base + 1u], bias[base + 2u], bias[base + 3u]);
        let yv = max(fma(av, xv, bv), vec4<f32>(0.0));
        out[base] = yv.x;
        out[base + 1u] = yv.y;
        out[base + 2u] = yv.z;
        out[base + 3u] = yv.w;
    } else {
        var k = base;
        while (k < params.n) {
            out[k] = max(fma(a[k], x[k], bias[k]), 0.0);
            k = k + 1u;
        }
    }
}
"""


def coarsened_grid(n: int, block_size: int = 256, elems_per_thread: int = 4) -> int:
    if n < 0 or block_size < 1 or elems_per_thread < 1:
        raise ValueError("n must be >= 0 and block_size/elems_per_thread must be >= 1")
    if n == 0:
        return 0
    span = block_size * elems_per_thread
    return (n + span - 1) // span


def fused_axpy_bias_relu_vec4(
    a: np.ndarray,
    x: np.ndarray,
    bias: np.ndarray,
    *,
    ctx: WGPUContext | None = None,
) -> np.ndarray:
    a_arr = np.ascontiguousarray(np.asarray(a, dtype=np.float32))
    x_arr = np.ascontiguousarray(np.asarray(x, dtype=np.float32))
    b_arr = np.ascontiguousarray(np.asarray(bias, dtype=np.float32))
    if a_arr.ndim != 1 or x_arr.ndim != 1 or b_arr.ndim != 1:
        raise ValueError("inputs must be 1-D")
    if not (a_arr.shape == x_arr.shape == b_arr.shape):
        raise ValueError("inputs must have identical shapes")
    n = int(a_arr.shape[0])
    if n == 0:
        return np.empty((0,), dtype=np.float32)
    wg = coarsened_grid(n, _BLOCK_SIZE, _ELEMS_PER_THREAD)
    gpu_ctx = ctx if ctx is not None else get_context()
    (out,) = gpu_ctx.run_kernel(
        _VEC4_FUSED_WGSL,
        inputs=[a_arr, x_arr, b_arr],
        output_specs=[((n,), np.float32)],
        workgroups=(wg, 1, 1),
        uniforms=pack_u32(n),
    )
    return out
```

## Common mistakes

- **Ignoring `elems_per_thread` in `coarsened_grid`.** Computing `ceil(n / block_size)` launches 4x too many workgroups and fails the grid sizing checks.
- **Omitting the scalar tail loop.** Only writing inside `if (base + 3u < params.n)` leaves the last `N % 4` output entries zeroed.
- **Forgetting ReLU.** Returning `a * x + bias` without `max(..., 0.0)` leaves negative outputs unclamped.
- **Splitting into 3 separate dispatches.** Launching separate multiply, bias-add, and ReLU kernels fails the single-dispatch fusion check.
- **Launching a single workgroup.** Using 1 workgroup of 16 threads serializes a 4M-element workload on one SM and exceeds the 3.0x GPU speed limit.
- **Computing on CPU with NumPy.** Leaves `dispatches == 0` and fails the GPU execution check.

## Complexity

`coarsened_grid` runs in $O(1)$ time. `fused_axpy_bias_relu_vec4` performs $2N$ arithmetic FLOPs from `fma` plus $N$ `max` comparisons and moves $16N$ bytes ($4N$ floats) across global memory in $O(1)$ parallel depth and 1 GPU dispatch.

## In the wild

CUDA's `float4` (`LDG.E.128` / `STG.E.128`) and Metal's `float4` vectorized loads are the default codegen target in PyTorch's `Pointwise` kernels and Triton's blocked elementwise loops. Issuing 128-bit memory instructions cuts instruction-issue overhead by 4x and reaches peak HBM bandwidth with fewer active warps.

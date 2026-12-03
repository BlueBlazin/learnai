## The idea

Parallel tree reduction reduces $N$ elements in $O(\log N)$ parallel steps instead of $O(N)$ serial steps, but naive addressing throws away most of the GPU's throughput:

1. **Sequential addressing (`reduction_step_accesses`).** Interleaved modulo addressing (`tid % (2*s) == 0`) splits every active warp into active and idle lanes, causing warp divergence on every step. Interleaved strided addressing (`idx = 2*s*tid`) packs active threads into contiguous warps, but multiplies shared-memory indices by `2*s`, causing up to 32-way bank conflicts. Sequential addressing (`if (tid < s) sdata[tid] += sdata[tid + s]`) solves both at once: active threads sit in the contiguous prefix `[0, s)`, so warps retire cleanly without divergence for all `s >= 32`, and every active warp accesses consecutive words at stride 1 (1-way, zero bank conflicts).
2. **First-add-on-load and strided accumulation (`block_reduce_sum`).** If a 256-thread workgroup loads only 256 elements into shared memory, half the threads sit idle on the very first reduction step. Accumulating strided elements (`lid`, `lid + 256`, `lid + 512`, ...) in a register before writing `sdata[lid]` keeps all 256 threads busy during global loads and supports arbitrary row lengths `N` in one workgroup.
3. **Uniform barriers.** Placing `workgroupBarrier()` outside `if (lid < s)` inside `while (s > 0u)` guarantees all 256 threads reach every barrier even as `s` shrinks from `128` down to `1`.

## Reference solution (Python)

```python
import numpy as np

from learnai.kit.wgpukit import WGPUContext, get_context, pack_u32

_REDUCE_WGSL = """
struct Params {
    n_rows: u32,
    n_cols: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> out: array<f32>;
@group(0) @binding(2) var<uniform> params: Params;

var<workgroup> sdata: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let row = wid.x;
    let lid = lid_v.x;

    var acc: f32 = 0.0;
    if (row < params.n_rows) {
        let base = row * params.n_cols;
        var idx = lid;
        while (idx < params.n_cols) {
            acc = acc + src[base + idx];
            idx = idx + 256u;
        }
    }
    sdata[lid] = acc;
    workgroupBarrier();

    var s: u32 = 128u;
    while (s > 0u) {
        if (lid < s) {
            sdata[lid] = sdata[lid] + sdata[lid + s];
        }
        workgroupBarrier();
        s = s >> 1u;
    }

    if (lid == 0u && row < params.n_rows) {
        out[row] = sdata[0];
    }
}
"""


def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def reduction_step_accesses(
    block_size: int, stride: int
) -> tuple[list[int], list[int], list[bool]]:
    if block_size < 2 or not _is_power_of_two(block_size):
        raise ValueError(f"block_size must be a power of two >= 2, got {block_size}")
    if stride < 1 or stride > block_size // 2 or not _is_power_of_two(stride):
        raise ValueError(f"stride must be a power of two in [1, {block_size // 2}], got {stride}")
    left = [tid if tid < stride else 0 for tid in range(block_size)]
    right = [tid + stride if tid < stride else 0 for tid in range(block_size)]
    active = [tid < stride for tid in range(block_size)]
    return left, right, active


def block_reduce_sum(x: np.ndarray, *, ctx: WGPUContext | None = None) -> np.ndarray:
    arr = np.ascontiguousarray(np.asarray(x, dtype=np.float32))
    if arr.ndim != 2:
        raise ValueError(f"x must be 2-D, got shape {arr.shape}")
    n_rows, n_cols = arr.shape
    if n_rows == 0:
        return np.empty((0,), dtype=np.float32)
    if n_cols == 0:
        return np.zeros((n_rows,), dtype=np.float32)
    gpu_ctx = ctx if ctx is not None else get_context()
    (out,) = gpu_ctx.run_kernel(
        _REDUCE_WGSL,
        inputs=[arr],
        output_specs=[((n_rows,), np.float32)],
        workgroups=(n_rows, 1, 1),
        uniforms=pack_u32(n_rows, n_cols),
    )
    return out
```

## Common mistakes

- **Interleaved modulo addressing (`tid % (2 * stride) == 0`).** Produces divergent warps on every reduction step, failing the divergence check for `stride >= 32`.
- **Interleaved strided addressing (`idx = 2 * stride * tid`).** Packs active threads into contiguous warps, but creates power-of-two shared-memory strides that trigger up to 32-way bank conflicts.
- **Loading only one element per thread.** Reading only `src[base + lid]` passes for `N <= 256` but silently drops elements `256..N-1` on longer rows.
- **Stopping the reduction loop at `s > 1u`.** Omitting the final `s == 1` iteration leaves `sdata[1]` unadded to `sdata[0]`, dropping half the row sum.
- **Dispatching one kernel per row.** Launching `R` separate dispatches instead of a `(R, 1, 1)` grid fails the single-dispatch cost check.
- **Summing on CPU with NumPy.** Returning `x.sum(axis=1)` leaves `dispatches == 0` and fails the dispatch cost check.

## Complexity

`reduction_step_accesses` runs in $O(\text{block\_size})$ time and memory. `block_reduce_sum` performs $O(RN)$ total additions in $O(N / B + \log B)$ parallel depth per workgroup (with $B = 256$) using $O(B)$ workgroup shared memory (1,024 bytes) and 1 GPU dispatch.

## In the wild

This exact sequential-addressing reduction with register-level strided accumulation comes from Mark Harris's "Optimizing Parallel Reduction in CUDA." On CUDA and Metal hardware with warp-shuffle instructions (`__shfl_down_sync` / `simd_shuffle_down`), the final 5 iterations (`s < 32`) are often unrolled into register-to-register warp shuffles without shared memory or barriers, while portable WGSL uses uniform `workgroupBarrier()` across all $\log_2(256) = 8$ steps.

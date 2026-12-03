## The idea

A GPU workgroup can synchronize threads via `workgroupBarrier()`, but independent workgroups cannot synchronize with each other within a single compute pass. Scaling a reduction to arrays larger than one workgroup requires combining partial results across blocks without stalling the host or saturating global atomics:

1. **Two-pass grid sizing (`two_pass_workgroups`).** Each pass-1 workgroup of `block_size` threads accumulates `elems_per_thread` inputs per thread, covering `span = block_size * elems_per_thread` elements. Ceiling division `pass1 = (n + span - 1) // span` ensures tail elements are never dropped. When `pass1 <= 1`, pass 1 already produces the final scalar (`pass2 = 0`); otherwise one pass-2 workgroup reduces the `pass1` partial sums (`pass2 = 1`).
2. **Two-pass float32 reduction (`two_pass_reduce_sum`).** Pass 1 launches `pass1` workgroups, each performing first-add-on-load (`i0` and `i0 + 256`) and a sequential-addressing tree reduction into `partials[wid.x]`. When `pass1 > 1`, pass 2 launches a single workgroup that loops over `partials` with stride 256 and runs the same tree reduction into `out[0]`. Only the 1-element scalar buffer is read back (`readbacks == 1`, `readback_elements == 1`).
3. **Workgroup-privatized atomic reduction (`privatized_atomic_sum_i32`).** Instead of executing `N` global `atomicAdd` operations on a single memory address, each workgroup privately sums 512 elements in on-chip shared memory and lets thread `0` issue one `atomicAdd(&out_sum[0], sdata[0])`. This cuts global atomic contention by 512x while finishing in a single dispatch.

## Reference solution (Python)

```python
import numpy as np

from learnai.kit.wgpukit import WGPUBuffer, WGPUContext, get_context, pack_u32

_BLOCK_SIZE = 256
_ELEMS_PER_THREAD = 2


def two_pass_workgroups(
    n: int,
    block_size: int = 256,
    elems_per_thread: int = 2,
) -> tuple[int, int]:
    if n < 0:
        raise ValueError(f"n must be non-negative, got {n}")
    if block_size < 1:
        raise ValueError(f"block_size must be >= 1, got {block_size}")
    if elems_per_thread < 1:
        raise ValueError(f"elems_per_thread must be >= 1, got {elems_per_thread}")
    if n == 0:
        return (0, 0)
    span = block_size * elems_per_thread
    pass1 = (n + span - 1) // span
    pass2 = 0 if pass1 <= 1 else 1
    return (pass1, pass2)


def two_pass_reduce_sum(x: np.ndarray, *, ctx: WGPUContext | None = None) -> float:
    arr = np.ascontiguousarray(np.asarray(x, dtype=np.float32))
    if arr.ndim != 1:
        raise ValueError(f"x must be 1-D, got shape {arr.shape}")
    n = int(arr.shape[0])
    if n == 0:
        return 0.0
    pass1, pass2 = two_pass_workgroups(n, _BLOCK_SIZE, _ELEMS_PER_THREAD)
    gpu_ctx = ctx if ctx is not None else get_context()
    src_buf = gpu_ctx.upload(arr)
    partials_buf = gpu_ctx.alloc((pass1,), dtype=np.float32)
    out_buf: WGPUBuffer | None = None
    try:
        gpu_ctx.dispatch(_PASS1_REDUCE_WGSL, [src_buf, partials_buf, pack_u32(n)], (pass1, 1, 1))
        if pass2 == 0:
            return float(partials_buf.read()[0])
        out_buf = gpu_ctx.alloc((1,), dtype=np.float32)
        gpu_ctx.dispatch(_PASS2_REDUCE_WGSL, [partials_buf, out_buf, pack_u32(pass1)], (1, 1, 1))
        return float(out_buf.read()[0])
    finally:
        if out_buf is not None:
            out_buf.free()
        partials_buf.free()
        src_buf.free()
```

## Common mistakes

- **Using floor division in `two_pass_workgroups`.** `n // span` drops the final partial workgroup whenever `n` is not an exact multiple of `span`.
- **Reading pass-1 `partials` back to CPU for `np.sum`.** Produces the right number, but transfers `pass1` elements to host instead of reducing on GPU in pass 2, failing both the dispatch count and 1-element readback limit.
- **Issuing a global `atomicAdd` per active thread.** Produces the exact integer sum, but executes `N` global atomics instead of `ceil(N / 512)`, failing the `atomic_adds` cost bound.
- **Stopping after pass 1 on large arrays.** Returning `partials[0]` passes for `N <= 512` but drops all elements past index `511`.
- **Loading only one element per thread with a 512-element block stride.** Drops elements `[256..511]` of every workgroup.
- **Summing on CPU with NumPy.** Leaves `dispatches == 0` and fails the dispatch cost check.

## Complexity

`two_pass_workgroups` runs in $O(1)$ time. Both GPU reductions perform $O(N)$ additions in $O(\log B)$ shared-memory depth per workgroup (with $B = 256$). `two_pass_reduce_sum` uses $O(N / 512)$ intermediate GPU memory and at most 2 dispatches; `privatized_atomic_sum_i32` uses $O(1)$ extra global memory, 1 dispatch, and $\lceil N / 512 \rceil$ global atomic additions.

## In the wild

PyTorch's CUDA `reduce_kernel` and NVIDIA CUB's `DeviceReduce` use two-pass hierarchical reduction by default so floating-point reductions remain deterministic across runs (since integer and floating-point atomics accumulate in arbitrary workgroup completion order). Privatized shared-memory histograms and atomic counters are standard in GPU radix sort, token routing for Mixture-of-Experts, and sparse matrix construction.

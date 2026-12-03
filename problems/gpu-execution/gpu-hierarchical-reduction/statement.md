Implement hierarchical grid sizing (`two_pass_workgroups`), a two-pass full-array GPU float32 sum (`two_pass_reduce_sum`), and a single-dispatch workgroup-privatized int32 atomic sum (`privatized_atomic_sum_i32`) in WebGPU.

## Specification

```python
import numpy as np
from learnai.kit.wgpukit import WGPUBuffer, WGPUContext

def two_pass_workgroups(
    n: int,
    block_size: int = 256,
    elems_per_thread: int = 2,
) -> tuple[int, int]: ...

def two_pass_reduce_sum(
    x: np.ndarray,
    *,
    ctx: WGPUContext | None = None,
) -> float: ...

def privatized_atomic_sum_i32(
    x: np.ndarray,
    *,
    ctx: WGPUContext | None = None,
    counter: WGPUBuffer | None = None,
) -> int: ...
```

### 1. `two_pass_workgroups(n, block_size=256, elems_per_thread=2)`

Compute the workgroup counts `(pass1, pass2)` for reducing `n` elements when each pass-1 workgroup processes `span = block_size * elems_per_thread` elements:

- Raise `ValueError` if `n < 0`, `block_size < 1`, or `elems_per_thread < 1`.
- Return `(0, 0)` when `n == 0`.
- Otherwise let `pass1 = ceil(n / span)`. If `pass1 <= 1`, a single pass finishes the reduction, so `pass2 = 0`. If `pass1 > 1`, a single workgroup reduces the `pass1` partial sums in pass 2, so `pass2 = 1`.

### 2. `two_pass_reduce_sum(x, *, ctx=None)`

Reduce a 1-D float32 array `x` of length `N` to a Python `float` on the GPU without downloading partial sums to CPU. Raise `ValueError` if `x` is not 1-D. When `N == 0`, return `0.0` with zero GPU dispatches.

Use `@workgroup_size(256, 1, 1)` with `elems_per_thread = 2` (span `512` per pass-1 workgroup) and `pass1, pass2 = two_pass_workgroups(N, 256, 2)`:

1. **Pass 1:** Dispatch `(pass1, 1, 1)` workgroups. Each thread `lid` loads `i0 = wid.x * 512 + lid` and `i1 = i0 + 256` (bounds-checked against `N`), sums them into `sdata[lid]`, performs a sequential-addressing tree reduction in `var<workgroup> sdata: array<f32, 256>`, and thread `0` writes `partials[wid.x] = sdata[0]`.
2. **Pass 2 (only when `pass2 == 1`):** Dispatch `(1, 1, 1)` workgroup that accumulates `partials` in a strided loop (`idx = lid; while (idx < pass1) { acc += partials[idx]; idx += 256u; }`), performs the same sequential tree reduction in `sdata`, and writes `out[0] = sdata[0]`.
3. **Readback:** Read back only the single scalar output (`1` element, `readbacks == 1`).

### 3. `privatized_atomic_sum_i32(x, *, ctx=None, counter=None)`

Reduce a 1-D int32 array `x` of length `N` to a Python `int` in **1 GPU dispatch** using workgroup privatization. Raise `ValueError` if `x` is not 1-D. When `N == 0`, return `0` with zero GPU dispatches.

Use `@workgroup_size(256, 1, 1)` and `num_wg = ceil(N / 512)` workgroups (`2` elements per thread):

1. Reduce each workgroup's 512-element chunk in `var<workgroup> sdata: array<i32, 256>` using sequential addressing.
2. Have only thread `lid == 0u` execute **one** global `atomicAdd(&out_sum[0], sdata[0])` and **one** `atomicAdd(&atomic_count[0], 1u)`.
3. Bind `counter` at `@binding(2)` when provided (allocating and freeing a temporary 1-element `uint32` `WGPUBuffer` when `counter is None`).
4. Read back only `out_sum` (`readbacks == 1`) and return `int(total)`.

Dispatch all GPU work through `ctx` (falling back to `get_context()` when `ctx is None`).

## Mental model

A single GPU workgroup cannot synchronize with other workgroups inside one launch because blocks may not all be resident on SMs at once. Two standard patterns scale reductions across the entire GPU:

| pattern | dispatches (`N > 512`) | global atomics | pros and tradeoffs |
|---|---:|---:|---|
| naive per-thread atomic | 1 | $N$ | severe contention on a single cache line |
| two-pass hierarchical reduction | 2 | 0 | deterministic float32 tree order, needs a small `partials` buffer |
| workgroup-privatized atomic | 1 | $\lceil N / 512 \rceil$ | single launch, 512x fewer global atomics, exact for integers |

> [!CHECK Why is workgroup privatization 512x less contended than per-thread `atomicAdd` for `N = 100,000`?]
> Per-thread atomics serialize 100,000 updates on one global cache line. Reducing 512 elements per workgroup in on-chip shared memory first cuts global atomic traffic to 196 updates, one per workgroup.

## Toolkit

- `gpu_ctx = ctx if ctx is not None else get_context()` gets the active `WGPUContext`.
- `gpu_ctx.alloc((1,), dtype=np.int32)` and `gpu_ctx.alloc((1,), dtype=np.uint32)` allocate zero-initialized buffers suitable for WGSL `array<atomic<i32>>` and `array<atomic<u32>>`.
- `atomicAdd(&out_sum[0], sdata[0])` atomically adds an `i32` value into a `var<storage, read_write> out_sum: array<atomic<i32>>` buffer.
- `pack_u32(n)` builds the 16-byte-aligned uniform struct for `Params`.

## Example

```python
import numpy as np

two_pass_workgroups(512)      # (1, 0)
two_pass_workgroups(65_536)   # (128, 1)
two_pass_workgroups(100_000)  # (196, 1)

two_pass_reduce_sum(np.array([1.5, -0.5, 2.0, 4.0, 3.0], dtype=np.float32))
# 10.0

privatized_atomic_sum_i32(np.array([10, -3, 7, 6, -5], dtype=np.int32))
# 15
```

## Constraints

- `two_pass_reduce_sum` is tested up to `N = 100,000` to `rtol = 1e-3`, `atol = 1e-2`, with **1 dispatch** for `N <= 512`, **2 dispatches** for `N > 512`, **1 readback**, and at most **1 element** transferred in that readback.
- `privatized_atomic_sum_i32` is tested for exact integer equality up to `N = 100,000` with **1 dispatch**, **1 readback**, and exact global `atomicAdd` count equal to `ceil(N / 512)`.
- Do not bypass the GPU by summing in NumPy on CPU or reading pass-1 partial sums back to CPU.

## Why this matters

Global reductions appear in loss aggregation, gradient norm clipping (`clip_grad_norm_`), MoE token-count histograms, and AdamW global step metrics. Downloading per-block partial sums to CPU stalls the command queue, while naive per-thread atomics collapse throughput under cache-line contention. Two-pass reductions and workgroup-privatized atomics keep the entire reduction on the GPU at peak memory bandwidth.

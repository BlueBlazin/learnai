## The idea

Both kernels map one GPU thread to one **output** cell so no two threads ever write the same buffer index:

1. **Output-parallel `reduce` (`_wgsl_reduce_source`, `WebGPUDevice.reduce`).** `dyad` represents a reduction by giving `dst` the same shape as `src` with stride `0` on reduced axes and pre-filled initial values in `dst.buffer`. On the host, `reduce` splits axes into `kept` (`not (s == 0 and n > 1)`) and `red` (`s == 0 and n > 1`), packs the 46-word metadata struct (`kept_ndim`, `red_ndim`, `out_size`, `red_size`, `dst_off`, `src_off`, and five 8-element padded arrays), and launches `out_size` threads. Each thread decodes its kept coordinates into `(pd, ps_base)`, loads `var acc = O[pd]`, loops `r` from `0` to `M.red_size - 1` folding `S[ps]` into `acc` (using `fmax_nan`/`fmin_nan` for `float32` so `NaN` propagates), and stores `O[pd] = acc`.
2. **Strided batched `matmul` (`_wgsl_matmul_source`, `WebGPUDevice.matmul`).** Because `dyad` normalizes every matrix product into `(B, n, m) @ (B, m, p) -> (B, n, p)`, `matmul` packs 17 `u32` words (`batches, n, m, p, total`, three offsets, and nine strides) and launches `total = B * n * p` threads. Each thread unpacks `(batch, row, j)`, computes strided bases `a_base` and `b_base`, accumulates the inner dot product over `k = 0 .. m - 1` starting from `0.0` (`f32`) or `0` (`i32`), and stores to `O[d_pos]`. When `m == 0`, the loop runs zero iterations and writes zeros into `dst` cleanly.

Both methods look up compiled pipelines via `self._get_pipeline` and submit through `self._dispatch`, inheriting 2-D workgroup dispatch and GPU-side aliasing snapshots for free.

## Reference solution (Python)

```python
def reduce(self, op, dst, src):
    if 0 in src.shape:
        return
    if len(src.shape) > _MAX_DIMS:
        raise ValueError(f"webgpu supports at most {_MAX_DIMS} dimensions, got {len(src.shape)}")
    kept = [d for d, (n, s) in enumerate(zip(src.shape, dst.strides)) if not (s == 0 and n > 1)]
    red = [d for d, (n, s) in enumerate(zip(src.shape, dst.strides)) if s == 0 and n > 1]
    out_size = math.prod(src.shape[d] for d in kept) if kept else 1
    red_size = math.prod(src.shape[d] for d in red) if red else 1

    def pad(xs):
        vals = list(xs)
        return vals + [0] * (_MAX_DIMS - len(vals))

    words = [
        len(kept),
        len(red),
        out_size,
        red_size,
        dst.offset,
        src.offset,
        *pad(src.shape[d] for d in kept),
        *pad(dst.strides[d] for d in kept),
        *pad(src.strides[d] for d in kept),
        *pad(src.shape[d] for d in red),
        *pad(src.strides[d] for d in red),
    ]
    meta = struct.pack(f"<{len(words)}I", *words)
    dtype = src.buffer.dtype
    pipe = self._get_pipeline(
        ("reduce", op, dtype.name), lambda: _wgsl_reduce_source(op, dtype)
    )
    self._dispatch(pipe, (src.buffer,), dst.buffer, meta, out_size)
```

`matmul` packs `struct.pack("<17I", batches, n, m, p, total, dst.offset, a.offset, b.offset, *dst.strides, *a.strides, *b.strides)` and dispatches `total = batches * n * p` threads via `_get_pipeline(("matmul", dtype.name), ...)` and `_dispatch(pipe, (a.buffer, b.buffer), dst.buffer, meta, total)`.

## Common mistakes

- **Initializing `acc` to `0` instead of `O[pd]`** (`reduce_drops_initial_dst`): breaks `prod` (identity `1`), `amax`/`amin` on negative inputs (identity `-inf`/`+inf`), `all` (identity `True`), and direct `dev.reduce` calls with a non-zero initial destination.
- **Using WGSL `max`/`min` on `f32` instead of `fmax_nan`/`fmin_nan`** (`reduce_max_drops_nan`): WGSL `max(nan, 3.0)` returns `3.0`, silently dropping `NaN` values that PyTorch propagates.
- **Ignoring `M.dst_off` in `_wgsl_reduce_source`** (`reduce_ignores_dst_offset`): reads and writes starting at buffer index `0` instead of the destination slice offset.
- **Bypassing `_get_pipeline` in `reduce`** (`reduce_not_cached`): recompiles the WGSL shader on every reduction instead of caching in `self._pipelines`.
- **Launching one thread per input element without atomics** (`reduce_racy_input_parallel`): concurrent threads race on the same stride-0 destination cell and drop updates on larger reductions.
- **Assuming contiguous batch strides in `matmul`** (`matmul_ignores_batch_stride`): breaks broadcast batches (where `a_s0 == 0` or `b_s0 == 0`) and strided slices along axis `0`.
- **Swapping `M.b_s1` and `M.b_s2` in `matmul`** (`matmul_swaps_b_strides`): reads `B` transposed along its last two axes.
- **Returning early when `m == 0` in `matmul`** (`matmul_skips_zero_m`): leaves stale pre-existing values in `dst.buffer` instead of filling every output cell with `0`.
- **Ignoring operand and destination offsets in `matmul`** (`matmul_ignores_offsets`): fails on any sliced view with a non-zero `storage_offset`.
- **Importing a forbidden library** (`uses_torch`): violates the backend constraint.

## Complexity

- **`reduce`:** launches $\lceil \text{out\_size} / 64 \rceil$ workgroups; each thread performs $O(\text{kept\_ndim} + \text{red\_size} \cdot \text{red\_ndim})$ work with `0` write races and `0` host readbacks.
- **`matmul`:** launches $\lceil B n p / 64 \rceil$ workgroups; each thread performs $O(m)$ multiply-adds with `0` host readbacks.

## In the wild

In PyTorch's Metal backend (`aten/src/ATen/native/mps/kernels/ReduceOps.metal`), reductions also avoid cross-thread write races by assigning work per output slice, and switch to threadgroup-level parallel tree reductions using shared `threadgroup` memory when a single output element reduces thousands of inputs (such as a full-tensor sum over millions of elements). Likewise, production GPU matrix multiplication (MPSGraph / cuBLAS / Triton tiled GEMM) loads rectangular tiles of `A` and `B` into fast on-chip workgroup shared memory (`var<workgroup>` in WGSL) so each loaded element is reused across an entire tile of output accumulators rather than re-read from global VRAM on every dot product.

**The same.** Both `WebGPUDevice` and PyTorch's GPU backends handle arbitrary non-contiguous strided views, broadcast batch dimensions, and `NaN`-propagating `amax`/`amin` directly on the GPU without host copies.

**Different.** `WebGPUDevice` uses a simple one-thread-per-output loop in both `reduce` and `matmul` for clarity and compact WGSL, whereas production kernels add workgroup shared-memory tiling for `matmul` and two-stage workgroup tree reductions when `out_size` is small and `red_size` is huge.

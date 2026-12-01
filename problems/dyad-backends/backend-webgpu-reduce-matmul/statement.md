After this lesson every `dyad` reduction (`sum`, `mean`, `prod`, `amax`, `amin`, `argmax`, `argmin`, `max(dim)`, `min(dim)`, `all`, `any`) and every form of matrix multiplication (`@` on 1-D, 2-D, batched 3-D, and broadcast N-D views) runs on the GPU in WGSL with zero CPU readbacks during compute. This lesson is part of the WebGPU backend group.

## What is already in your file

Your file already holds the `WebGPUDevice` memory layer, `_WGPU_TYPE`, `_MAX_DIMS = 8`, `_WORKGROUP_SIZE = 64`, `_WGSL_HELPERS` (including `fmax_nan` and `fmin_nan`), `_get_pipeline`, `_dispatch` (which snapshots aliased read buffers on the GPU and handles 2-D workgroup grids), and all elementwise kernels (`binary`, `fill`, `copy`, `unary`, `where`), along with imports `math`, `struct`, `wgpu`, and `dyad as dd`.

Search for `# ---- backend-webgpu-reduce-matmul ----`: your four stubs sit in two places (two module-level shader builders `_wgsl_reduce_source` and `_wgsl_matmul_source`, and two `WebGPUDevice` methods `reduce` and `matmul`).

## Mental model

### Output-parallel reductions with zero write races

`dyad`'s front end calls `device.reduce(op, dst, src)` with `dst.shape == src.shape`, `dst.buffer` pre-filled with starting values (op identities from `dyad`, or arbitrary caller values in direct calls), and `dst.strides[d] == 0` on every reduced axis.

Launching one GPU thread per **input** element and writing directly to `O[pd]` races: concurrent threads read, combine, and overwrite the same output cell, dropping updates. Instead, launch one GPU thread per **output** element:

1. **Partition axes on the host.** For `(n, s)` in `zip(src.shape, dst.strides)`, an axis belongs to `red` when `s == 0 and n > 1`, and to `kept` otherwise. Checking `n > 1` keeps non-reduced size-1 axes that happen to carry stride 0.
2. **Decode the output cell once.** Thread `i` in `0 .. out_size - 1` decodes `i` right to left across `kept` to compute its unique output address `pd` and source base `ps_base`. When `kept` is empty (full reduction or 0-D), `out_size == 1`, `kept_ndim == 0`, and thread `0` uses `pd = dst_off` and `ps_base = src_off`.
3. **Preserve `O[pd]` and fold serially.** Thread `i` loads `acc = O[pd]`, loops `r` from `0` to `red_size - 1` decoding `red` right to left into `ps`, folds `S[ps]` into `acc`, and writes `O[pd] = acc`. When `red` is empty (`red_ndim == 0`), `red_size == 1` so the loop still folds `S[ps_base]` into `O[pd]`.

Because each thread owns a distinct output cell, there are zero write races and no atomics. Same-buffer reductions (`src.buffer.gpu_buffer is dst.buffer.gpu_buffer`) are snapshotted automatically on the GPU by `_dispatch`.

![Axes split into kept and reduced sets. Each GPU thread owns one output cell, loads O[pd], folds all reduced entries serially, and stores O[pd] race-free.](assets/gpu-reduce-output-parallel.svg)

### Strided batched `matmul` on the GPU

`dyad`'s front end normalizes every 1-D, 2-D, and broadcast N-D matrix product into 3-D views `a: (B, n, m)`, `b: (B, m, p)`, `dst: (B, n, p)` sharing one dtype (`float32` or `int64`), possibly transposed, sliced with offsets, or broadcast along axis `0` (stride `0`).

Launch `total = B * n * p` threads. Thread `idx` unpacks `j = idx % p`, `row = (idx / p) % n`, and `batch = idx / (n * p)`, computes `a_base = a_off + batch * a_s0 + row * a_s1` and `b_base = b_off + batch * b_s0 + j * b_s2`, accumulates `A[a_base + k * a_s2] * B[b_base + k * b_s1]` over `k = 0 .. m - 1` starting from `0.0` or `0`, and stores into `O[dst_off + batch * dst_s0 + row * dst_s1 + j * dst_s2]`. When `m == 0` and `total > 0`, zero iterations run and every output cell is overwritten with zero.

> [!CHECK Suppose `src` has shape `(2, 3, 4)` and `dst` has strides `(4, 0, 1)` (reducing axis 1). Which axes go into `kept` and `red`, how many GPU threads are launched, and why must the shader start from `O[pd]` rather than `0.0`?]
> `kept` is `[0, 2]` (`out_size = 2 * 4 = 8` threads) and `red` is `[1]` (`red_size = 3` inner iterations per thread). Starting from `O[pd]` is required by `dyad`'s `reduce` contract: `dst` already holds the operation's identity (`1.0` for `mul`, `-inf` for `maximum`, `+inf` for `minimum`, `True` for `logical_and`) or a caller's non-zero initial accumulator in direct `dev.reduce` calls.

## Specification

Implement `_wgsl_reduce_source`, `_wgsl_matmul_source`, `WebGPUDevice.reduce`, and `WebGPUDevice.matmul`.

### `_wgsl_reduce_source(op, dtype)`

- Support all six `dyad` reduction ops on `_WGPU_TYPE[dtype]`:
  - `add`: `acc = acc + v`
  - `mul`: `acc = acc * v`
  - `maximum`: `fmax_nan(acc, v)` for `dd.float32` (propagating `NaN`, unlike WGSL built-in `max`), `max(acc, v)` for `dd.int64` and `dd.bool`
  - `minimum`: `fmin_nan(acc, v)` for `dd.float32` (propagating `NaN`), `min(acc, v)` for `dd.int64` and `dd.bool`
  - `logical_and`: `select(0u, 1u, (acc != 0u) && (v != 0u))`
  - `logical_or`: `select(0u, 1u, (acc != 0u) || (v != 0u))`
- Raise `ValueError` for an unknown `op`.
- Prepend `_WGSL_HELPERS` and declare `struct Meta` with 46 `u32` words: `kept_ndim`, `red_ndim`, `out_size`, `red_size`, `dst_off`, `src_off`, followed by five `array<u32, 8>` fields (`kept_shape`, `kept_dst_str`, `kept_src_str`, `red_shape`, `red_src_str`).
- Bind `@group(0)` as `0: S (read)`, `1: O (read_write)`, `2: M (read Meta)`. Use `@workgroup_size(64)`, 2-D linear thread index `i`, guard `i >= M.out_size`, decode `kept` right to left, initialize `acc = O[pd]`, fold `r` in `0 .. M.red_size - 1` decoding `red` right to left, and write `O[pd] = acc`.

### `WebGPUDevice.reduce(self, op, dst, src)`

- Return immediately without dispatching if `0 in src.shape`.
- Raise `ValueError` if `len(src.shape) > _MAX_DIMS`.
- Partition axis indices into `kept` (`not (s == 0 and n > 1)`) and `red` (`s == 0 and n > 1`), with `out_size = math.prod(src.shape[d] for d in kept) if kept else 1` and `red_size = math.prod(src.shape[d] for d in red) if red else 1`.
- Pack the 46 little-endian `u32` words (`<46I`), right-padding each of the five axis lists with zeros to length `_MAX_DIMS`.
- Obtain the cached pipeline via `self._get_pipeline(("reduce", op, dtype.name), lambda: _wgsl_reduce_source(op, dtype))` and call `self._dispatch(pipe, (src.buffer,), dst.buffer, meta, out_size)`.

### `_wgsl_matmul_source(dtype)`

- Return WGSL source for `t = _WGPU_TYPE[dtype]` with zero initializer `0.0` for `dd.float32` and `0` for `dd.int64`.
- Declare `struct Meta` with 17 `u32` words: `batches`, `n`, `m`, `p`, `total`, `dst_off`, `a_off`, `b_off`, `dst_s0..s2`, `a_s0..s2`, `b_s0..s2`.
- Bind `@group(0)` as `0: A (read)`, `1: B (read)`, `2: O (read_write)`, `3: M (read Meta)`. Use `@workgroup_size(64)`, 2-D linear index `idx`, guard `idx >= M.total`, decode `(batch, row, j)`, accumulate over `k = 0 .. M.m - 1`, and store to `O[d_pos]`.

### `WebGPUDevice.matmul(self, dst, a, b)`

- Extract `batches, n, m = a.shape`, `p = b.shape[2]`, and `total = batches * n * p`.
- Return immediately without dispatching if `total == 0`.
- Pack the 17 `u32` words (`<17I`) in the order above, obtain the cached pipeline via `self._get_pipeline(("matmul", dtype.name), lambda: _wgsl_matmul_source(dtype))`, and call `self._dispatch(pipe, (a.buffer, b.buffer), dst.buffer, meta, total)`.

### Verification summary

| what is verified | how the suite checks it |
|---|---|
| All 6 reduction ops | Direct `dev.reduce` and `dyad` `sum`/`mean`/`prod`/`amax`/`amin`/`argmax`/`argmin`/`max`/`min`/`all`/`any` across `float32`, `int64`, `bool` |
| Reduction edge cases | Non-zero initial `dst`, `NaN` propagation in `maximum`/`minimum`, 0-D and full-tensor reductions, non-contiguous/offset `src` and `dst`, same-buffer aliasing, empty reduced axis, >8-D `ValueError`, unknown `op` `ValueError` |
| Batched 3-D `matmul` | 1-D, 2-D, 3-D, 4-D broadcast-batched, transposed/offset views, non-contiguous `dst`, same-buffer aliasing, `float32` and `int64`, `m == 0` writing zeros, empty `B`/`n`/`p` |
| Pipeline cache and telemetry | `_get_pipeline` reuse for both kernels, `0` CPU readbacks during GPU compute |

## Example

1. **Reduction preserving initial `dst`:** For `src = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]` and `dst` starting at `[10.0, 20.0]` with shape `(2, 3)` and strides `(1, 0)`, `dev.reduce("add", dst, src)` launches 2 threads (`kept = [0]`, `red = [1]`), each folding 3 values onto its initial `O[pd]`, producing `[16.0, 35.0]`. Full reduction `src.sum()` launches 1 thread (`kept = []`, `red = [0, 1]`) and produces `21.0`.
2. **`NaN` propagation:** For `[[1.0, nan, 3.0], [-5.0, -2.0, -1.0]]`, `amax(dim=1)` returns `[nan, -1.0]` and `amin(dim=1)` returns `[nan, -5.0]`.
3. **Batched `matmul`:** For `a = [[[1, 2, 3], [4, 5, 6]], [[2, 0, 1], [0, 3, -1]]]` and `b = [[[1, 0], [0, 2], [1, 1]], [[3, 1], [2, 0], [1, 4]]]` in `float32`, `a @ b` launches `2 * 2 * 2 = 8` threads and returns `[[[4.0, 7.0], [10.0, 16.0]], [[7.0, 6.0], [5.0, -4.0]]]`.

## Constraints

- Both `reduce` and `matmul` must cache pipelines through `self._get_pipeline` and perform `0` CPU readbacks during execution.
- No PyTorch, JAX, MLX, or TensorFlow in your file.

## Why this matters

Reductions and matrix multiplication are the two workhorses of neural network forward and backward passes (every linear layer, loss reduction, and un-broadcasting step in `nabla` calls them). Output-parallel reductions avoid global write races across arbitrary strided shapes, while a uniform strided batched 3-D GEMM kernel lets every higher-rank contraction run on the GPU with zero host intervention.

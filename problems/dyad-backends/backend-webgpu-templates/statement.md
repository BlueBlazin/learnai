After this lesson your `"webgpu"` backend runs every elementwise kernel in `dyad`'s device contract directly on the GPU: strided `fill`, cross-dtype strided `copy`, all 9 `unary` operations, and strided broadcast `where`, all sharing `_pack_strided_meta`, `_get_pipeline`, and `_dispatch` with zero CPU readbacks during computation. This is the third lesson of the WebGPU backend group.

## What is already in your file

Your file already holds the complete WebGPU memory layer (`_WGPU_FMT`, `_WGPU_TYPE`, `WebGPUBuffer`, `_ensure_device`, `allocate`, `upload`, `download`, `read`, `write`), the binary shader infrastructure (`_MAX_DIMS`, `_WORKGROUP_SIZE`, `_WGSL_HELPERS`, `_pack_strided_meta`, `_wgsl_binary_expr`, `_wgsl_binary_source`), and `WebGPUDevice._get_pipeline`, `_dispatch`, and `binary`. All needed modules (`array`, `math`, `struct`, `numpy as np`, `wgpu`, `dyad as dd`) are already imported.

Search for `# ---- backend-webgpu-templates ----`: your stubs sit in two places (four WGSL source builders `_wgsl_fill_source`, `_wgsl_copy_source`, `_wgsl_unary_source`, `_wgsl_where_source`, and four `WebGPUDevice` kernels `fill`, `copy`, `unary`, `where`).

## Mental model

In the previous lesson you built the general GPU dispatch machinery: `_pack_strided_meta` packs any number of view offsets and strides into `Meta`, `_get_pipeline` compiles and caches pipelines by key, and `_dispatch` binds `[*read_buffers, write_buffer, meta_buf]` while snapshotting any aliased read buffer on the GPU.

Extending `"webgpu"` to `fill`, `copy`, `unary`, and `where` reuses that exact pipeline with four shader templates that differ only in their binding list and per-element WGSL expression:

1. **Scalar arguments live at the tail of `Meta` (`fill`).** A fill kernel has zero read buffers (`read_buffers = ()`), so `@binding(0)` is `O` (`read_write`) and `@binding(1)` is `M` (`Meta`). Appending the 4-byte packed fill scalar directly to `_pack_strided_meta(dst.shape, (dst,))` passes `val: <t>` inside `struct Meta` with no extra GPU buffer.
2. **Cross-dtype casts key the cache by both dtypes (`copy`).** Because `copy` casts across all 9 pairs of `(float32, int64, bool)`, the pipeline cache key must include **both** `dst_dtype` and `src_dtype` (`("copy", dst_dt.name, src_dt.name)`). Casting `float32` to `bool` must treat `NaN` as `True` (`is_nan_f32(v) || (v != 0.0)`), while `int64 -> bool` maps `v != 0` to `1u`, and numeric casts use WGSL `f32(v)` / `i32(v)`. Routing through `_dispatch` gives GPU-side snapshotting for same-buffer overlapping copies automatically.
3. **Safe WGSL math helpers prevent GPU-specific edge bugs (`unary`).** On Apple Metal, raw WGSL `tanh(100.0)` overflows internally and returns `NaN` instead of `1.0`. Routing `exp`, `log`, `sqrt`, and `tanh` through `_WGSL_HELPERS` (`safe_exp`, `safe_log`, `safe_sqrt`, `safe_tanh`), using `is_nan_f32` for `isnan` and float `logical_not`, and using `~v` for `bitwise_not` preserves PyTorch's exact semantics across all 9 unary ops.
4. **WGSL `select` puts the false value first (`where`).** Unlike Python's `a if cond else b` or `np.where(cond, a, b)`, WGSL's built-in `select(false_val, true_val, cond)` returns its **second** argument when `cond` is true and its **first** argument when `cond` is false. Selecting `a` where `condition` is true therefore writes `select(B[pb], A[pa], C[pc] != 0u)`.

> [!CHECK In WGSL, suppose `C[pc] == 1u` (`True`), `A[pa] == 10`, and `B[pb] == -1`. What does `select(A[pa], B[pb], C[pc] != 0u)` return, and what is the right argument order for `where(condition, a, b)`?]
> `select(A[pa], B[pb], true)` returns the **second** argument, `B[pb] == -1`, which is backwards! WGSL's signature is `select(f, t, cond)`, so `where` must call `select(B[pb], A[pa], C[pc] != 0u)` to return `A[pa] == 10`.

## Specification

Implement the four WGSL template builders and four `WebGPUDevice` methods. All four kernels return `None`, skip dispatch when `0 in dst.shape`, cache pipelines in `self._pipelines`, and perform `0` CPU readbacks.

### `_wgsl_fill_source(dtype)` and `WebGPUDevice.fill(self, dst, value)`

- **`_wgsl_fill_source(dtype)`**: WGSL compute shader with `struct Meta` holding `(ndim, size, dst_off, shape[8], dst_str[8], val: <t>)`, `@group(0)` bindings `0: O (read_write)`, `1: M (read Meta)`, `@workgroup_size(64)`, 2-D linear index, `i >= M.size` guard, strided odometer computing `pd`, and `O[pd] = M.val;`.
- **`WebGPUDevice.fill(self, dst, value)`**: return if `0 in dst.shape`; cast `value` through `dtype.python_type` (mapping `dd.bool` to `1` or `0`), pack 4 bytes with `_WGPU_FMT[dtype]`, append to `_pack_strided_meta(dst.shape, (dst,))`, obtain pipeline `("fill", dtype.name)`, and call `_dispatch(pipe, (), dst.buffer, meta, count)`.

### `_wgsl_copy_source(dst_dtype, src_dtype)` and `WebGPUDevice.copy(self, dst, src)`

- **`_wgsl_copy_source(dst_dtype, src_dtype)`**: WGSL compute shader with `_WGSL_HELPERS`, `struct Meta` matching `_pack_strided_meta(shape, (dst, src))`, bindings `0: S (read array<src_t>)`, `1: O (read_write array<dst_t>)`, `2: M (read Meta)`, casting `v = S[ps]` across all 9 dtype pairs:
  - same dtype: `v`
  - `dst_dtype is dd.bool`: `select(0u, 1u, is_nan_f32(v) || (v != 0.0))` for `float32`, `select(0u, 1u, v != 0)` for `int64`
  - otherwise: `f32(v)` or `i32(v)`
- **`WebGPUDevice.copy(self, dst, src)`**: return if `0 in dst.shape`; obtain pipeline `("copy", dst_dt.name, src_dt.name)`, pack `_pack_strided_meta(dst.shape, (dst, src))`, and call `_dispatch(pipe, (src.buffer,), dst.buffer, meta, count)`.

### `_wgsl_unary_source(op, dtype)` and `WebGPUDevice.unary(self, op, dst, src)`

- **`_wgsl_unary_source(op, dtype)`**: WGSL compute shader with `_WGSL_HELPERS`, `struct Meta` matching `_pack_strided_meta(shape, (dst, src))`, bindings `0: S (read array<in_t>)`, `1: O (read_write array<out_t>)`, `2: M (read Meta)`, covering all 9 `dyad` unary ops:
  - `neg`: `-v`; `abs`: `v` for `dd.bool`, `abs(v)` otherwise
  - `exp`, `log`, `sqrt`, `tanh`: `safe_exp(v)`, `safe_log(v)`, `safe_sqrt(v)`, `safe_tanh(v)`
  - `logical_not` (`out_t = "u32"`): `v == 0u` for `bool`, `v == 0` for `int64`, `!is_nan_f32(v) && (v == 0.0)` for `float32`
  - `bitwise_not`: `~v`
  - `isnan` (`out_t = "u32"`): `select(0u, 1u, is_nan_f32(v))` for `float32`, `0u` otherwise
  - Raise `ValueError` for an unknown `op`.
- **`WebGPUDevice.unary(self, op, dst, src)`**: return if `0 in dst.shape`; obtain pipeline `("unary", op, dtype.name)`, pack `_pack_strided_meta(dst.shape, (dst, src))`, and call `_dispatch(pipe, (src.buffer,), dst.buffer, meta, count)`.

### `_wgsl_where_source(dtype)` and `WebGPUDevice.where(self, dst, condition, a, b)`

- **`_wgsl_where_source(dtype)`**: WGSL compute shader with `struct Meta` matching `_pack_strided_meta(shape, (dst, condition, a, b))`, bindings `0: C (read array<u32>)`, `1: A (read array<t>)`, `2: B (read array<t>)`, `3: O (read_write array<t>)`, `4: M (read Meta)`, writing `O[pd] = select(B[pb], A[pa], C[pc] != 0u);`.
- **`WebGPUDevice.where(self, dst, condition, a, b)`**: return if `0 in dst.shape`; obtain pipeline `("where", dtype.name)`, pack `_pack_strided_meta(dst.shape, (dst, condition, a, b))`, and call `_dispatch(pipe, (condition.buffer, a.buffer, b.buffer), dst.buffer, meta, count)`.

### Verification summary

| what is verified | how the suite checks it |
|---|---|
| All 9 unary ops | Exact parity vs PyTorch 2.15 on `float32` (`±100.0`, `NaN`, `±inf`, `±0.0`), `int64` (`neg`, `abs`, `bitwise_not`, `logical_not`, `isnan`), and `bool` |
| `fill` across all 3 dtypes | Contiguous, strided slices (neighbors preserved), stride-0 expanded views, `NaN`/bool coercion, 0-D, empty (`0` dispatches) |
| `copy` across all 9 dtype pairs | Every `(src_dt, dst_dt)` cast on strided views, `NaN -> True` for `bool`, float-to-int truncation, same-buffer overlapping copies |
| `where` and pipeline caching | Strided broadcast `(2, 1, 4)` / `(1, 3, 4)` / `(2, 3, 1)` on all 3 dtypes, aliased `dst`, `0` readbacks, pipeline cache reuse |

## Example

1. **Safe unary math:** On `"webgpu"`, `u = [0.0, 1.0, 100.0, -100.0, nan]` gives `u.tanh() == [0.0, 0.7615941762924194, 1.0, -1.0, nan]` and `u.isnan() == [False, False, False, False, True]`.
2. **Ternary `where`:** `dd.where([True, False, True], [10, 20, 30], [-1, -2, -3])` returns `[10, -2, 30]`.
3. **Cross-dtype `copy`:** `[0.0, -1.7, nan].to(dd.bool)` returns `[False, True, True]`; `[-2.9, 2.9].to(dd.int64)` returns `[-2, 2]`.
4. **Check yourself:** Why must `WebGPUDevice.copy` key `self._pipelines` by `(dst_dt.name, src_dt.name)` instead of `dst_dt.name` alone, and what happens on the second cast if you omit `src_dt.name`?

## Constraints

- All four kernels must reuse `_pack_strided_meta`, `_get_pipeline`, and `_dispatch`, cache compiled pipelines in `self._pipelines`, and perform `0` CPU readbacks.
- `_wgsl_unary_source` must raise `ValueError` on an unknown op name.
- No PyTorch, JAX, MLX, or TensorFlow in your file.

## Why this matters

Template-based code generation with a pipeline cache is how modern GPU backends cover dozens of elementwise and casting kernels without hand-writing hundreds of shader files. PyTorch's Metal (MPS) and CUDA JIT backends, Triton, and WebGPU ML engines all generate specialized shaders per `(op, dtype)` signature from compact templates, cache the compiled native pipelines, and keep multi-op chains (`(x.tanh() + x.exp()).abs()`) completely resident in GPU memory with zero host readbacks.

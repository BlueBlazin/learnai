All four kernels reuse the exact same strided odometer loop and 2-D thread index from `_wgsl_binary_source`. Only `struct Meta`, the `@group(0)` bindings, and the final assignment change. Remember that `_dispatch` binds `[*read_buffers, write_buffer, meta_buf]` starting at `@binding(0)`, so match each shader's `@binding(k)` numbers to the exact tuple you pass as `read_buffers`.

---

For `fill`, there are zero read buffers (`read_buffers = ()`), so `@binding(0)` is `O` (`read_write`) and `@binding(1)` is `M` (`Meta`). Append the 4-byte packed scalar (`array.array(_WGPU_FMT[dtype], [coerced]).tobytes()`, converting `dd.bool` to `1`/`0`) right after `_pack_strided_meta(dst.shape, (dst,))`, and declare `val: <t>` as the last field of `struct Meta`.

---

For `copy`, include both `dst_dt.name` and `src_dt.name` in the pipeline cache key so casts from different source dtypes never collide. When casting `float32` to `dd.bool`, guard `NaN` explicitly (`select(0u, 1u, is_nan_f32(v) || (v != 0.0))`); when casting `int64` to `dd.bool`, write `select(0u, 1u, v != 0)`; for numeric cross-dtype casts use `f32(v)` or `i32(v)`. Pass `(src.buffer,)` as `read_buffers` to `_dispatch` so overlapping same-buffer copies get snapshotted automatically on the GPU.

---

For `unary`, route `exp`, `log`, `sqrt`, and `tanh` through `_WGSL_HELPERS` (`safe_exp`, `safe_log`, `safe_sqrt`, `safe_tanh`), use `is_nan_f32(v)` for `isnan` and float32 `logical_not` (both outputting `"u32"`), use `~v` for `bitwise_not`, and raise `ValueError` on unknown ops. For `where`, remember WGSL's `select(false_val, true_val, cond)` order: write `select(B[pb], A[pa], C[pc] != 0u)` with bindings `0: C`, `1: A`, `2: B`, `3: O`, `4: M`.

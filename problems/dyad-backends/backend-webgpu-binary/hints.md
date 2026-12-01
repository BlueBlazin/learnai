Start with `_pack_strided_meta(shape, views)` and verify its word layout before writing any WGSL. Check `len(shape) > _MAX_DIMS` first and raise `ValueError`. Normalize `shape == ()` to `ndim = 1`, `size = 1`, shape `(1,)`, and stride `(0,)` for every view. Pack all integers as little-endian unsigned 32-bit words (`struct.pack(f"<{len(words)}I", *words)`) in the exact order: `ndim`, `size`, every view's `offset`, padded `shape` (8 words), and each view's padded `strides` (8 words each).

---

In `_wgsl_binary_expr(op, dtype)`, use the given `_WGSL_HELPERS` functions for every IEEE-754 edge case that raw WGSL handles differently from PyTorch: `safe_div` for `div`, `safe_pow_f32` / `ipow` for `pow`, `fmax_nan` / `fmin_nan` for float32 `maximum` / `minimum` (WGSL's built-in `max`/`min` suppress `NaN`), and `is_nan_f32` guards on float32 comparisons (`ne` returns `1u` on `NaN`; `eq`/`lt`/`le`/`gt`/`ge` return `0u`). Comparisons and logical ops always return `"u32"` (`0u` or `1u`).

---

In `_wgsl_binary_source(op, dtype)`, declare `struct Meta` with fields matching `_pack_strided_meta(shape, (dst, a, b))` in exact order (`ndim`, `size`, `dst_off`, `a_off`, `b_off`, `shape`, `dst_str`, `a_str`, `b_str`) and bind `A`, `B`, `O`, and `M` at `@group(0)` bindings `0`, `1`, `2`, and `3`. Compute the linear index `i = gid.x + gid.y * nwg.x * 64u`, return early if `i >= M.size`, and run the coordinate-decoding loop from `d = i32(M.ndim) - 1` down to `0` (`k = rem % M.shape[d]`, `rem /= M.shape[d]`, accumulating `k * stride[d]` into `pd`, `pa`, and `pb`).

---

In `WebGPUDevice._get_pipeline`, check `self._pipelines.get(key)` before calling `source_fn()` so compiled pipelines are reused. In `_dispatch`, handle `count == 0` early, upload `meta_bytes` as a `STORAGE` buffer, and before `encoder.begin_compute_pass()` check whether any `buf.gpu_buffer is write_buffer.gpu_buffer`: if so, allocate a temporary `STORAGE | COPY_DST` buffer (reusing one copy per unique aliased buffer) and record `encoder.copy_buffer_to_buffer(gpu, 0, tmp, 0, gpu.size)`. Bind `[*bound_reads, write_buffer.gpu_buffer, meta_buf]`, dispatch `(wg, 1)` (or `(65535, ceil(wg / 65535))` when `wg > 65535`) with `wg = (count + 63) // 64`, submit `[encoder.finish()]`, and increment `self.dispatches += 1`.

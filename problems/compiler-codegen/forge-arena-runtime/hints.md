For `get_pipeline(wgsl)`, check `self._pipeline_cache.get(wgsl)` first. Only on a cache miss should you call `self.device.create_shader_module(code=wgsl)` and `self.device.create_compute_pipeline(layout=self._pl, compute={"module": module, "entry_point": "main"})`, cache the result, and increment `self.stats.pipelines_compiled`.

---

In `compile_plan`, pack all `is_weight` inputs into one contiguous float32 array with each weight padded to `align_up(max(arr.nbytes, 4), 256)` bytes (unless `weights_buf` is already provided). Allocate `arena_buf` only when `arena_buf is None or arena_buf.size < max(256, arena_plan.total_bytes)`, incrementing `self.stats.arena_allocations` only on a new allocation.

---

Pack every kernel's uniform bytes into one `uniform_buf` at stride `uniform_stride = max(256, max((align_up(len(b), 256) for b in raw_params), default=256))`. Build one bind group per kernel binding `arena_buf` at binding 0, `weights_buf` at binding 1, and the slice `offset=idx * uniform_stride, size=max(16, len(p_bytes))` of `uniform_buf` at binding 2.

---

In `run`, upload non-weight inputs to `compiled.arena_plan.offsets[inp]`, encode all kernel dispatches inside a single `encoder.begin_compute_pass()`, submit once, update `dispatches` and `runs`, and read each output from `compiled.arena_plan.offsets[resolve_buffer_root(graph, out_name)]` (converting `bool` outputs via `arr_f32 != 0.0`). In `benchmark`, run `warmup` calls to `self.run`, re-upload inputs, encode `max(1, iters)` full passes back to back in one compute pass, submit, sync with a 16-byte `read_buffer`, and divide elapsed milliseconds by `n_iters`.

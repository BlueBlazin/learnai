## The idea

Running arbitrary strided, broadcast, and in-place binary operations on a GPU requires bridging Python's dynamic `dd.View` metadata with WGSL's statically typed shader execution model:

1. **Fixed-width metadata struct (`_pack_strided_meta`).** Every strided kernel shares the same little-endian `u32` metadata layout: `ndim`, `size`, one `offset` per view, an 8-word padded `shape`, and one 8-word padded `strides` array per view. Normalizing 0-D shapes to `ndim = 1, size = 1, shape = (1,), stride = (0,)` removes rank-0 branching from every shader.
2. **Thread-level right-to-left odometer (`_wgsl_binary_source`).** Each GPU invocation owns one flat output index `i = gid.x + gid.y * nwg.x * 64u`, exits early when `i >= M.size`, and decodes `i` into coordinates right to left (`d = ndim - 1` down to `0`) to accumulate `(pd, pa, pb)`. Broadcast axes have stride `0`, so every thread naturally reuses the broadcast element with zero memory copies.
3. **PyTorch-exact WGSL expressions (`_wgsl_binary_expr`).** Raw WGSL built-ins diverge from IEEE-754 / PyTorch on edge values: WGSL's `max(NaN, 1.0)` returns `1.0` on Apple Metal instead of `NaN`, and WGSL's `pow(a, b)` is indeterminate for negative bases. Routing `div`, `pow`, `maximum`, `minimum`, and float comparisons through `_WGSL_HELPERS` (`safe_div`, `safe_pow_f32`, `ipow`, `fmax_nan`, `fmin_nan`, `is_nan_f32`) guarantees bit-level edge-case parity.
4. **Pipeline caching and GPU aliasing snapshots (`_get_pipeline`, `_dispatch`).** Shaders compile once per `(op, dtype)` key and live in `self._pipelines`. Before encoding a compute pass, `_dispatch` detects any read buffer aliasing `write_buffer.gpu_buffer` and snapshots it on the GPU via `encoder.copy_buffer_to_buffer`, avoiding both WebGPU's conflicting-usage validation error and data races on overlapping views.

## Reference solution (Python)

```python
def _pack_strided_meta(shape, views):
    if len(shape) > _MAX_DIMS:
        raise ValueError(f"webgpu supports at most {_MAX_DIMS} dimensions, got {len(shape)}")
    if not shape:
        ndim, size, norm_shape = 1, 1, (1,)
        norm_strides = [(0,) for _ in views]
    else:
        ndim, size, norm_shape = len(shape), math.prod(shape), shape
        norm_strides = [v.strides for v in views]

    def pad(xs):
        return list(xs) + [0] * (_MAX_DIMS - len(xs))

    words = [ndim, size]
    words.extend(v.offset for v in views)
    words.extend(pad(norm_shape))
    for st in norm_strides:
        words.extend(pad(st))
    return struct.pack(f"<{len(words)}I", *words)
```

`_wgsl_binary_expr(op, dtype)` maps all 19 binary ops to `(out_wgsl_type, expr)`, and `_wgsl_binary_source(op, dtype)` interpolates `in_t`, `out_t`, and `expr` into the strided compute shader template. `WebGPUDevice._get_pipeline` caches compiled pipelines in `self._pipelines`, `_dispatch` performs the pre-pass GPU aliasing copy and 2-D workgroup dispatch, and `binary` ties them together with zero CPU readbacks.

## Common mistakes

- **Forgetting 0-D normalization in `_pack_strided_meta`** (`meta_forgets_0d_normalization`): packing `ndim = 0` or `size = 0` causes 0-D binary ops to write nothing.
- **Skipping the `_MAX_DIMS` check** (`meta_allows_more_than_8_dims`): silently truncates or overflows the 8-element WGSL struct arrays instead of raising `ValueError`.
- **Binding aliased read and write buffers directly** (`dispatch_no_aliasing_copy`): triggers WebGPU's `GPUValidationError` ("Attempted to use Buffer with conflicting usages") on `x.add_(x)` and overlapping slice writes.
- **Forgetting to increment `self.dispatches`** (`dispatch_forgets_dispatches_counter`): breaks GPU dispatch telemetry checked by tests and later training lessons.
- **Using floor division `count // 64` for workgroup count** (`dispatch_wrong_workgroup_rounding`): silently skips the last `count % 64` elements whenever `count` is not a multiple of 64.
- **Not caching compiled pipelines in `self._pipelines`** (`pipeline_never_cached`): recompiles the WGSL shader on every dispatch, growing latency by orders of magnitude and re-invoking `source_fn`.
- **Using raw WGSL `max`/`min` on `float32`** (`binary_max_drops_nan`): suppresses `NaN` operands (returning `1.0` for `max(NaN, 1.0)` on Metal) instead of propagating `NaN` like PyTorch.
- **Indexing buffers linearly instead of decoding strides** (`binary_ignores_strides`): fails on any broadcast, transposed, or stepped view.
- **Ignoring view offsets `M.dst_off`, `M.a_off`, `M.b_off`** (`binary_ignores_offsets`): reads or writes from index `0` on any sliced view.
- **Dropping the `base == 1` and `base == -1` cases in integer `pow` with negative exponents** (`binary_int_pow_wrong_neg_exp`): returns `0` for `(-1) ** -3` instead of `-1`.
- **Importing a forbidden library** (`uses_torch`): violates the backend constraint.

## Complexity

Packing metadata takes $O(\text{ndim})$ time and writes $4(2 + k + 8(1 + k))$ bytes (148 bytes for a 3-view binary op). Shader compilation happens once per `(op, dtype)` pair and is amortized to $O(1)$ cache lookups afterward. Each dispatch launches $\lceil N / 64 \rceil$ workgroups performing $O(\text{ndim})$ integer divisions per element in parallel across GPU cores, with $O(N)$ GPU-side copy bandwidth only when a read buffer aliases `dst.buffer`.

## In the wild

The W3C WebGPU specification enforces exclusive writable storage buffer usage within each compute pass (Section 10.2, Programmable Pass Encoders / buffer usage scope): a `GPUBuffer` bound as `storage` (`read_write`) cannot simultaneously be bound as `read-only-storage` in the same pass, which `wgpu-core` rejects at `CommandEncoder.finish()` with `GPUValidationError`. Likewise, `GPUSupportedLimits.maxComputeWorkgroupsPerDimension` guarantees a minimum of `65535` per axis, so real engines either fold workgroups across `(x, y)` or use grid-stride loops.

**The same.** PyTorch's Metal (MPS) and CUDA elementwise dispatchers (`TensorIterator` + dynamic kernel codegen / NVRTC / Metal library caching) cache compiled pipelines by operation and dtype and compute strided addresses per thread from a small packed metadata struct.

**Different.** Production engines specialize contiguous 1-D kernels (avoiding integer division/modulo in the inner loop) and use fast reciprocal-multiplication "magic dividers" (`IntDivider` in PyTorch CUDA) for strided indexing, whereas `WebGPUDevice` keeps one clean general strided odometer shader per `(op, dtype)` so all layouts work from a single template.

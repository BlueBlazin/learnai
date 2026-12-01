## The idea

Once `_pack_strided_meta`, `_get_pipeline`, and `_dispatch` exist, implementing the remaining elementwise kernels of `dyad`'s device contract reduces to four compact WGSL shader templates:

1. **`fill` (`_wgsl_fill_source`, `WebGPUDevice.fill`).** Passes `read_buffers = ()` so `@binding(0)` is `O` and `@binding(1)` is `M`. Appending the 4-byte packed fill scalar directly onto `_pack_strided_meta(dst.shape, (dst,))` delivers `M.val` in the same storage struct with no extra buffer allocation.
2. **`copy` (`_wgsl_copy_source`, `WebGPUDevice.copy`).** Generates a specialized cast expression for each of the 9 `(dst_dtype, src_dtype)` pairs (`v`, `select(0u, 1u, is_nan_f32(v) || (v != 0.0))`, `select(0u, 1u, v != 0)`, `f32(v)`, or `i32(v)`) and keys the pipeline cache by `("copy", dst_dt.name, src_dt.name)`. Because `_dispatch` snapshots aliased read buffers on the GPU, overlapping copies like `x[1:6] <- x[0:5]` stay race-free automatically.
3. **`unary` (`_wgsl_unary_source`, `WebGPUDevice.unary`).** Interpolates all 9 unary expressions into one strided 1-input/1-output template, using `_WGSL_HELPERS` (`safe_exp`, `safe_log`, `safe_sqrt`, `safe_tanh`, `is_nan_f32`) so `tanh(100.0)` returns `1.0` instead of Apple Metal's `NaN`, and outputting `"u32"` (`0u`/`1u`) for `isnan` and `logical_not`.
4. **`where` (`_wgsl_where_source`, `WebGPUDevice.where`).** Binds `(C, A, B, O, M)` at bindings `0..4`, decodes all four strided offsets in one odometer loop, and applies WGSL's `select(B[pb], A[pa], C[pc] != 0u)` (false branch first, true branch second).

## Reference solution (Python)

```python
def fill(self, dst, value):
    if 0 in dst.shape:
        return
    count = math.prod(dst.shape) if dst.shape else 1
    dtype = dst.buffer.dtype
    cast = dtype.python_type
    coerced = (1 if cast(value) else 0) if dtype is dd.bool else cast(value)
    val_bytes = array.array(_WGPU_FMT[dtype], [coerced]).tobytes()
    meta = _pack_strided_meta(dst.shape, (dst,)) + val_bytes
    pipe = self._get_pipeline(("fill", dtype.name), lambda: _wgsl_fill_source(dtype))
    self._dispatch(pipe, (), dst.buffer, meta, count)


def copy(self, dst, src):
    if 0 in dst.shape:
        return
    count = math.prod(dst.shape) if dst.shape else 1
    dst_dt, src_dt = dst.buffer.dtype, src.buffer.dtype
    pipe = self._get_pipeline(
        ("copy", dst_dt.name, src_dt.name),
        lambda: _wgsl_copy_source(dst_dt, src_dt),
    )
    meta = _pack_strided_meta(dst.shape, (dst, src))
    self._dispatch(pipe, (src.buffer,), dst.buffer, meta, count)
```

`unary` and `where` follow the exact same 6-line pattern: return on empty `dst.shape`, compute `count`, look up the cached pipeline via `_get_pipeline`, pack view metadata with `_pack_strided_meta`, and call `_dispatch`.

## Common mistakes

- **Swapping `select` operands in `_wgsl_where_source`** (`where_swaps_select_args`): writing `select(A[pa], B[pb], C[pc] != 0u)` inverts every `where` result because WGSL's `select(f, t, cond)` takes the false value first.
- **Using raw WGSL `tanh(v)` instead of `safe_tanh(v)`** (`unary_raw_tanh_nan_overflow`): on Apple Metal, `tanh(100.0)` overflows internally and returns `NaN` instead of `1.0`.
- **Returning `0u` for `isnan` on `float32`** (`unary_isnan_always_false`): misses `NaN` entries in `float32` tensors.
- **Using `-v` instead of `~v` for `bitwise_not`** (`unary_bitwise_not_uses_neg`): off by 1 in two's complement (`~0 == -1`, not `0`).
- **Falling through to `u32(v)` when casting to `dd.bool`** (`copy_to_bool_uses_raw_u32_cast`): truncates fractional floats like `0.5` and negative floats like `-1.7` to `0u` (`False`) instead of mapping any non-zero or `NaN` value to `1u` (`True`).
- **Keying the `copy` pipeline cache by `dst_dt` alone** (`copy_cache_key_ignores_src_dtype`): reuses a `float32 -> float32` copy shader for `int64 -> float32`, reinterpreting raw `i32` bit patterns as `f32`!
- **Ignoring `M.dst_off` in `_wgsl_fill_source`** (`fill_ignores_dst_offset`): overwrites from index `0` instead of the slice offset.
- **Packing `fill` scalar with float format `"f"` regardless of `dtype`** (`fill_packs_float_for_all_dtypes`): writes IEEE-754 float bits into `int64` and `bool` buffers.
- **Skipping `_get_pipeline` in `unary`** (`unary_not_cached`): recompiles the shader on every unary call instead of reusing `self._pipelines`.
- **Importing a forbidden library** (`uses_torch`): violates the backend constraint.

## Complexity

Each template compiles once per `(op, dtype)` (or `(dst_dtype, src_dtype)`) signature and caches its `GPUComputePipeline` in `self._pipelines`. Every dispatch runs in $O(\text{ndim})$ integer arithmetic per thread across $\lceil N / 64 \rceil$ workgroups in parallel with $O(1)$ metadata overhead and `0` host readbacks.

## In the wild

In W3C WGSL 1.0 (Section 17.3, Logical Built-in Functions), `select(f: T, t: T, cond: bool) -> T` intentionally matches SPIR-V `OpSelect` / HLSL / GLSL `mix(x, y, a)` conventions (returning `f` when `cond` is false and `t` when `cond` is true), which catches engineers coming from C's `cond ? a : b` or NumPy's `np.where(cond, a, b)`. On Apple Metal, `metal::tanh(100.0f)` can produce `NaN` under fast-math evaluation of `(e^x - e^-x) / (e^x + e^-x)`, which is why Metal ML backends (including PyTorch's MPS shader library in `aten/src/ATen/native/mps/kernels/`) clamp large-magnitude inputs before calling hardware hyperbolic functions.

**The same.** Both `WebGPUDevice` and PyTorch's MPS backend generate typed shaders from templates, cache compiled pipeline states keyed by operation and operand dtypes, and execute multi-op expressions asynchronously on the GPU queue with zero CPU synchronization until an explicit readback.

**Different.** PyTorch's TorchInductor and MLX fuse chains like `(x.tanh() + x.exp()).abs()` into a single generated GPU kernel so intermediate tensors never round-trip through global VRAM, whereas `WebGPUDevice` dispatches one cached kernel per primitive op so each kernel matches `dyad`'s fixed device contract directly.

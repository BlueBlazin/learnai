After this lesson your `"webgpu"` backend runs real WGSL compute shaders on the GPU for all 19 binary operations (arithmetic, `pow`, `maximum`/`minimum`, comparisons, logical, and bitwise) over arbitrary strided, offset, broadcast, and in-place aliased tensors with zero CPU readbacks during execution. This is the second lesson of the WebGPU backend group.

## What is already in your file

Your file already holds the complete `WebGPUDevice` memory layer (`_WGPU_FMT`, `_WGPU_TYPE`, `WebGPUBuffer`, `_ensure_device`, `allocate`, `upload`, `download`, `read`, `write`, `reset_stats`, and `self._pipelines`, `self.dispatches`, `self.readbacks`) and imports `math`, `numpy as np`, `wgpu`, and `dyad as dd` (import standard library modules such as `array` and `struct` if your chain-seeded file does not already have them). This lesson adds three given definitions:

- `_MAX_DIMS = 8`: maximum tensor rank supported by the fixed-size WGSL metadata arrays.
- `_WORKGROUP_SIZE = 64`: threads per compute workgroup (`@workgroup_size(64)`).
- `_WGSL_HELPERS`: a string of WGSL helper functions ready to prepend to shader source (`is_nan_f32`, `fmax_nan`, `fmin_nan`, `safe_tanh`, `safe_log`, `safe_sqrt`, `safe_exp`, `safe_div`, `safe_pow_f32`, `ipow`).

Search for `# ---- backend-webgpu-binary ----`: your stubs sit in two places (three module-level helpers `_pack_strided_meta`, `_wgsl_binary_expr`, `_wgsl_binary_source`, and three `WebGPUDevice` methods `_get_pipeline`, `_dispatch`, `binary`).

## Mental model

On the CPU, a strided kernel walks coordinates sequentially. On a GPU, thousands of threads run in parallel and each thread computes one output element from its global thread index `i`.

Five mechanisms work together:

1. **Packed `Meta` struct (`_pack_strided_meta`).** WGSL storage structs need fixed-size arrays, so we pack `ndim`, `size`, every view's `offset`, the 8-element padded `shape`, and each view's 8-element padded `strides` into little-endian `u32` words. Normalizing 0-D scalars (`shape == ()`) to `ndim = 1`, `size = 1`, `shape = (1,)`, `strides = (0,)` handles 0-D through 8-D tensors in one loop.
2. **Thread odometer.** Thread `i` exits early if `i >= M.size` (workgroups round up to multiples of 64), then decodes coordinates right to left (`d = ndim - 1` down to `0`): take `k = rem % shape[d]`, divide `rem /= shape[d]`, and add `k * stride[d]` to `pd`, `pa`, and `pb`. Broadcast axes (`stride == 0`) add `0` automatically.
3. **2-D workgroup grid.** WebGPU's `maxComputeWorkgroupsPerDimension` baseline is `65535`. Using `wg = (count + 63) // 64` and grid `(wg, 1)` (or `(65535, (wg + 65534) // 65535)` when `wg > 65535`), each thread recovers `i = gid.x + gid.y * nwg.x * 64u`.
4. **Pipeline cache (`_get_pipeline`).** Shader compilation takes milliseconds, so `self._pipelines` caches compiled `GPUComputePipeline` objects by key and reuses them across calls.
5. **GPU-side aliasing snapshots (`_dispatch`).** WebGPU forbids binding one `GPUBuffer` as both `read` and `read_write` in the same compute pass (e.g. `x.add_(x)` or `x[::2].mul_(x[1::2])`). Before starting the pass, `_dispatch` copies any read buffer matching `write_buffer.gpu_buffer` into a temporary `STORAGE | COPY_DST` buffer via `encoder.copy_buffer_to_buffer` on the GPU, avoiding validation errors and CPU stalls.

![An aliased read buffer copies on the GPU before the compute pass; each thread decodes flat index i right to left through Meta into strided offsets.](assets/webgpu-strided-dispatch.svg)

> [!CHECK Suppose you call `x.add_(x)` on a 1-D WebGPU tensor `x` of length 100. How many workgroups are dispatched, how many temporary GPU copy buffers are created in `_dispatch`, and why is `dev.readbacks` still `0`?]
> Ceiling division gives `(100 + 63) // 64 = 2` workgroups (128 threads total, with threads `100..127` returning early at `i >= M.size`). Both `a.buffer` and `b.buffer` alias `dst.buffer`, so `_dispatch` copies `x`'s GPU buffer once (reusing that snapshot for both read bindings) via `encoder.copy_buffer_to_buffer` entirely on the GPU, keeping `dev.readbacks == 0`.

## Specification

Implement `_pack_strided_meta`, `_wgsl_binary_expr`, `_wgsl_binary_source`, and `WebGPUDevice._get_pipeline`, `_dispatch`, and `binary`. Keep the exact names and signatures of `_pack_strided_meta`, `_get_pipeline`, and `_dispatch`: later lessons in this chain call them directly.

### `_pack_strided_meta(shape, views)`

- Raise `ValueError` if `len(shape) > _MAX_DIMS` (`8`).
- If `shape` is empty (`()`), normalize to `ndim = 1`, `size = 1`, `norm_shape = (1,)`, and `norm_strides = [(0,) for _ in views]`. Otherwise `ndim = len(shape)`, `size = math.prod(shape)`, `norm_shape = shape`, and `norm_strides = [v.strides for v in views]`.
- Pack as little-endian unsigned 32-bit integers (`<...I`): `[ndim, size]`, followed by each view's `offset` in order, followed by `norm_shape` right-padded with zeros to length `_MAX_DIMS`, followed by each view's `norm_strides` right-padded with zeros to length `_MAX_DIMS`.

### `_wgsl_binary_expr(op, dtype)`

- Return `(out_wgsl_type, expr)` for operands `va` and `vb` of WGSL type `_WGPU_TYPE[dtype]` across all 19 `dyad` binary operations:
  - `add`, `sub`, `mul`: `+`, `-`, `*` in input type.
  - `div`: `safe_div(va, vb)` in input type.
  - `pow`: `safe_pow_f32(va, vb)` for `dd.float32`, `ipow(va, vb)` for `dd.int64`, `select(1u, va, vb != 0u)` for `dd.bool`.
  - `maximum`, `minimum`: `fmax_nan`/`fmin_nan` for `dd.float32` (propagating `NaN`, unlike WGSL's built-in `max`/`min`), `max`/`min` otherwise.
  - Comparisons `eq`, `ne`, `lt`, `le`, `gt`, `ge`: output type `"u32"` (`0u` or `1u`), guarding `float32` `NaN` with `is_nan_f32` (`ne` is true when either operand is `NaN`; all others are false).
  - Logical `logical_and`, `logical_or`, `logical_xor`: output type `"u32"` combining `(va != 0u)` and `(vb != 0u)`.
  - Bitwise `bitwise_and`, `bitwise_or`, `bitwise_xor`: `&`, `|`, `^` in input type.
- Raise `ValueError` for an unknown `op`.

### `_wgsl_binary_source(op, dtype)`

- Return a valid WGSL compute shader string using `_WGSL_HELPERS`, `struct Meta` matching `_pack_strided_meta(shape, (dst, a, b))`, `@group(0)` bindings `0: A (read)`, `1: B (read)`, `2: O (read_write)`, `3: M (read Meta)`, `@compute @workgroup_size(64)` entry point `main`, 2-D linear thread index, `i >= M.size` guard, right-to-left strided offset loop, and `O[pd] = <expr>`.

### `WebGPUDevice._get_pipeline(self, key, source_fn)`

- Return `self._pipelines[key]` if present without calling `source_fn`.
- Otherwise acquire the GPU device via `_ensure_device()`, compile `source_fn()` with `create_shader_module`, create a compute pipeline (`layout="auto"`, entry point `"main"`), cache it under `self._pipelines[key]`, and return it.

### `WebGPUDevice._dispatch(self, pipeline, read_buffers, write_buffer, meta_bytes, count)`

- Return immediately if `count == 0` without incrementing `self.dispatches`.
- Upload `meta_bytes` into a `wgpu.BufferUsage.STORAGE` buffer.
- On a new command encoder, check every `buf` in `read_buffers`: whenever `buf.gpu_buffer is write_buffer.gpu_buffer`, create (once per aliased buffer) a temporary buffer of size `gpu.size` with usage `STORAGE | COPY_DST` and record `encoder.copy_buffer_to_buffer(gpu, 0, tmp, 0, gpu.size)` before beginning the compute pass.
- Build a `@group(0)` bind group in order `[*bound_reads, write_buffer.gpu_buffer, meta_buf]` using `pipeline.get_bind_group_layout(0)`.
- Compute `wg = (count + _WORKGROUP_SIZE - 1) // _WORKGROUP_SIZE`, split across `(gx, gy)` with `gx <= 65535`, run the compute pass, submit `[encoder.finish()]`, and increment `self.dispatches += 1`.

### `WebGPUDevice.binary(self, op, dst, a, b)`

- Return immediately if `0 in dst.shape`.
- Compute `count = math.prod(dst.shape) if dst.shape else 1` and `dtype = a.buffer.dtype`.
- Obtain the cached pipeline via `_get_pipeline(("binary", op, dtype.name), lambda: _wgsl_binary_source(op, dtype))`, pack metadata with `_pack_strided_meta(dst.shape, (dst, a, b))`, and call `_dispatch(pipe, (a.buffer, b.buffer), dst.buffer, meta, count)`.

### Verification summary

| what is verified | how the suite checks it |
|---|---|
| `_pack_strided_meta` and `_wgsl_binary_expr` | Exact 37-word layout, 0-D normalization, 8-D max, 9-D `ValueError`, unknown `op` `ValueError` |
| All 19 binary ops | Exact parity vs PyTorch 2.15 on `float32` (including `NaN`/`inf`/`-0.0`/`pow`/`maximum`), `int64` (`pow` negative exponents, bitwise), and `bool` |
| Strided, broadcast, and aliasing | Permuted/stepped/offset views, `x.add_(x)`, strided overlapping `x[::2].mul_(x[1::2])`, shifted self-overlap, 0-D, empty, tail sizes (`1, 63, 64, 65, 130`) |
| Pipeline caching and dispatch accounting | `source_fn` called once per key, `len(dev._pipelines)` stable, exact `dev.dispatches`, `0` readbacks during compute |

## Example

1. **Metadata packing:** For `shape = (2, 3)` and views `vd` (offset `0`, strides `(3, 1)`), `va` (offset `2`, strides `(6, 2)`), `vb` (offset `1`, strides `(0, 1)`), `_pack_strided_meta((2, 3), (vd, va, vb))` packs `37` little-endian `u32` words (`148` bytes): header `(2, 6, 0, 2, 1)`, `shape = (2, 3, 0, 0, 0, 0, 0, 0)`, `dst_str = (3, 1, 0, ...)`, `a_str = (6, 2, 0, ...)`, `b_str = (0, 1, 0, ...)`.
2. **Broadcast addition and comparison:** With `a = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]` and `b = [10.0, 20.0, 30.0]` on `"webgpu"`, `a + b` produces `[[11.0, 22.0, 33.0], [14.0, 25.0, 36.0]]` and `a > 2.5` produces `[[False, False, True], [True, True, True]]`.
3. **In-place aliasing:** With `x = [1.0, 2.0, 3.0, 4.0]` on `"webgpu"`, `x.add_(x)` snapshots `x` on the GPU and produces `[2.0, 4.0, 6.0, 8.0]` with `0` CPU readbacks.

## Constraints

- Keep `_pack_strided_meta`, `WebGPUDevice._get_pipeline`, and `WebGPUDevice._dispatch` with their exact names, signatures, and binding order for later lessons.
- `WebGPUDevice.binary` must cache compiled pipelines in `self._pipelines` and perform `0` CPU readbacks.
- No PyTorch, JAX, MLX, or TensorFlow in your file.

## Why this matters

Every GPU tensor runtime (PyTorch's Metal/CUDA elementwise kernels, Triton, WebGPU ML engines like Burn and ONNX Runtime Web) faces the same three engineering constraints you just solved: passing arbitrary strided tensor metadata into fixed-signature shaders, compiling and caching shader pipelines by `(op, dtype)`, and avoiding read/write storage buffer hazards on in-place and aliased views without stalling the CPU.

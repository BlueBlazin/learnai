After this lesson `dyad` has a `"webgpu"` device backed by real GPU storage buffers through `wgpu`, supporting tensor allocation, host-to-GPU upload, GPU-to-host readback, single-element reads and writes, dtype enforcement (refusing `float64`), readback counting, and cross-device `.to("python")` transfers without changing `dyad`. This is the first lesson of the WebGPU backend group.

## What is already in your file

Your file already holds the complete NumPy backend (`NumpyDevice` and `FastNumpyDevice`) and imports `math`, `numpy as np`, `wgpu`, and `dyad as dd` (standard library modules such as `array` or `struct` are available to import). This lesson adds seven given definitions:

- `_WGPU_FMT`: maps `dd.float32 -> "f"`, `dd.int64 -> "i"`, and `dd.bool -> "I"` (all 4-byte native-endian scalar codes).
- `_WGPU_TYPE`: maps `dd.float32 -> "f32"`, `dd.int64 -> "i32"`, and `dd.bool -> "u32"` (for WGSL shaders in later lessons).
- `webgpu_available()`: probes whether a WebGPU adapter can be requested on this host.
- `WebGPUBuffer(gpu_buffer, size, dtype)`: lightweight handle wrapping a `wgpu.GPUBuffer`, its logical element count `size`, and its `dd.DType`.
- `WebGPUDevice`: declares `name = "webgpu"` and `dtypes = (dd.float32, dd.int64, dd.bool)`, defines `__init__(self, adapter=None, device=None)` (initializing `_adapter`, `_device`, `_pipelines = {}`, `readbacks = 0`, and `dispatches = 0`) and `reset_stats(self)` (resetting `readbacks` and `dispatches` to `0`).
- `webgpu_device = dd.register_device(WebGPUDevice())`: registers `"webgpu"` with `dyad` at import time.

Search for `# ---- backend-webgpu-memory ----`: `name = "webgpu"` and `dtypes = (dd.float32, dd.int64, dd.bool)` are already set on `WebGPUDevice`, and your six method stubs are `_ensure_device`, `allocate`, `upload`, `download`, `read`, and `write`.

## Mental model

A GPU has its own memory space and its own numeric type system. Unlike a NumPy array that lives in host RAM and can be indexed directly from Python, every byte in a WebGPU buffer lives in GPU memory managed by a logical `GPUDevice`.

Four hardware rules shape this memory layer:

1. **Lazy device acquisition (`_ensure_device`).** Requesting a WebGPU adapter and logical device is expensive and must not happen at import time (for example on hosts without a GPU). Store `self._adapter` and `self._device` on the first operation that touches the GPU, preferring `"high-performance"` and falling back to the default adapter if none matches, then caching the logical `GPUDevice`.
2. **Every element is 4 bytes, and `float64` is absent.** WGSL 1.0 has no 64-bit floating-point type (`f64`), just as Apple Metal and PyTorch's MPS backend omit `float64`. `WebGPUDevice` therefore supports only `(dd.float32, dd.int64, dd.bool)`: `float32` packs as 4-byte `f32`, `int64` packs as 4-byte signed `i32` (values outside signed 32-bit range raise `OverflowError`), and `bool` packs as 4-byte `u32` (`0` or `1`, because WGSL forbids `bool` in host-shareable storage buffers). Element index `position` always starts at byte offset `position * 4`.
3. **Explicit buffer usage flags and minimum size.** WebGPU requires declaring how a buffer will be used at creation time. Every tensor buffer needs `STORAGE | COPY_SRC | COPY_DST` so compute shaders can read and write it, `queue.write_buffer` can update it, and `queue.read_buffer` or GPU-to-GPU copies can read from it. WebGPU also forbids zero-byte storage bindings, so an empty tensor (`n == 0`) still allocates a 4-byte `GPUBuffer` while recording `WebGPUBuffer.size == 0`.
4. **Readbacks are synchronization stalls.** `queue.write_buffer` and `create_buffer_with_data` enqueue host-to-GPU transfers asynchronously without blocking Python. By contrast, `queue.read_buffer` forces the CPU to wait for the GPU queue to drain and copies bytes back across the bus. Tracking `self.readbacks` on every GPU-to-host read makes those stalls visible.

![Host Python values pack into 4-byte little-endian buffers for GPU allocation, upload, and write; download and read pull bytes back and increment readbacks.](assets/gpu-buffer-lifecycle.svg)

> [!CHECK Suppose you allocate an empty tensor with `buf = dev.allocate(0, dd.float32)` and immediately call `dev.download(buf)`. What byte size does `buf.gpu_buffer` have, what does `download(buf)` return, and what is `dev.readbacks` afterward?]
> `buf.gpu_buffer.size` is at least `4` bytes (because WebGPU requires non-zero storage buffer sizes) while `buf.size == 0`. `download(buf)` returns `[]` immediately without calling `queue.read_buffer`, so `dev.readbacks` stays `0`.

## Specification

Implement the six memory methods on `WebGPUDevice` (`name = "webgpu"` and `dtypes = (dd.float32, dd.int64, dd.bool)` are already set on the class). Keep `_ensure_device` with its exact name and signature: later lessons in this chain call it directly.

### `WebGPUDevice._ensure_device(self)`

- If `self._device` is already set, return it without requesting a new adapter or device.
- Otherwise, if `self._adapter` is `None`, call `wgpu.gpu.request_adapter_sync(power_preference="high-performance")`; if that returns `None`, fall back to `wgpu.gpu.request_adapter_sync()`. If still `None`, raise `RuntimeError`.
- Cache `self._adapter` and call `self._adapter.request_device_sync()`, caching and returning `self._device`.

### `WebGPUDevice.allocate(self, n, dtype)`

- Acquire the logical device via `_ensure_device()`.
- Create a zero-filled `GPUBuffer` of size `max(4, n * 4)` bytes with usage `wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC | wgpu.BufferUsage.COPY_DST`.
- Return `WebGPUBuffer(gpu_buf, n, dtype)`.

### `WebGPUDevice.upload(self, values, dtype)`

- Acquire the logical device via `_ensure_device()`.
- Cast every element of `values` through `dtype.python_type` and pack 4 bytes per element using `_WGPU_FMT[dtype]`:
  - `dd.float32`: 32-bit float (`"f"`); finite floats above float32 range overflow to `inf` without raising.
  - `dd.int64`: signed 32-bit integer (`"i"`); floats truncate toward zero via `int(v)`, and values outside $[-2^{31}, 2^{31} - 1]$ raise `OverflowError`.
  - `dd.bool`: unsigned 32-bit integer (`"I"`) storing `1` if `bool(v)` is true (including negative numbers and `NaN`) else `0` (`0.0`, `-0.0`, `0`, `False`).
- If `values` is empty, upload 4 zero bytes (`b"\x00\x00\x00\x00"`) so the GPU buffer has size 4 while `WebGPUBuffer.size` is `0`.
- Create the buffer with `create_buffer_with_data` and usage `STORAGE | COPY_SRC | COPY_DST`, and return `WebGPUBuffer(gpu_buf, len(packed), dtype)`. Does not increment `self.readbacks`.

### `WebGPUDevice.download(self, buffer)`

- If `buffer.size == 0`, return `[]` immediately without calling `queue.read_buffer` and without incrementing `self.readbacks`.
- Otherwise increment `self.readbacks` by `1`, read `buffer.size * 4` bytes starting at byte offset `0` via `dev.queue.read_buffer`, unpack with `_WGPU_FMT[buffer.dtype]`, and return a flat Python `list` of **native Python** `float`, `int`, or `bool` values (`v != 0` for `dd.bool`).

### `WebGPUDevice.read(self, buffer, position)`

- Increment `self.readbacks` by `1`, read 4 bytes at byte offset `position * 4` via `dev.queue.read_buffer`, unpack with `_WGPU_FMT[buffer.dtype]`, and return a single native Python `float`, `int`, or `bool` (`val != 0` for `dd.bool`).

### `WebGPUDevice.write(self, buffer, position, value)`

- Cast `value` using `buffer.dtype.python_type` (with the same `bool` `0`/`1`, `int` truncation/`OverflowError`, and `float32` rounding rules as `upload`), pack 4 bytes with `_WGPU_FMT[buffer.dtype]`, and write them at byte offset `position * 4` via `dev.queue.write_buffer`. Does not increment `self.readbacks`.

### Verification summary

| what is verified | how the suite checks it |
|---|---|
| Registration and supported dtypes | `dd.device("webgpu")`, `supports(float32/int64/bool)`, `float64` rejected with `TypeError` |
| Allocation and empty buffers | Zero-fill, `WebGPUBuffer` attributes, `STORAGE \| COPY_SRC \| COPY_DST`, 4-byte min GPU size, 0 readbacks on empty `download` |
| `upload`, `download`, `read`, `write` | All 3 dtypes, float32 rounding/`NaN`/`inf`, int32 bounds/`OverflowError`, bool truthiness (`-1.0`/`NaN -> True`), native Python types |
| Readback accounting and `dyad` integration | Exact `dev.readbacks` increments, `_ensure_device` caching, `dd.tensor(..., device="webgpu").to("python")` and `.item()` round-trips |

## Example

1. **Allocate and download:** `z = dev.allocate(4, dd.float32)` -> `dev.download(z)` returns `[0.0, 0.0, 0.0, 0.0]` and sets `dev.readbacks == 1`.
2. **Upload, point read, point write:** `b = dev.upload([0.1, -2.5, 3.0], dd.float32)` -> `dev.download(b)` returns `[0.10000000149011612, -2.5, 3.0]`, `dev.read(b, 1)` returns `-2.5`, `dev.write(b, 1, 7.25)` leaves `readbacks` unchanged, and `dev.download(b)` returns `[0.10000000149011612, 7.25, 3.0]`.
3. **Integer and bool packing:** `dev.upload([-2.9, 2.9, 0.0], dd.int64)` downloads as `[-2, 2, 0]`; `dev.upload([0.0, -0.0, -1.0, float("nan")], dd.bool)` downloads as `[False, False, True, True]`.
4. **Cross-device tensor round-trip:** `t = dd.tensor([[1.5, -2.25], [0.0, 4.0]], dtype=dd.float32, device="webgpu")` followed by `t.to("python").tolist()` returns `[[1.5, -2.25], [0.0, 4.0]]` with `1` readback.

## Constraints

- `WebGPUDevice.dtypes` must be `(dd.float32, dd.int64, dd.bool)`; `float64` must not be supported.
- Every allocated or uploaded `WebGPUBuffer` must use `STORAGE | COPY_SRC | COPY_DST` and have at least 4 bytes on the GPU.
- `download` and `read` must return native Python `float`, `int`, and `bool` values (`type(v) is bool` for `dd.bool`), and increment `self.readbacks` on every non-empty GPU read.
- Keep `_ensure_device(self)` intact for later lessons.
- No PyTorch, JAX, MLX, or TensorFlow in your file.

## Why this matters

Every GPU tensor framework manages the same host-device boundary before executing a single shader. PyTorch's MPS backend on Apple Silicon rejects `float64` with `TypeError` for the same hardware reason WebGPU omits `f64`, and its CUDA and MPS allocators track device buffers separately from host memory so explicit `.cpu()` or `.item()` calls are the only points that trigger expensive GPU-to-host synchronization stalls.

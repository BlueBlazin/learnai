## The idea

Before any compute shader can run, a GPU backend needs a clean memory layer across the host-device boundary. `WebGPUDevice` implements the five memory primitives of `dyad`'s `Device` contract (`allocate`, `upload`, `download`, `read`, `write`) plus lazy device initialization (`_ensure_device`) under four WebGPU rules:

1. **Lazy adapter and device initialization.** Importing the module must not fail on hosts without a GPU or pay initialization cost until a GPU tensor is created. `_ensure_device` requests a `"high-performance"` adapter (falling back to the default adapter), creates one logical `GPUDevice`, and caches both on the `WebGPUDevice` instance.
2. **Uniform 4-byte element layout without `float64`.** WGSL 1.0 storage buffers have no 64-bit float type (`f64`) and cannot store `bool` directly in host-shareable buffers. `WebGPUDevice.dtypes` exposes `(dd.float32, dd.int64, dd.bool)` packed as 4-byte `f32` (`"f"`), signed 32-bit `i32` (`"i"`), and unsigned 32-bit `u32` (`"I"`, storing `0` or `1`). Every element index `p` maps directly to byte offset `p * 4`.
3. **Full storage/copy usage and a 4-byte floor.** Every `GPUBuffer` is created with `STORAGE | COPY_SRC | COPY_DST` so compute passes, `queue.write_buffer`, `queue.read_buffer`, and GPU-to-GPU aliasing copies all succeed. Empty buffers (`size == 0`) still allocate 4 bytes on the GPU while preserving `WebGPUBuffer.size == 0`.
4. **Explicit readback accounting.** Host-to-GPU calls (`allocate`, `upload`, `write`) are fire-and-forget queue submissions (`readbacks` unchanged). GPU-to-host calls (`download` on non-empty buffers and `read`) stall the CPU until the GPU finishes and copy bytes back, incrementing `self.readbacks += 1`.

## Reference solution (Python)

```python
class WebGPUDevice(dd.Device):
    name = "webgpu"
    dtypes = (dd.float32, dd.int64, dd.bool)

    def _ensure_device(self):
        if self._device is not None:
            return self._device
        if self._adapter is None:
            adapter = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
            if adapter is None:
                adapter = wgpu.gpu.request_adapter_sync()
            if adapter is None:
                raise RuntimeError("no WebGPU adapter available")
            self._adapter = adapter
        self._device = self._adapter.request_device_sync()
        return self._device

    def allocate(self, n, dtype):
        dev = self._ensure_device()
        usage = (
            wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC | wgpu.BufferUsage.COPY_DST
        )
        byte_size = max(4, n * 4)
        gpu_buf = dev.create_buffer(size=byte_size, usage=usage)
        return WebGPUBuffer(gpu_buf, n, dtype)

    def upload(self, values, dtype):
        dev = self._ensure_device()
        cast = dtype.python_type
        fmt = _WGPU_FMT[dtype]
        if dtype is dd.bool:
            packed = array.array(fmt, (1 if cast(v) else 0 for v in values))
        else:
            packed = array.array(fmt, (cast(v) for v in values))
        raw = packed.tobytes() or b"\x00\x00\x00\x00"
        usage = (
            wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC | wgpu.BufferUsage.COPY_DST
        )
        gpu_buf = dev.create_buffer_with_data(data=raw, usage=usage)
        return WebGPUBuffer(gpu_buf, len(packed), dtype)

    def download(self, buffer):
        if buffer.size == 0:
            return []
        dev = self._ensure_device()
        self.readbacks += 1
        raw = dev.queue.read_buffer(buffer.gpu_buffer, 0, buffer.size * 4)
        values = raw.cast(_WGPU_FMT[buffer.dtype]).tolist()
        if buffer.dtype is dd.bool:
            return [v != 0 for v in values]
        return values

    def read(self, buffer, position):
        dev = self._ensure_device()
        self.readbacks += 1
        raw = dev.queue.read_buffer(buffer.gpu_buffer, position * 4, 4)
        val = raw.cast(_WGPU_FMT[buffer.dtype])[0]
        if buffer.dtype is dd.bool:
            return val != 0
        return val

    def write(self, buffer, position, value):
        dev = self._ensure_device()
        cast = buffer.dtype.python_type
        fmt = _WGPU_FMT[buffer.dtype]
        coerced = (1 if cast(value) else 0) if buffer.dtype is dd.bool else cast(value)
        raw = array.array(fmt, [coerced]).tobytes()
        dev.queue.write_buffer(buffer.gpu_buffer, position * 4, raw)
```

## Common mistakes

- **Listing `dd.float64` in `WebGPUDevice.dtypes`** (`accepts_float64`): core WGSL 1.0 has no `f64` type; failing to reject `float64` lets unsupported allocations slip past `dyad`'s device check.
- **Allocating `n * 4` bytes without a 4-byte floor** (`allocate_zero_bytes`) or **passing empty bytes to `create_buffer_with_data`** (`upload_empty_fails`): WebGPU rejects 0-byte storage bindings and `wgpu` requires non-empty data for empty tensor buffers.
- **Omitting `COPY_SRC` from buffer usage** (`allocate_missing_copy_src`): `queue.read_buffer` fails validation when a buffer lacks `COPY_SRC`.
- **Forgetting to increment `self.readbacks`** (`download_forgets_readbacks`, `read_forgets_readbacks`): hides GPU-to-host synchronization stalls that later lessons inspect.
- **Using element index `position` instead of byte offset `position * 4`** (`read_uses_element_offset`, `write_uses_element_offset`): `wgpu`'s `read_buffer` and `write_buffer` require 4-byte-aligned byte offsets; passing an odd element index fails alignment validation, and even indices read or corrupt the wrong element.
- **Returning raw `0`/`1` integers for `dd.bool`** (`download_returns_int_for_bool`): `raw.cast("I").tolist()` yields Python `int` values, which fail `type(v) is bool` checks in `dyad`.
- **Importing a forbidden library** (`uses_torch`): violates the backend constraint.

## Complexity

`allocate`, `upload`, and `download` run in $O(n)$ time and $4 \max(1, n)$ bytes of GPU memory. `read` and `write` transfer exactly 4 bytes in $O(1)$ data size, though `read` pays a full GPU queue synchronization round-trip on every call.

## In the wild

The W3C WebGPU and WGSL 1.0 specifications define `f32`, `i32`, and `u32` as the baseline 32-bit numeric storage types and reserve `f64` out of core WebGPU because mobile and Apple Silicon GPUs lack native double-precision ALU pipelines. PyTorch 2.15's MPS backend enforces the exact same restriction on Apple Metal: calling `torch.zeros(4, dtype=torch.float64, device="mps")` raises `TypeError: Cannot convert a MPS Tensor to float64 dtype as the MPS framework doesn't support float64. Please use float32 instead.`

**The same.** Both `WebGPUDevice` and PyTorch's MPS/CUDA backends declare supported dtypes on the device, keep tensor storage opaque in device memory, and treat host readbacks (`.item()`, `.to("cpu")`) as explicit synchronizing copies.

**Different.** PyTorch maintains a caching device allocator that sub-allocates slices out of large GPU memory blocks to avoid per-tensor driver allocations, whereas `WebGPUDevice` allocates one `wgpu.GPUBuffer` per storage for simplicity and maps `dyad.int64` to 32-bit `i32` in storage because WGSL 1.0 has no 64-bit integer storage type.

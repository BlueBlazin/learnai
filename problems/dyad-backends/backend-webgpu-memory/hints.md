Start with `_ensure_device(self)` (`name = "webgpu"` and `dtypes = (dd.float32, dd.int64, dd.bool)` are already set on `WebGPUDevice`). Make `_ensure_device` lazy and idempotent: if `self._device` is already set, return it immediately; otherwise request an adapter only when `self._adapter` is `None` (preferring `"high-performance"` and falling back to no power preference), raise `RuntimeError` if no adapter exists, and cache `self._adapter.request_device_sync()` on `self._device`.

---

Every element on the GPU occupies 4 bytes (`_WGPU_FMT` maps `float32 -> "f"`, `int64 -> "i"`, and `bool -> "I"`), and WebGPU forbids zero-byte storage buffers. In `allocate(n, dtype)`, compute `max(4, n * 4)` bytes with usage `wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC | wgpu.BufferUsage.COPY_DST` and wrap the result in `WebGPUBuffer(gpu_buf, n, dtype)` so `size` still records `0` for empty tensors.

---

In `upload(values, dtype)` and `write(buffer, position, value)`, convert each value through `dtype.python_type` before packing with `array.array(_WGPU_FMT[dtype], ...)`: `array.array("f", ...)` overflows finite floats above float32 range to `inf` automatically (whereas `struct.pack("<f", ...)` raises `OverflowError` unless clamped), and `array.array("i", ...)` raises `OverflowError` outside signed 32-bit range. For `dd.bool`, map truthy values (`bool(v)`) to `1` and falsy values to `0` so they fit the unsigned `"I"` format. For `upload` on an empty sequence, pass `b"\x00\x00\x00\x00"` as the buffer bytes while storing `size=0` on `WebGPUBuffer`.

---

In `download(buffer)` and `read(buffer, position)`, remember that byte offsets and byte lengths are element counts multiplied by `4`: `read` reads `4` bytes from `position * 4`, and `download` reads `buffer.size * 4` bytes from offset `0`. Return `[]` immediately from `download` when `buffer.size == 0` without incrementing `self.readbacks`. Otherwise increment `self.readbacks += 1`, cast the returned `memoryview` with `_WGPU_FMT[buffer.dtype]`, and convert `dd.bool` entries back with `!= 0` so Python `bool` instances (not `int`) are returned.

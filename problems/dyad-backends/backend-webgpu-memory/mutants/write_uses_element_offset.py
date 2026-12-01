# BUG: write passes element index position instead of byte offset position * 4.
# ruff: noqa: F821


class WebGPUDevice(dd.Device):
    def write(self, buffer, position, value):
        dev = self._ensure_device()
        cast = buffer.dtype.python_type
        fmt = _WGPU_FMT[buffer.dtype]
        coerced = (1 if cast(value) else 0) if buffer.dtype is dd.bool else cast(value)
        raw = array.array(fmt, [coerced]).tobytes()
        dev.queue.write_buffer(buffer.gpu_buffer, position, raw)

# BUG: read passes element index position instead of byte offset position * 4.
# ruff: noqa: F821


class WebGPUDevice(dd.Device):
    def read(self, buffer, position):
        dev = self._ensure_device()
        self.readbacks += 1
        raw = dev.queue.read_buffer(buffer.gpu_buffer, position, 4)
        val = raw.cast(_WGPU_FMT[buffer.dtype])[0]
        if buffer.dtype is dd.bool:
            return val != 0
        return val

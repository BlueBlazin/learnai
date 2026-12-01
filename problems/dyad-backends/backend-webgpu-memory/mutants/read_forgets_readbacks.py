# BUG: read does not increment self.readbacks.
# ruff: noqa: F821


class WebGPUDevice(dd.Device):
    def read(self, buffer, position):
        dev = self._ensure_device()
        raw = dev.queue.read_buffer(buffer.gpu_buffer, position * 4, 4)
        val = raw.cast(_WGPU_FMT[buffer.dtype])[0]
        if buffer.dtype is dd.bool:
            return val != 0
        return val

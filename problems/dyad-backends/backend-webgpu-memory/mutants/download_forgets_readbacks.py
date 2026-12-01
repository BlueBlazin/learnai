# BUG: download does not increment self.readbacks.
# ruff: noqa: F821


class WebGPUDevice(dd.Device):
    def download(self, buffer):
        if buffer.size == 0:
            return []
        dev = self._ensure_device()
        raw = dev.queue.read_buffer(buffer.gpu_buffer, 0, buffer.size * 4)
        values = raw.cast(_WGPU_FMT[buffer.dtype]).tolist()
        if buffer.dtype is dd.bool:
            return [v != 0 for v in values]
        return values

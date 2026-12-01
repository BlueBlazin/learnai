# BUG: download returns raw 0/1 ints instead of Python bools for dd.bool buffers.
# ruff: noqa: F821


class WebGPUDevice(dd.Device):
    def download(self, buffer):
        if buffer.size == 0:
            return []
        dev = self._ensure_device()
        self.readbacks += 1
        raw = dev.queue.read_buffer(buffer.gpu_buffer, 0, buffer.size * 4)
        return raw.cast(_WGPU_FMT[buffer.dtype]).tolist()

# BUG: allocate omits wgpu.BufferUsage.COPY_SRC, breaking GPU-to-host readbacks.
# ruff: noqa: F821


class WebGPUDevice(dd.Device):
    def allocate(self, n, dtype):
        dev = self._ensure_device()
        usage = wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST
        gpu_buf = dev.create_buffer(size=max(4, n * 4), usage=usage)
        return WebGPUBuffer(gpu_buf, n, dtype)

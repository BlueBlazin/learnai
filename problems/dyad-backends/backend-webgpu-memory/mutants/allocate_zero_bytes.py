# BUG: allocate uses size = n * 4 without the 4-byte minimum floor for empty buffers.
# ruff: noqa: F821


class WebGPUDevice(dd.Device):
    def allocate(self, n, dtype):
        dev = self._ensure_device()
        usage = (
            wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC | wgpu.BufferUsage.COPY_DST
        )
        gpu_buf = dev.create_buffer(size=n * 4, usage=usage)
        return WebGPUBuffer(gpu_buf, n, dtype)

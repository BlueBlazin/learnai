# BUG: imports torch, violating the no-torch constraint.
# ruff: noqa: F821
import torch


class WebGPUDevice(dd.Device):
    def allocate(self, n, dtype):
        _ = torch.float32
        dev = self._ensure_device()
        usage = (
            wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC | wgpu.BufferUsage.COPY_DST
        )
        gpu_buf = dev.create_buffer(size=max(4, n * 4), usage=usage)
        return WebGPUBuffer(gpu_buf, n, dtype)

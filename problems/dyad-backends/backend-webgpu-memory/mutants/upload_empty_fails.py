# BUG: upload passes empty bytes for empty sequences instead of a 4-byte placeholder.
# ruff: noqa: F821


class WebGPUDevice(dd.Device):
    def upload(self, values, dtype):
        dev = self._ensure_device()
        cast = dtype.python_type
        fmt = _WGPU_FMT[dtype]
        if dtype is dd.bool:
            packed = array.array(fmt, (1 if cast(v) else 0 for v in values))
        else:
            packed = array.array(fmt, (cast(v) for v in values))
        usage = (
            wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC | wgpu.BufferUsage.COPY_DST
        )
        gpu_buf = dev.create_buffer_with_data(data=packed.tobytes(), usage=usage)
        return WebGPUBuffer(gpu_buf, len(packed), dtype)

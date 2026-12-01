# BUG: WebGPUDevice.matmul returns early when m == 0 instead of writing zeros into dst.
# ruff: noqa: F821


class WebGPUDevice(dd.Device):
    def matmul(self, dst, a, b):
        batches, n, m = a.shape
        p = b.shape[2]
        total = batches * n * p
        if total == 0 or m == 0:
            return
        dtype = a.buffer.dtype
        meta = struct.pack(
            "<17I",
            batches,
            n,
            m,
            p,
            total,
            dst.offset,
            a.offset,
            b.offset,
            *dst.strides,
            *a.strides,
            *b.strides,
        )
        pipe = self._get_pipeline(("matmul", dtype.name), lambda: _wgsl_matmul_source(dtype))
        self._dispatch(pipe, (a.buffer, b.buffer), dst.buffer, meta, total)

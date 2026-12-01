# BUG: WebGPUDevice.copy keys the pipeline cache by dst_dt alone, colliding across different src_dt casts.
# ruff: noqa: F821


class WebGPUDevice(dd.Device):
    def copy(self, dst, src):
        if 0 in dst.shape:
            return
        count = math.prod(dst.shape) if dst.shape else 1
        dst_dt, src_dt = dst.buffer.dtype, src.buffer.dtype
        pipe = self._get_pipeline(
            ("copy", dst_dt.name),
            lambda: _wgsl_copy_source(dst_dt, src_dt),
        )
        meta = _pack_strided_meta(dst.shape, (dst, src))
        self._dispatch(pipe, (src.buffer,), dst.buffer, meta, count)

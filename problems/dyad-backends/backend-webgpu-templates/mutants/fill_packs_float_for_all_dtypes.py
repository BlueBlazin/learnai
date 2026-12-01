# BUG: WebGPUDevice.fill always packs the fill scalar as float32 ("f"), corrupting int64 and bool buffers.
# ruff: noqa: F821


class WebGPUDevice(dd.Device):
    def fill(self, dst, value):
        if 0 in dst.shape:
            return
        count = math.prod(dst.shape) if dst.shape else 1
        dtype = dst.buffer.dtype
        val_bytes = array.array("f", [float(value)]).tobytes()
        meta = _pack_strided_meta(dst.shape, (dst,)) + val_bytes
        pipe = self._get_pipeline(("fill", dtype.name), lambda: _wgsl_fill_source(dtype))
        self._dispatch(pipe, (), dst.buffer, meta, count)

# BUG: WebGPUDevice.unary compiles a fresh pipeline every call instead of using _get_pipeline.
# ruff: noqa: F821


class WebGPUDevice(dd.Device):
    def unary(self, op, dst, src):
        if 0 in dst.shape:
            return
        count = math.prod(dst.shape) if dst.shape else 1
        dtype = src.buffer.dtype
        dev = self._ensure_device()
        module = dev.create_shader_module(code=_wgsl_unary_source(op, dtype))
        pipe = dev.create_compute_pipeline(
            layout="auto", compute={"module": module, "entry_point": "main"}
        )
        meta = _pack_strided_meta(dst.shape, (dst, src))
        self._dispatch(pipe, (src.buffer,), dst.buffer, meta, count)

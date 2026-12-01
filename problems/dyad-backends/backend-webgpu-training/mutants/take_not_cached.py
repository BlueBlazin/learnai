# BUG: WebGPUDevice.take bypasses _get_pipeline and recompiles the shader on every call.
# ruff: noqa: F821


class WebGPUDevice(dd.Device):
    def take(self, dst, src_buffer, positions):
        if 0 in dst.shape:
            return
        count = math.prod(dst.shape) if dst.shape else 1
        dtype = src_buffer.dtype
        dev = self._ensure_device()
        module = dev.create_shader_module(code=_wgsl_take_source(dtype))
        pipe = dev.create_compute_pipeline(
            layout="auto", compute={"module": module, "entry_point": "main"}
        )
        meta = _pack_strided_meta(dst.shape, (dst, positions))
        self._dispatch(pipe, (src_buffer, positions.buffer), dst.buffer, meta, count)

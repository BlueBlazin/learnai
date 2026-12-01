# BUG: WebGPUDevice.reduce bypasses _get_pipeline and recompiles the shader on every call.
# ruff: noqa: F821


class WebGPUDevice(dd.Device):
    def reduce(self, op, dst, src):
        if 0 in src.shape:
            return
        if len(src.shape) > _MAX_DIMS:
            raise ValueError(f"webgpu supports at most {_MAX_DIMS} dimensions, got {len(src.shape)}")
        kept = [d for d, (n, s) in enumerate(zip(src.shape, dst.strides)) if not (s == 0 and n > 1)]
        red = [d for d, (n, s) in enumerate(zip(src.shape, dst.strides)) if s == 0 and n > 1]
        out_size = math.prod(src.shape[d] for d in kept) if kept else 1
        red_size = math.prod(src.shape[d] for d in red) if red else 1

        def pad(xs):
            vals = list(xs)
            return vals + [0] * (_MAX_DIMS - len(vals))

        words = [
            len(kept),
            len(red),
            out_size,
            red_size,
            dst.offset,
            src.offset,
            *pad(src.shape[d] for d in kept),
            *pad(dst.strides[d] for d in kept),
            *pad(src.strides[d] for d in kept),
            *pad(src.shape[d] for d in red),
            *pad(src.strides[d] for d in red),
        ]
        meta = struct.pack(f"<{len(words)}I", *words)
        dtype = src.buffer.dtype
        dev = self._ensure_device()
        module = dev.create_shader_module(code=_wgsl_reduce_source(op, dtype))
        pipe = dev.create_compute_pipeline(
            layout="auto", compute={"module": module, "entry_point": "main"}
        )
        self._dispatch(pipe, (src.buffer,), dst.buffer, meta, out_size)

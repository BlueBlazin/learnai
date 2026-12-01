# BUG: _get_pipeline recompiles the shader every call instead of caching in self._pipelines.
# ruff: noqa: F821


class WebGPUDevice(dd.Device):
    def _get_pipeline(self, key, source_fn):
        dev = self._ensure_device()
        module = dev.create_shader_module(code=source_fn())
        return dev.create_compute_pipeline(
            layout="auto", compute={"module": module, "entry_point": "main"}
        )

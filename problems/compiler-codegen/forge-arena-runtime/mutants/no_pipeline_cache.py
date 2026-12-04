# BUG: get_pipeline compiles a new shader module and pipeline on every call instead of reusing self._pipeline_cache.


class ArenaRuntime:
    def get_pipeline(self, wgsl: str):
        module = self.device.create_shader_module(code=wgsl)
        pipeline = self.device.create_compute_pipeline(
            layout=self._pl,
            compute={"module": module, "entry_point": "main"},
        )
        self.stats.pipelines_compiled += 1
        return pipeline

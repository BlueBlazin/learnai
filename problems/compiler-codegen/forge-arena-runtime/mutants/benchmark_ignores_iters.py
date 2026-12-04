# BUG: benchmark executes only 1 timed iteration inside the compute pass instead of iters iterations.
# ruff: noqa: F821


class ArenaRuntime:
    def benchmark(self, compiled, inputs, *, warmup=3, iters=20):
        out = []
        for _ in range(warmup):
            out = self.run(compiled, inputs)

        graph = compiled.plan.graph
        for inp in graph.inputs:
            if graph.nodes[inp].attrs.get("is_weight", False):
                continue
            arr = np.ascontiguousarray(inputs[inp], dtype=np.float32)
            self.device.queue.write_buffer(compiled.arena_buf, compiled.arena_plan.offsets[inp], arr)

        t0 = time.perf_counter()
        encoder = self.device.create_command_encoder()
        cpass = encoder.begin_compute_pass()
        # Bug: runs only once instead of max(1, iters) times
        for pipeline, bind_group, wg in zip(
            compiled.pipelines, compiled.bind_groups, compiled.workgroups
        ):
            cpass.set_pipeline(pipeline)
            cpass.set_bind_group(0, bind_group)
            cpass.dispatch_workgroups(*wg)
        cpass.end()
        self.device.queue.submit([encoder.finish()])
        first_out = compiled.plan.outputs[0]
        first_root = resolve_buffer_root(graph, first_out)
        self.device.queue.read_buffer(
            compiled.arena_buf,
            buffer_offset=compiled.arena_plan.offsets[first_root],
            size=16,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0 / max(1, iters)
        return out, elapsed_ms

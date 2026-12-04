# BUG: run opens a separate compute pass per kernel instead of chaining all dispatches in a single compute pass.
# ruff: noqa: F821


class ArenaRuntime:
    def run(self, compiled, inputs):
        graph = compiled.plan.graph
        for inp in graph.inputs:
            if graph.nodes[inp].attrs.get("is_weight", False):
                continue
            if inp not in inputs:
                raise GraphError(f"missing runtime input {inp!r}")
            arr = np.ascontiguousarray(inputs[inp], dtype=np.float32)
            self.device.queue.write_buffer(compiled.arena_buf, compiled.arena_plan.offsets[inp], arr)

        for pipeline, bind_group, wg in zip(
            compiled.pipelines, compiled.bind_groups, compiled.workgroups
        ):
            encoder = self.device.create_command_encoder()
            cpass = encoder.begin_compute_pass()
            cpass.set_pipeline(pipeline)
            cpass.set_bind_group(0, bind_group)
            cpass.dispatch_workgroups(*wg)
            cpass.end()
            self.device.queue.submit([encoder.finish()])

        self.stats.dispatches += len(compiled.pipelines)
        self.stats.runs += 1

        results = []
        for out_name in compiled.plan.outputs:
            root = resolve_buffer_root(graph, out_name)
            nd = graph.nodes[out_name]
            nbytes = nd.type.numel * 4
            raw = self.device.queue.read_buffer(
                compiled.arena_buf,
                buffer_offset=compiled.arena_plan.offsets[root],
                size=nbytes,
            )
            arr_f32 = np.frombuffer(raw, dtype=np.float32).reshape(nd.type.shape).copy()
            results.append(arr_f32 != 0.0 if nd.type.dtype == "bool" else arr_f32)
        return results

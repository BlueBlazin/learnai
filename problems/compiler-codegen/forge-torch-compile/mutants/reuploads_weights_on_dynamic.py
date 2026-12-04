# BUG: __call__ re-uploads weights instead of reusing matched_entry.weights_buf when respecializing a dynamic shape.
# ruff: noqa: F821


class CompiledModule:
    def __call__(self, *args):
        shape_key = tuple(tuple(int(d) for d in t.shape) for t in args)
        matched_entry = None
        for entry in self._entries:
            if len(entry.input_names) != len(args):
                continue
            rt_shapes = dict(zip(entry.input_names, shape_key))
            if check_guards(entry.guards, rt_shapes):
                matched_entry = entry
                break

        if matched_entry is not None:
            self.stats.cache_hits += 1
            compiled = matched_entry.by_shape.get(shape_key)
            if compiled is None:
                rt_shapes = dict(zip(matched_entry.input_names, shape_key))
                spec_graph = _respecialize_graph_shapes(matched_entry.base_graph, rt_shapes)
                spec_plan = build_fused_plan(spec_graph)
                # Bug: passes weights dict instead of reusing weights_buf
                compiled = self.runtime.compile_plan(
                    spec_plan,
                    matched_entry.weights,
                    arena_buf=matched_entry.arena_buf,
                )
                if compiled.arena_buf is not matched_entry.arena_buf:
                    matched_entry.arena_buf = compiled.arena_buf
                matched_entry.by_shape[shape_key] = compiled
        else:
            if self._entries:
                self.stats.guard_failures += 1
            matched_entry = self._compile_for_inputs(args)
            compiled = matched_entry.by_shape[shape_key]

        self.last_compiled = compiled
        np_inputs = {
            name: np.ascontiguousarray(t.detach().cpu().numpy(), dtype=np.float32)
            for name, t in zip(matched_entry.input_names, args)
        }
        outputs = self.runtime.run(compiled, np_inputs)
        tensors = tuple(torch.from_numpy(arr) for arr in outputs)
        return tensors[0] if len(tensors) == 1 else tensors

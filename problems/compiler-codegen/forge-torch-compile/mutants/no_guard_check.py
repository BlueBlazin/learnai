# BUG: __call__ matches cache entries by exact shape_key instead of checking symbolic guards, recompiling on every dynamic shape.
# ruff: noqa: F821


class CompiledModule:
    def __call__(self, *args):
        shape_key = tuple(tuple(int(d) for d in t.shape) for t in args)
        matched_entry = None
        for entry in self._entries:
            if shape_key in entry.by_shape:
                matched_entry = entry
                break

        if matched_entry is not None:
            self.stats.cache_hits += 1
            compiled = matched_entry.by_shape[shape_key]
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

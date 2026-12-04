For `optimize_graph(graph, *, assume_finite=False)`, always start by cloning `graph.clone()` so the caller's graph is unchanged, then run `infer_types`, `eliminate_common_subexpressions`, `eliminate_dead_code`, `simplify_algebra(g, assume_finite=assume_finite)`, `fold_views`, and a final `infer_types`.

---

In `CompiledModule._compile_for_inputs(example_tensors)`, trace `raw_graph, weights = from_fx(self.module, example_tensors)`, run `optimize_graph`, run `infer_symbolic_shapes(opt_graph, env)` on a fresh `ShapeEnv()`, fuse via `build_fused_plan(opt_graph)`, compile via `self.runtime.compile_plan(plan, weights)`, package a `_CacheEntry` with `by_shape={shape_key: compiled}`, append it to `self._entries`, and increment `self.stats.compiles`.

---

In `CompiledModule.__call__(*args)`, scan `self._entries` for an entry with matching input arity where `check_guards(entry.guards, dict(zip(entry.input_names, shape_key)))` is `True`. On a guard hit, increment `self.stats.cache_hits`; if `shape_key` is not in `matched_entry.by_shape`, call `_respecialize_graph_shapes(matched_entry.base_graph, rt_shapes)`, fuse, and call `self.runtime.compile_plan` passing `weights_buf`, `weight_offsets`, `weight_bytes`, and `arena_buf` from `matched_entry`.

---

Remember two edge cases in `__call__`: (1) if `compiled.arena_buf is not matched_entry.arena_buf`, update `matched_entry.arena_buf = compiled.arena_buf` so future shapes reuse the grown arena; (2) on a guard miss, only increment `self.stats.guard_failures` when `self._entries` was already non-empty (the very first compile is a cold start, not a guard failure). Finally, convert each output array via `torch.from_numpy` and return `tensors[0]` when `len(tensors) == 1`.

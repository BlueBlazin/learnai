## The idea

Real workloads rarely call a compiled model with one frozen shape forever. Batch size and prompt sequence length vary across requests. Re-tracing `torch.fx` and re-uploading weights on every shape change wastes milliseconds per call, while ignoring shape constraints altogether breaks `0`/`1` broadcasting specializations.

`CompiledModule` connects every earlier `forge` pass into a two-level guarded compiler cache:

1. **Frontend optimization pipeline (`optimize_graph`).** Cloning the traced graph and running type inference, CSE, DCE, fixed-point algebraic simplification (`assume_finite`), view folding, and final type inference produces a clean canonical SSA graph before symbolic shape analysis and fusion.
2. **Guarded compilation (`_compile_for_inputs`).** On a cold call or guard miss, `from_fx` captures the module, `optimize_graph` simplifies it, `ShapeEnv` + `infer_symbolic_shapes` record sound guards (concrete `s == 0` / `s == 1`, symbolic `s >= 2`, and fixed weight-coupled dimensions like `x_2 == 32`), `build_fused_plan` fuses kernels, and `ArenaRuntime.compile_plan` uploads immutable weights once into GPU memory.
3. **Fast dynamic dispatch (`__call__`).** Each call checks `self._entries` with `check_guards`. On a guard hit, if the exact `shape_key` was seen before, dispatch goes straight to `self.runtime.run`. If the concrete shape is new within the same guard regime (such as `(2, 16, 32) -> (3, 24, 32)`), `_respecialize_graph_shapes` updates concrete extents and view strides without re-tracing PyTorch, and `runtime.compile_plan` reuses `weights_buf`, `arena_buf` (growing and saving the larger buffer if needed), and `ArenaRuntime`'s WGSL pipeline cache (`0` new shaders). Only a genuine guard failure (such as `B == 1` breaking `x_0 >= 2`) increments `guard_failures` and triggers a fresh `_compile_for_inputs`.

## Reference solution (Python)

`optimize_graph` chains `graph.clone()` through `infer_types`, `eliminate_common_subexpressions`, `eliminate_dead_code`, `simplify_algebra`, `fold_views`, and `infer_types`.

`CompiledModule._compile_for_inputs` runs `from_fx`, `optimize_graph`, `ShapeEnv` guard inference, `build_fused_plan`, and `self.runtime.compile_plan`, stores a `_CacheEntry` in `self._entries`, and increments `self.stats.compiles`.

`CompiledModule.__call__` matches `self._entries` via `check_guards`. On a hit, it increments `cache_hits`, lazily respecializes unseen `shape_key`s while reusing `weights_buf` and updating `matched_entry.arena_buf` on growth, and caches the resulting `CompiledGraph` in `matched_entry.by_shape`. On a miss, it increments `guard_failures` only if `self._entries` was non-empty, then compiles a new entry. Finally it runs `self.runtime.run`, wraps NumPy outputs in `torch.from_numpy`, and unwraps single-output tuples. `compile` constructs and returns `CompiledModule`.

## Common mistakes

- **Skipping optimization passes in `optimize_graph`** (`optimize_skips_passes`): leaves dead nodes, duplicate subexpressions, and algebraic identities in the graph, inflating kernel and op counts.
- **Matching cache entries by exact `shape_key` instead of `check_guards`** (`no_guard_check`): triggers a full re-trace and weight upload on every new batch size or sequence length, defeating symbolic shape guards.
- **Skipping `check_guards` and always reusing entry 0** (`skips_guard_failure_check`): misses `0`/`1` specialization failures such as `B == 1` violating `x_0 >= 2`, never recording `guard_failures` or compiling the specialized regime.
- **Re-uploading weights on dynamic shape respecialization** (`reuploads_weights_on_dynamic`): passes raw `weights` instead of `matched_entry.weights_buf` to `compile_plan`, duplicating immutable parameter memory on the GPU.
- **Forgetting to update `matched_entry.arena_buf` after arena growth** (`stale_arena_buf_not_updated`): keeps pointing at the original small arena buffer, causing redundant GPU allocations on every subsequent shape larger than the first.
- **Always returning a tuple from `__call__`** (`always_returns_tuple`): breaks single-output PyTorch modules that return a `torch.Tensor` rather than a 1-tuple.

## Complexity

Let $E$ be the number of distinct guard regimes (typically 1 or 2) and $G$ the number of guards per entry:

- Steady-state exact shape hit: $O(E \cdot G)$ guard checks plus one `by_shape` hash lookup and one `ArenaRuntime.run` call (zero tracing, zero shader compiles, zero GPU allocations).
- Dynamic shape hit within an existing guard regime: $O(|V|)$ shape respecialization and uniform packing, $0$ `torch.fx` traces, $0$ weight uploads, and $0$ shader compilations.
- Guard failure: full `from_fx` trace, optimization, fusion, and compilation for the new regime.

## In the wild

PyTorch 2.15's `torch.compile` uses this exact guarded-cache pattern in TorchDynamo. `GuardBuilder` and `CheckFunctionManager` (`torch/_dynamo/guards.py`) lower symbolic constraints produced by `ShapeEnv` (`torch/fx/experimental/symbolic_shapes.py`, lines 5913-6014, verified in `docs/research/compilers-and-kernels-technical.md` section 1.3) into fast compiled guard functions evaluated before dispatching cached artifacts. Just as in `forge`, `ShapeEnv` specializes `0` and `1` concretely and guards symbolic dimensions with `s >= 2`, so dynamic sequence lengths hit the compiled cache while `B == 1` triggers a specialized recompile.

**The same.** Both `forge.compile` and TorchDynamo evaluate `ShapeEnv` guards on every call, reuse compiled kernels across dynamic extents that satisfy the guards, and trigger recompilation only on guard failure.

**Different.** TorchDynamo hooks CPython frame evaluation directly (capturing arbitrary Python control flow and inserting graph breaks when needed) and compiles guard checks to C++ for nanosecond dispatch overhead, whereas `forge.compile` wraps whole traceable `nn.Module`s via `torch.fx.symbolic_trace` and evaluates guards in Python.

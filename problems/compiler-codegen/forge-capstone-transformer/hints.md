For `build_eager_plan(graph)`, first run `g = _materialize_view_outputs(fold_views(graph))` so view metadata is populated and view outputs have a contiguous copy node. Then iterate `g.topo_sort()`, skip `"input"`, `"const"`, and `VIEW_OPS`, wrap each remaining node in a 1-element cluster `{name}` with kind `"elementwise"`, `"reduction"`, `"matmul"`, or `"contiguous"`, and call `_plan_from_clusters(g, clusters, kinds)`.

---

For `build_transformer_block(...)`, call `torch.manual_seed(seed)`, construct `PreNormGQABlock(dim=dim, n_heads=n_heads, n_kv_heads=n_kv_heads, hidden_dim=hidden_dim, max_seq_len=max_seq_len)`, call `block.eval()`, and return `block`.

---

In `compile_and_benchmark`, compute `ref_out = module(x)` under `torch.no_grad()`, compile once via `compiled_mod = compile(module)`, run `gpu_out = compiled_mod(x)`, and read `fused_compiled = compiled_mod.last_compiled` for `fused_dispatches`, `arena_bytes`, `naive_bytes`, and `arena_savings = 1.0 - (arena_bytes / naive_bytes)`. For the eager baseline, run `from_fx(module, x)` -> `optimize_graph` -> `build_eager_plan` and compile it on `ArenaRuntime(device=compiled_mod.runtime.device)`.

---

Benchmark both `eager_compiled` and `fused_compiled` with `.benchmark(..., warmup=warmup, iters=iters)` on the same contiguous float32 input dict. Then snapshot `pipelines_before = compiled_mod.runtime.stats.pipelines_compiled`, build `x_dynamic` (defaulting to `torch.randn(b, t * 2, c, dtype=torch.float32)` after `torch.manual_seed(999)` if `None`), run `compiled_mod(x_dynamic)` on the **same** `compiled_mod` to verify a guard cache hit with `0` new shaders, and populate every field of `CapstoneReport`.

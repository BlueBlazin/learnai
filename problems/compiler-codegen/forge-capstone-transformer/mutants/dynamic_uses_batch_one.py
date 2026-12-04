# BUG: compile_and_benchmark uses batch size 1 when generating default x_dynamic, triggering a guard failure and recompilation.
# ruff: noqa: F821


def compile_and_benchmark(module, x, *, x_dynamic=None, warmup=3, iters=10):
    with torch.no_grad():
        ref_out = module(x)

    compiled_mod = compile(module)
    gpu_out = compiled_mod(x)
    max_abs_err = float((gpu_out - ref_out).abs().max().item())

    fused_compiled = compiled_mod.last_compiled
    fused_dispatches = len(fused_compiled.plan.kernels)
    arena_bytes = fused_compiled.arena_plan.total_bytes
    naive_bytes = fused_compiled.arena_plan.naive_bytes
    arena_savings = 1.0 - (arena_bytes / naive_bytes) if naive_bytes > 0 else 0.0

    raw_graph, weights = from_fx(module, x)
    opt_graph = optimize_graph(raw_graph)
    eager_plan = build_eager_plan(opt_graph)
    eager_runtime = ArenaRuntime(device=compiled_mod.runtime.device)
    eager_compiled = eager_runtime.compile_plan(eager_plan, weights)
    eager_dispatches = len(eager_compiled.plan.kernels)

    input_name = next(
        inp for inp in opt_graph.inputs if not opt_graph.nodes[inp].attrs.get("is_weight", False)
    )
    np_in = {input_name: np.ascontiguousarray(x.detach().cpu().numpy(), dtype=np.float32)}
    _, eager_ms = eager_runtime.benchmark(eager_compiled, np_in, warmup=warmup, iters=iters)
    _, fused_ms = compiled_mod.runtime.benchmark(fused_compiled, np_in, warmup=warmup, iters=iters)

    pipelines_before = compiled_mod.runtime.stats.pipelines_compiled
    if x_dynamic is None:
        torch.manual_seed(999)
        _b, t, c = x.shape
        # Bug: batch size 1 breaks x_0 >= 2 guard
        x_dynamic = torch.randn(1, t * 2, c, dtype=torch.float32)
    with torch.no_grad():
        dyn_ref = module(x_dynamic)
    dyn_gpu = compiled_mod(x_dynamic)
    dyn_err = float((dyn_gpu - dyn_ref).abs().max().item())
    pipelines_after = compiled_mod.runtime.stats.pipelines_compiled

    return CapstoneReport(
        max_abs_err=max_abs_err,
        eager_dispatches=eager_dispatches,
        fused_dispatches=fused_dispatches,
        dispatch_reduction=eager_dispatches / max(1, fused_dispatches),
        arena_bytes=arena_bytes,
        naive_bytes=naive_bytes,
        arena_savings=arena_savings,
        eager_ms=eager_ms,
        fused_ms=fused_ms,
        speedup=eager_ms / max(1e-9, fused_ms),
        pipelines_before_dynamic=pipelines_before,
        pipelines_after_dynamic=pipelines_after,
        compiles_after_dynamic=compiled_mod.stats.compiles,
        dynamic_max_abs_err=dyn_err,
    )

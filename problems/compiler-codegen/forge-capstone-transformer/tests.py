"""Tests for forge-capstone-transformer, the final capstone lesson of chain `forge`."""

from contextlib import contextmanager

import numpy as np
import torch

from learnai.judge import case, check


@contextmanager
def _record_gpu_passes(fg):
    """Record dispatch counts per WebGPU compute pass on the shared device."""
    dev = fg.get_wgpu_device()
    passes: list[int] = []
    orig_cce = dev.create_command_encoder

    def wrapped_cce(*args, **kwargs):
        enc = orig_cce(*args, **kwargs)
        orig_bcp = enc.begin_compute_pass

        def wrapped_bcp(*bargs, **bkwargs):
            cp = orig_bcp(*bargs, **bkwargs)
            count = 0
            orig_dw = cp.dispatch_workgroups
            orig_end = cp.end

            def wrapped_dw(*dargs, **dkwargs):
                nonlocal count
                count += 1
                return orig_dw(*dargs, **dkwargs)

            def wrapped_end():
                passes.append(count)
                return orig_end()

            cp.dispatch_workgroups = wrapped_dw
            cp.end = wrapped_end
            return cp

        enc.begin_compute_pass = wrapped_bcp
        return enc

    dev.create_command_encoder = wrapped_cce
    try:
        yield passes
    finally:
        dev.create_command_encoder = orig_cce


def _measure_interleaved_ratio(fg, block, x, *, warmup: int, iters: int) -> float:
    """Measure order-independent fused/eager latency ratio on the learner's compiled artifacts."""
    compiled_mod = fg.compile(block)
    compiled_mod(x)
    fused_compiled = compiled_mod.last_compiled
    raw_graph, weights = fg.from_fx(block, x)
    opt_graph = fg.optimize_graph(raw_graph)
    eager_plan = fg.build_eager_plan(opt_graph)
    eager_runtime = fg.ArenaRuntime(device=compiled_mod.runtime.device)
    eager_compiled = eager_runtime.compile_plan(eager_plan, weights)

    input_name = next(
        inp for inp in opt_graph.inputs if not opt_graph.nodes[inp].attrs.get("is_weight", False)
    )
    np_in = {input_name: np.ascontiguousarray(x.detach().cpu().numpy(), dtype=np.float32)}

    warm_iters = max(warmup, 25)
    eager_runtime.benchmark(eager_compiled, np_in, warmup=0, iters=warm_iters)
    compiled_mod.runtime.benchmark(fused_compiled, np_in, warmup=0, iters=warm_iters)

    eager_samples: list[float] = []
    fused_samples: list[float] = []
    for round_idx in range(5):
        if round_idx % 2 == 0:
            _, ems = eager_runtime.benchmark(eager_compiled, np_in, warmup=0, iters=iters)
            _, fms = compiled_mod.runtime.benchmark(fused_compiled, np_in, warmup=0, iters=iters)
        else:
            _, fms = compiled_mod.runtime.benchmark(fused_compiled, np_in, warmup=0, iters=iters)
            _, ems = eager_runtime.benchmark(eager_compiled, np_in, warmup=0, iters=iters)
        eager_samples.append(ems)
        fused_samples.append(fms)
    return float(np.median(fused_samples)) / max(1e-9, float(np.median(eager_samples)))


def _verify_reported_errors(fg, block, x, x_dyn, rep, label_prefix: str) -> None:
    """Verify max_abs_err and dynamic_max_abs_err match real GPU vs PyTorch errors."""
    with torch.no_grad():
        ref = block(x)
        dyn_ref = block(x_dyn)
    cm = fg.compile(block)
    gpu_out = cm(x)
    dyn_gpu = cm(x_dyn)
    true_err = float((gpu_out - ref).abs().max().item())
    dyn_true_err = float((dyn_gpu - dyn_ref).abs().max().item())

    check.that(
        rep.max_abs_err >= 0.0 and rep.max_abs_err < 1e-4,
        f"{label_prefix} max_abs_err {rep.max_abs_err:.2e} must be in [0, 1e-4)",
    )
    check.that(
        rep.dynamic_max_abs_err >= 0.0 and rep.dynamic_max_abs_err < 1e-4,
        f"{label_prefix} dynamic_max_abs_err {rep.dynamic_max_abs_err:.2e} must be in [0, 1e-4)",
    )
    tol = max(1e-8, 0.25 * true_err)
    check.that(
        abs(rep.max_abs_err - true_err) <= tol,
        f"{label_prefix} max_abs_err ({rep.max_abs_err:.3e}) must match actual GPU vs PyTorch error ({true_err:.3e})",
    )
    dyn_tol = max(1e-8, 0.25 * dyn_true_err)
    check.that(
        abs(rep.dynamic_max_abs_err - dyn_true_err) <= dyn_tol,
        f"{label_prefix} dynamic_max_abs_err ({rep.dynamic_max_abs_err:.3e}) must match actual error ({dyn_true_err:.3e})",
    )


@case("CPU: build_transformer_block determinism and build_eager_plan 1-op-per-kernel baseline", public=True)
def cpu_block_and_eager_plan(ctx):
    # Catches eager_plan_fuses_ops, eager_plan_skips_view_materialize, block_ignores_seed
    fg = ctx.solution

    # 1. Seeded deterministic PreNormGQABlock in eval mode
    b1 = fg.build_transformer_block(dim=64, n_heads=4, n_kv_heads=2, hidden_dim=192, max_seq_len=128, seed=7)
    b2 = fg.build_transformer_block(dim=64, n_heads=4, n_kv_heads=2, hidden_dim=192, max_seq_len=128, seed=7)
    check.that(isinstance(b1, fg.PreNormGQABlock), "build_transformer_block must return a PreNormGQABlock")
    check.that(not b1.training, "build_transformer_block must put the module in eval() mode")
    check.allclose(
        b1.q_proj.weight.detach().numpy(),
        b2.q_proj.weight.detach().numpy(),
        rtol=0.0,
        atol=0.0,
        label="seeded block weight determinism",
    )
    check.raises(
        ValueError,
        fg.build_transformer_block,
        64,
        3,
        1,
        label="invalid dim/n_heads",
    )

    # 2. build_eager_plan produces 1-op-per-kernel baseline matching PyTorch on CPU
    torch.manual_seed(123)
    x = torch.randn(2, 16, 64, dtype=torch.float32)
    with torch.no_grad():
        ref = b1(x).numpy()

    raw_graph, weights = fg.from_fx(b1, x)
    opt_graph = fg.optimize_graph(raw_graph)
    eager_plan = fg.build_eager_plan(opt_graph)
    fused_plan = fg.build_fused_plan(opt_graph)

    check.that(len(eager_plan.kernels) > 0, "build_eager_plan must emit non-empty kernels")
    for k in eager_plan.kernels:
        check.equal(len(k.nodes), 1, label=f"eager kernel {k.name!r} must contain exactly 1 op")
        op = k.node_map[k.nodes[0]].op
        check.that(
            op not in ("input", "const") and op not in fg.VIEW_OPS,
            f"eager kernel {k.name!r} must not wrap input/const/view op {op!r}",
        )

    eager_count = len(eager_plan.kernels)
    fused_count = len(fused_plan.kernels)
    reduction = eager_count / max(1, fused_count)
    check.equal(eager_count, 58, label="eager dispatch count on PreNormGQABlock")
    check.equal(fused_count, 17, label="fused dispatch count on PreNormGQABlock")
    check.that(
        reduction >= 3.0,
        f"dispatch reduction must be >= 3.0x (eager={eager_count}, fused={fused_count}, got {reduction:.2f}x)",
    )
    check.at_most("fused_dispatches", fused_count, 20, unit="dispatches")

    eval_inputs = dict(weights)
    eval_inputs["x"] = x.numpy()
    eager_out = fg.eval_plan(eager_plan, eval_inputs)[0]
    check.allclose(eager_out, ref, rtol=1e-4, atol=1e-4, label="CPU eval_plan(build_eager_plan) vs PyTorch")

    # 3. build_eager_plan materializes a zero-copy view output
    g_view = fg.Graph()
    g_view.add_input("a", (2, 3, 4))
    g_view.add_node("t", "permute", ("a",), {"dims": (0, 2, 1)})
    g_view.set_outputs(["t"])
    p_view = fg.build_eager_plan(g_view)
    check.equal(len(p_view.kernels), 1, label="view-only graph output materializes 1 contiguous copy kernel")
    check.equal(p_view.kernels[0].kind, "contiguous", label="materialized view output kernel kind")
    a_np = ctx.randn(2, 3, 4)
    got_v = fg.eval_plan(p_view, {"a": a_np})[0]
    check.allclose(got_v, a_np.transpose(0, 2, 1), rtol=1e-6, atol=1e-6, label="materialized view output values")

    # 4. Static arena savings on the fused plan
    ap = fg.plan_arena(fg.compute_liveness(fused_plan), align=256)
    savings = 1.0 - ap.total_bytes / ap.naive_bytes
    check.that(savings >= 0.30, f"static arena savings must be >= 30%, got {savings:.2%}")


@case("worked example on GPU: PreNormGQABlock (dim=64, T=32->48) accuracy, dispatches, arena, guards, and speedup", public=True, requires="webgpu")
def worked_example_capstone_gpu(ctx):
    # Catches eager_plan_fuses_ops, benchmarks_eager_as_fused, wrong_arena_savings_formula
    fg = ctx.solution
    block = fg.build_transformer_block(dim=64, n_heads=4, n_kv_heads=2, hidden_dim=192, max_seq_len=128, seed=7)
    torch.manual_seed(123)
    x = torch.randn(2, 32, 64, dtype=torch.float32)
    x_dyn = torch.randn(2, 48, 64, dtype=torch.float32)

    with _record_gpu_passes(fg) as gpu_passes:
        rep = fg.compile_and_benchmark(block, x, x_dynamic=x_dyn, warmup=5, iters=20)
    check.that(isinstance(rep, fg.CapstoneReport), "compile_and_benchmark must return a CapstoneReport")
    check.that(
        20 * rep.fused_dispatches in gpu_passes and 20 * rep.eager_dispatches in gpu_passes,
        f"compile_and_benchmark must time both fused ({20 * rep.fused_dispatches} dispatches) "
        f"and eager ({20 * rep.eager_dispatches} dispatches) on GPU; saw passes {gpu_passes}",
    )

    # Accuracy (verified against true GPU vs PyTorch discrepancy to reject hardcoded 0.0)
    _verify_reported_errors(fg, block, x, x_dyn, rep, "worked example")

    # Dispatch reduction
    check.equal(rep.eager_dispatches, 58, label="eager_dispatches")
    check.equal(rep.fused_dispatches, 17, label="fused_dispatches")
    check.allclose(
        np.array([rep.dispatch_reduction], dtype=np.float32),
        np.array([rep.eager_dispatches / rep.fused_dispatches], dtype=np.float32),
        rtol=1e-5,
        atol=1e-5,
        label="dispatch_reduction formula",
    )
    check.that(rep.dispatch_reduction >= 3.0, f"dispatch_reduction {rep.dispatch_reduction:.2f}x < 3.0x")

    # Static arena savings
    check.equal(rep.arena_bytes, 131072, label="worked example arena_bytes")
    check.equal(rep.naive_bytes, 418816, label="worked example naive_bytes")
    expected_savings = 1.0 - (rep.arena_bytes / rep.naive_bytes)
    check.allclose(
        np.array([rep.arena_savings], dtype=np.float32),
        np.array([expected_savings], dtype=np.float32),
        rtol=1e-5,
        atol=1e-5,
        label="arena_savings formula (1 - arena_bytes / naive_bytes)",
    )
    check.that(rep.arena_savings >= 0.30, f"arena_savings {rep.arena_savings:.2%} < 30%")

    # Dynamic shape guard cache hit
    check.equal(
        rep.pipelines_after_dynamic,
        rep.pipelines_before_dynamic,
        label="0 new shader pipelines on dynamic T=32->48",
    )
    check.equal(rep.compiles_after_dynamic, 1, label="compiles_after_dynamic == 1 (guard hit)")

    # Real GPU speedup
    check.that(rep.eager_ms > 0.0 and rep.fused_ms > 0.0, f"timings must be positive: eager={rep.eager_ms}, fused={rep.fused_ms}")
    check.allclose(
        np.array([rep.speedup], dtype=np.float32),
        np.array([rep.eager_ms / rep.fused_ms], dtype=np.float32),
        rtol=1e-4,
        atol=1e-4,
        label="speedup formula (eager_ms / fused_ms)",
    )
    ratio = rep.fused_ms / rep.eager_ms
    if ratio > 0.80:
        fused_pass = 20 * rep.fused_dispatches
        eager_pass = 20 * rep.eager_dispatches
        if gpu_passes.index(fused_pass) < gpu_passes.index(eager_pass) and gpu_passes.count(fused_pass) == 1:
            check.that(
                ratio <= 1.60,
                f"reported fused_ms / eager_ms ({ratio:.3f}x) is too high even for cold-clock fused-first timing",
            )
            ratio = _measure_interleaved_ratio(fg, block, x, warmup=5, iters=20)
    check.at_most("fused_over_eager", ratio, 0.80, unit="x")
    ctx.metric("gpu_speedup", 1.0 / max(1e-9, ratio), "x", higher_is_better=True)
    ctx.metric("fused_ms", rep.fused_ms, "ms")
    ctx.metric("eager_ms", rep.eager_ms, "ms")


@case("GPU: full PreNormGQABlock (dim=128, B=2, T=64->96) speedup, memory savings, and default x_dynamic doubling", requires="webgpu")
def gpu_full_transformer_benchmark(ctx):
    # Catches benchmarks_eager_as_fused, dynamic_uses_batch_one, wrong_arena_savings_formula
    fg = ctx.solution
    block = fg.build_transformer_block(dim=128, n_heads=4, n_kv_heads=2, hidden_dim=384, max_seq_len=256, seed=42)
    torch.manual_seed(123)
    x = torch.randn(2, 64, 128, dtype=torch.float32)
    x_dyn = torch.randn(2, 96, 128, dtype=torch.float32)

    with _record_gpu_passes(fg) as gpu_passes:
        rep = fg.compile_and_benchmark(block, x, x_dynamic=x_dyn, warmup=5, iters=25)
    fused_pass = 25 * rep.fused_dispatches
    eager_pass = 25 * rep.eager_dispatches
    check.that(
        fused_pass in gpu_passes and eager_pass in gpu_passes,
        f"full block compile_and_benchmark must time both fused ({fused_pass} dispatches) "
        f"and eager ({eager_pass} dispatches) on GPU; saw passes {gpu_passes}",
    )
    _verify_reported_errors(fg, block, x, x_dyn, rep, "full block")
    check.that(rep.dispatch_reduction >= 3.0, f"full block dispatch_reduction {rep.dispatch_reduction:.2f}x < 3.0x")
    check.that(rep.arena_savings >= 0.30, f"full block arena_savings {rep.arena_savings:.2%} < 30%")
    check.equal(rep.pipelines_after_dynamic, rep.pipelines_before_dynamic, label="0 new shaders on T=64->96")
    check.equal(rep.compiles_after_dynamic, 1, label="1 compile after T=64->96")
    check.that(rep.eager_ms > 0.0 and rep.fused_ms > 0.0, f"timings must be positive: eager={rep.eager_ms}, fused={rep.fused_ms}")
    ratio = rep.fused_ms / rep.eager_ms
    if (
        ratio > 0.80
        and gpu_passes.index(fused_pass) < gpu_passes.index(eager_pass)
        and gpu_passes.count(fused_pass) == 1
    ):
        check.that(
            ratio <= 1.60,
            f"full block fused_ms / eager_ms ({ratio:.3f}x) is too high even for cold-clock fused-first timing",
        )
        ratio = _measure_interleaved_ratio(fg, block, x, warmup=5, iters=25)
    check.at_most("fused_over_eager", ratio, 0.80, unit="x")
    ctx.metric("gpu_speedup", 1.0 / max(1e-9, ratio), "x", higher_is_better=True)

    # Also verify x_dynamic=None defaults to doubling T with same B and hits guard cache
    x_small = torch.randn(2, 16, 128, dtype=torch.float32)
    rep_def = fg.compile_and_benchmark(block, x_small, x_dynamic=None, warmup=2, iters=5)
    check.that(rep_def.dynamic_max_abs_err < 1e-4, f"default x_dynamic error {rep_def.dynamic_max_abs_err:.2e} >= 1e-4")
    check.equal(
        rep_def.pipelines_after_dynamic,
        rep_def.pipelines_before_dynamic,
        label="default x_dynamic=None (T->2T) compiles 0 new pipelines",
    )
    check.equal(
        rep_def.compiles_after_dynamic,
        1,
        label="default x_dynamic=None keeps B>=2 and hits guard cache",
    )


@case("GPU: compiled PreNormGQABlock hits cache on dynamic T and recompiles cleanly on B==1", requires="webgpu")
def gpu_transformer_guard_specialization(ctx):
    fg = ctx.solution
    block = fg.build_transformer_block(dim=64, n_heads=4, n_kv_heads=2, hidden_dim=192, max_seq_len=128, seed=19)
    compiled = fg.compile(block)

    torch.manual_seed(31)
    x1 = torch.randn(2, 24, 64, dtype=torch.float32)
    x2 = torch.randn(2, 40, 64, dtype=torch.float32)
    x3 = torch.randn(1, 24, 64, dtype=torch.float32)

    y1 = compiled(x1)
    pipes_1 = compiled.runtime.stats.pipelines_compiled
    check.equal(compiled.stats.compiles, 1, label="1 compile on (2, 24, 64)")

    y2 = compiled(x2)
    check.equal(compiled.stats.compiles, 1, label="0 recompiles on dynamic T (2, 40, 64)")
    check.equal(compiled.stats.cache_hits, 1, label="1 cache hit on (2, 40, 64)")
    check.equal(compiled.runtime.stats.pipelines_compiled, pipes_1, label="0 new shaders on (2, 40, 64)")

    y3 = compiled(x3)
    check.equal(compiled.stats.guard_failures, 1, label="1 guard failure on B==1")
    check.equal(compiled.stats.compiles, 2, label="2 compiles after B==1 specialization")

    with torch.no_grad():
        for lbl, y, x in [("(2,24,64)", y1, x1), ("(2,40,64)", y2, x2), ("(1,24,64)", y3, x3)]:
            check.allclose(y.numpy(), block(x).numpy(), rtol=1e-4, atol=1e-4, label=f"PreNormGQABlock {lbl}")

"""Tests for forge-rematerialization, a lesson of the chain `forge`."""

import numpy as np

from learnai.judge import case, check


def _indep_flops(fg, nd, g) -> int:
    if nd.op in ("input", "const") or nd.op in fg.VIEW_OPS:
        return 0
    if nd.op == "matmul":
        k = g.nodes[nd.inputs[0]].type.shape[-1]
        return 2 * nd.type.numel * k
    if nd.op in fg.REDUCE_OPS:
        return g.nodes[nd.inputs[0]].type.numel
    if nd.op in ("exp", "log", "sqrt", "rsqrt", "silu", "tanh", "pow"):
        return 4 * nd.type.numel
    return nd.type.numel


def _indep_sim(fg, graph, schedule, budget: int) -> tuple[int, int]:
    """Independent schedule simulator that checks every invariant without calling solution.verify_remat_schedule."""
    typed = fg.infer_types(graph.clone())
    live: set[str] = set()
    live_bytes = 0
    for inp in typed.inputs:
        nd = typed.nodes[inp]
        live.add(inp)
        if not nd.attrs.get("is_weight", False):
            live_bytes += nd.type.nbytes
    for n, nd in typed.nodes.items():
        if nd.op == "const":
            live.add(n)

    peak = live_bytes
    check.that(
        peak <= budget,
        f"initial live bytes {peak} exceeds memory budget {budget}",
    )

    total_flops = 0
    for idx, step in enumerate(schedule):
        check.that(step.name in typed.nodes, f"step {idx}: unknown node {step.name!r}")
        nd = typed.nodes[step.name]
        if step.action == "compute":
            for inp in nd.inputs:
                check.that(
                    inp in live,
                    f"step {idx}: cannot compute {step.name!r} because input {inp!r} is not live",
                )
            if step.name not in live:
                live.add(step.name)
                if nd.op not in fg.VIEW_OPS and nd.op != "const" and not nd.attrs.get("is_weight", False):
                    live_bytes += nd.type.nbytes
            total_flops += _indep_flops(fg, nd, typed)
            peak = max(peak, live_bytes)
            check.that(
                live_bytes <= budget,
                f"step {idx}: computing {step.name!r} reached {live_bytes} B > budget {budget} B",
            )
        elif step.action == "free":
            check.that(
                step.name in live,
                f"step {idx}: cannot free {step.name!r} because it is not live",
            )
            live.remove(step.name)
            if nd.op not in fg.VIEW_OPS and nd.op != "const" and not nd.attrs.get("is_weight", False):
                live_bytes -= nd.type.nbytes
        else:
            check.that(False, f"step {idx}: unknown action {step.action!r}")

    for out in typed.outputs:
        check.that(out in live, f"graph output {out!r} is not live at end of schedule")
    return peak, total_flops


@case("worked example: double-skip chain rematerializes to fit 256 B budget", public=True)
def worked_example(ctx):
    # Catches no_remat_eviction
    fg = ctx.solution
    g = fg.Graph()
    g.add_input("x", (16,))  # 64 B
    g.add_node("a", "relu", ("x",))
    g.add_node("b", "silu", ("a",))
    g.add_node("c", "tanh", ("b",))
    g.add_node("d", "exp", ("c",))
    g.add_node("s1", "add", ("b", "d"))
    g.add_node("out", "add", ("a", "s1"))
    g.set_outputs(["out"])

    orig_nodes = set(g.nodes.keys())
    sched = fg.schedule_with_budget(g, memory_budget_bytes=256)
    check.equal(set(g.nodes.keys()), orig_nodes, label="graph not mutated")

    peak, total_flops = _indep_sim(fg, g, sched, budget=256)
    v_peak, v_flops = fg.verify_remat_schedule(g, sched, memory_budget_bytes=256)
    check.equal((v_peak, v_flops), (peak, total_flops), label="verify_remat_schedule agrees with simulator")
    check.at_most("peak_bytes", peak, 256, unit="bytes")
    check.at_most("total_flops", total_flops, 304, unit="flops")

    # Under a generous budget, no recomputation should occur (baseline = 240 FLOPs)
    sched_big = fg.schedule_with_budget(g, memory_budget_bytes=512)
    _, flops_big = _indep_sim(fg, g, sched_big, budget=512)
    check.equal(flops_big, 240, label="generous budget incurs zero extra FLOPs")

    x = np.linspace(-1.0, 2.0, 16, dtype=np.float32)
    got = fg.eval_remat_schedule(g, sched, {"x": x})[0]
    exp = fg.eval_graph(g, {"x": x})[0]
    check.allclose(got, exp, rtol=1e-4, atol=1e-5, label="worked example eval_remat_schedule")
    check.allclose(
        got[-4:],
        np.array([4.767888, 5.317065, 5.836209, 6.328447], dtype=np.float32),
        rtol=1e-4,
        atol=1e-5,
        label="worked example tail values",
    )


@case("estimate_op_flops covers views, elementwise, transcendentals, reductions, and 2D/3D matmul", public=True)
def estimate_op_flops_contract(ctx):
    # Catches wrong_matmul_flops
    fg = ctx.solution
    g = fg.Graph()
    g.add_input("x", (3, 4))
    g.add_input("w", (4, 5), is_weight=True)
    g.add_input("bx", (2, 3, 4))
    g.add_input("bw", (2, 4, 5))
    g.add_const("c", np.ones((3, 4), dtype=np.float32))
    g.add_node("v", "reshape", ("x",), {"shape": (12,)})
    g.add_node("r", "relu", ("x",))
    g.add_node("a", "add", ("x", "c"))
    g.add_node("s", "silu", ("x",))
    g.add_node("e", "exp", ("x",))
    g.add_node("lg", "log", ("x",))
    g.add_node("sq", "sqrt", ("x",))
    g.add_node("rsq", "rsqrt", ("x",))
    g.add_node("t", "tanh", ("x",))
    g.add_node("pw", "pow", ("x", "c"))
    g.add_node("red", "sum", ("x",), {"dim": -1, "keepdim": True})
    g.add_node("red_max", "amax", ("x",), {"dim": -1, "keepdim": True})
    g.add_node("mm2", "matmul", ("x", "w"))
    g.add_node("mm3", "matmul", ("bx", "bw"))
    g.set_outputs(["mm2", "mm3", "red", "red_max", "s", "e", "lg", "sq", "rsq", "t", "pw", "r", "a", "v"])
    fg.infer_types(g)

    check.equal(fg.estimate_op_flops(g.nodes["x"], g), 0, label="input FLOPs")
    check.equal(fg.estimate_op_flops(g.nodes["c"], g), 0, label="const FLOPs")
    check.equal(fg.estimate_op_flops(g.nodes["v"], g), 0, label="view FLOPs")
    check.equal(fg.estimate_op_flops(g.nodes["r"], g), 12, label="relu FLOPs")
    check.equal(fg.estimate_op_flops(g.nodes["a"], g), 12, label="add FLOPs")
    check.equal(fg.estimate_op_flops(g.nodes["s"], g), 48, label="silu FLOPs (4x)")
    check.equal(fg.estimate_op_flops(g.nodes["e"], g), 48, label="exp FLOPs (4x)")
    check.equal(fg.estimate_op_flops(g.nodes["lg"], g), 48, label="log FLOPs (4x)")
    check.equal(fg.estimate_op_flops(g.nodes["sq"], g), 48, label="sqrt FLOPs (4x)")
    check.equal(fg.estimate_op_flops(g.nodes["rsq"], g), 48, label="rsqrt FLOPs (4x)")
    check.equal(fg.estimate_op_flops(g.nodes["t"], g), 48, label="tanh FLOPs (4x)")
    check.equal(fg.estimate_op_flops(g.nodes["pw"], g), 48, label="pow FLOPs (4x)")
    check.equal(fg.estimate_op_flops(g.nodes["red"], g), 12, label="sum reduction FLOPs (input numel)")
    check.equal(fg.estimate_op_flops(g.nodes["red_max"], g), 12, label="amax reduction FLOPs (input numel)")
    check.equal(fg.estimate_op_flops(g.nodes["mm2"], g), 2 * 3 * 5 * 4, label="2D matmul FLOPs")
    check.equal(fg.estimate_op_flops(g.nodes["mm3"], g), 2 * 2 * 3 * 5 * 4, label="3D batched matmul FLOPs")


@case("verify_remat_schedule enforces memory budget, live dependencies, valid frees, and outputs", public=True)
def verify_remat_schedule_errors(ctx):
    # Catches verify_ignores_budget, verify_skips_missing_input_check, verify_skips_output_live_check
    fg = ctx.solution
    g = fg.Graph()
    g.add_input("x", (16,))  # 64 B
    g.add_node("h1", "relu", ("x",))
    g.add_node("h2", "silu", ("h1",))
    g.set_outputs(["h2"])

    S = fg.RematStep
    # Valid schedule (peak = 192 B: x + h1 + h2, flops = 16 + 64 = 80)
    good = [S("compute", "h1"), S("compute", "h2"), S("free", "h1")]
    check.equal(fg.verify_remat_schedule(g, good, 192), (192, 80), label="valid schedule peak and flops")

    # Re-computing an already-live node adds FLOPs without double-counting bytes
    recomp = [S("compute", "h1"), S("compute", "h1"), S("compute", "h2")]
    check.equal(fg.verify_remat_schedule(g, recomp, 192), (192, 96), label="recompute live node bytes and flops")

    # Exceeds budget at compute time
    check.raises(
        fg.MemoryBudgetError,
        fg.verify_remat_schedule,
        g,
        good,
        128,
        label="exceeding budget during compute raises MemoryBudgetError",
    )

    # Exceeds budget from initial inputs alone
    check.raises(
        fg.MemoryBudgetError,
        fg.verify_remat_schedule,
        g,
        [],
        32,
        label="initial inputs exceeding budget raises MemoryBudgetError",
    )

    # Missing input (h1 freed before h2 computes)
    missing_inp = [S("compute", "h1"), S("free", "h1"), S("compute", "h2")]
    check.raises(
        fg.GraphError,
        fg.verify_remat_schedule,
        g,
        missing_inp,
        256,
        label="computing with freed input raises GraphError",
    )

    # Freeing a non-live node
    bad_free = [S("free", "h1"), S("compute", "h1"), S("compute", "h2")]
    check.raises(
        fg.GraphError,
        fg.verify_remat_schedule,
        g,
        bad_free,
        256,
        label="freeing non-live node raises GraphError",
    )

    # Graph output freed before end
    missing_out = [S("compute", "h1"), S("compute", "h2"), S("free", "h2")]
    check.raises(
        fg.GraphError,
        fg.verify_remat_schedule,
        g,
        missing_out,
        256,
        label="graph output not live at end raises GraphError",
    )

    # Unknown node name and unknown action
    check.raises(fg.GraphError, fg.verify_remat_schedule, g, [S("compute", "nope")], 256, label="unknown node")
    check.raises(fg.GraphError, fg.verify_remat_schedule, g, [S("evict", "h1")], 256, label="unknown action")
    check.raises(
        fg.GraphError,
        fg.eval_remat_schedule,
        g,
        [S("evict", "h1")],
        {"x": np.zeros(16, dtype=np.float32)},
        label="eval unknown action",
    )


@case("cheap vs expensive eviction: evicts relu (32 FLOPs) instead of matmul (512 FLOPs)", public=True)
def cheap_vs_expensive_eviction(ctx):
    # Catches evicts_expensive_first and no_remat_eviction
    fg = ctx.solution
    g = fg.Graph()
    g.add_input("x", (4, 8))  # 128 B
    g.add_input("w1", (8, 8), is_weight=True)
    # Place heavy matmul first (both in graph order and alphabetically) so blind eviction fails
    g.add_node("a_heavy", "matmul", ("x", "w1"))  # 128 B, 512 FLOPs
    g.add_node("z_cheap", "relu", ("x",))         # 128 B, 32 FLOPs
    g.add_node("b1", "silu", ("x",))              # 128 B, 128 FLOPs
    g.add_node("b2", "tanh", ("b1",))             # 128 B, 128 FLOPs
    g.add_node("s1", "add", ("a_heavy", "b2"))    # 128 B, 32 FLOPs
    g.add_node("out", "add", ("s1", "z_cheap"))   # 128 B, 32 FLOPs
    g.set_outputs(["out"])

    sched = fg.schedule_with_budget(g, memory_budget_bytes=512)
    peak, total_flops = _indep_sim(fg, g, sched, budget=512)
    check.at_most("peak_bytes", peak, 512, unit="bytes")
    # Baseline = 864 FLOPs. Evicting z_cheap adds +32 (= 896); evicting a_heavy adds +512 (= 1376).
    check.at_most("total_flops", total_flops, 1024, unit="flops")

    rng = np.random.default_rng(42)
    ins = {
        "x": rng.standard_normal((4, 8)).astype(np.float32),
        "w1": rng.standard_normal((8, 8)).astype(np.float32) * 0.25,
    }
    check.allclose(
        fg.eval_remat_schedule(g, sched, ins)[0],
        fg.eval_graph(g, ins)[0],
        rtol=1e-4,
        atol=1e-5,
        label="cheap vs heavy eval_remat_schedule",
    )


@case("eviction uses recompute_flops per byte freed when tensor byte sizes differ")
def eviction_prefers_lower_flops_per_byte(ctx):
    fg = ctx.solution
    g = fg.Graph()
    g.add_input("x", (4, 16))  # 256 B (permanent)
    # a_small: 16 B, 64 FLOPs (4.0 FLOP/B). z_big: 256 B, 256 FLOPs (1.0 FLOP/B).
    # Raw FLOPs (64 < 256) or alphabetical order evicts a_small first (freeing only 16 B),
    # forcing both a_small and z_big to be evicted and recomputed (1348 FLOPs vs <= 1288 FLOPs).
    g.add_node("a_small", "sum", ("x",), {"dim": -1, "keepdim": True})
    g.add_node("z_big", "silu", ("x",))
    g.add_node("b1", "exp", ("x",))                                       # 256 B, 256 FLOPs
    g.add_node("b2", "tanh", ("b1",))                                     # 256 B, 256 FLOPs
    g.add_node("s1", "sum", ("b2",), {"dim": -1, "keepdim": True})        # 16 B, 64 FLOPs
    g.add_node("s2", "add", ("s1", "a_small"))                            # 16 B, 4 FLOPs
    g.add_node("z_mix", "add", ("z_big", "s2"))                           # 256 B, 64 FLOPs
    g.add_node("out", "sum", ("z_mix",), {"dim": -1, "keepdim": True})    # 16 B, 64 FLOPs
    g.set_outputs(["out"])

    sched = fg.schedule_with_budget(g, memory_budget_bytes=832)
    peak, total_flops = _indep_sim(fg, g, sched, budget=832)
    check.at_most("peak_bytes", peak, 832, unit="bytes")
    # Baseline = 1028 FLOPs. Evicting only z_big <= 1288; evicting a_small then z_big >= 1348.
    check.at_most("total_flops", total_flops, 1312, unit="flops")

    rng = np.random.default_rng(17)
    ins = {"x": rng.standard_normal((4, 16)).astype(np.float32)}
    check.allclose(
        fg.eval_remat_schedule(g, sched, ins)[0],
        fg.eval_graph(g, ins)[0],
        rtol=1e-4,
        atol=1e-5,
        label="unequal size eviction eval_remat_schedule",
    )


@case("impossibly small budgets raise MemoryBudgetError")
def impossible_budget_raises(ctx):
    fg = ctx.solution
    g = fg.Graph()
    g.add_input("x", (16,))  # 64 B
    g.add_node("a", "relu", ("x",))
    g.add_node("b", "silu", ("a",))
    g.add_node("out", "add", ("a", "b"))
    g.set_outputs(["out"])

    # Smaller than input alone (64 B)
    check.raises(
        fg.MemoryBudgetError,
        fg.schedule_with_budget,
        g,
        32,
        label="budget below input bytes raises MemoryBudgetError",
    )
    # Computing out = add(a, b) requires x (permanent 64) + a (64) + b (64) + out (64) = 256 B
    check.raises(
        fg.MemoryBudgetError,
        fg.schedule_with_budget,
        g,
        192,
        label="budget below minimal pinned live set raises MemoryBudgetError",
    )


@case("multi-output graph with weights, constants, views, and reductions under tight budget")
def multi_output_views_weights_consts(ctx):
    fg = ctx.solution
    g = fg.Graph()
    g.add_input("x", (4, 8))  # 128 B
    g.add_input("w", (8, 8), is_weight=True)
    g.add_const("bias", np.full((4, 8), 0.25, dtype=np.float32))
    g.add_node("h1", "relu", ("x",))
    g.add_node("h2", "add", ("h1", "bias"))
    g.add_node("v2", "reshape", ("h2",), {"shape": (2, 16)})  # 0 B view
    g.add_node("v2b", "reshape", ("v2",), {"shape": (4, 8)})  # 0 B view
    g.add_node("m", "matmul", ("v2b", "w"))
    g.add_node("h3", "tanh", ("m",))
    g.add_node("out1", "add", ("h1", "h3"))
    g.add_node("out2", "sum", ("out1",), {"dim": -1, "keepdim": True})  # 16 B
    g.set_outputs(["out1", "out2"])

    # Tight budget: 512 B (4 full tensors of 128 B; weights, const, and views count as 0 B)
    sched = fg.schedule_with_budget(g, memory_budget_bytes=512)
    peak, total_flops = _indep_sim(fg, g, sched, budget=512)
    v_peak, v_flops = fg.verify_remat_schedule(g, sched, memory_budget_bytes=512)
    check.equal((v_peak, v_flops), (peak, total_flops), label="verify matches independent simulator")
    check.at_most("peak_bytes", peak, 512, unit="bytes")

    rng = np.random.default_rng(7)
    ins = {
        "x": rng.standard_normal((4, 8)).astype(np.float32),
        "w": rng.standard_normal((8, 8)).astype(np.float32) * 0.2,
    }
    got = fg.eval_remat_schedule(g, sched, ins)
    exp = fg.eval_graph(g, ins)
    check.equal(len(got), 2, label="two graph outputs")
    for i, (ga, ea) in enumerate(zip(got, exp)):
        check.allclose(ga, ea, rtol=1e-4, atol=1e-5, label=f"output {i}")


@case("deep residual chain with multiple skip connections fits tight 256 B budget")
def deep_residual_chain_remat(ctx):
    # Catches no_remat_eviction on longer chains
    fg = ctx.solution
    g = fg.Graph()
    g.add_input("x", (16,))  # 64 B
    g.add_node("n0", "relu", ("x",))
    g.add_node("n1", "tanh", ("n0",))
    g.add_node("n2", "silu", ("n1",))
    g.add_node("n3", "relu", ("n2",))
    g.add_node("n4", "tanh", ("n3",))
    g.add_node("n5", "silu", ("n4",))
    g.add_node("s1", "add", ("n1", "n5"))
    g.add_node("s2", "add", ("n0", "s1"))
    g.set_outputs(["s2"])

    sched = fg.schedule_with_budget(g, memory_budget_bytes=256)
    peak, _ = _indep_sim(fg, g, sched, budget=256)
    check.at_most("peak_bytes", peak, 256, unit="bytes")

    x = np.linspace(-1.0, 1.0, 16, dtype=np.float32)
    check.allclose(
        fg.eval_remat_schedule(g, sched, {"x": x})[0],
        fg.eval_graph(g, {"x": x})[0],
        rtol=1e-4,
        atol=1e-5,
        label="deep residual chain eval",
    )


@case("property: random skip-connection DAGs stay within budget and match eval_graph")
def property_random_skip_dags(ctx):
    fg = ctx.solution

    def prop(rng):
        n_elem = int(rng.choice([8, 16]))
        t_bytes = n_elem * 4
        g = fg.Graph()
        g.add_input("x", (n_elem,))
        avail = ["x"]
        n_layers = int(rng.integers(4, 8))
        unary_ops = ["relu", "neg", "tanh", "silu"]
        for i in range(n_layers):
            op = unary_ops[int(rng.integers(0, len(unary_ops)))]
            g.add_node(f"h{i}", op, (avail[-1],))
            avail.append(f"h{i}")

        # Add 1 or 2 skip connections from early layers to the end
        s1_src = avail[int(rng.integers(1, max(2, len(avail) - 2)))]
        g.add_node("s1", "add", (s1_src, avail[-1]))
        final = "s1"
        if len(avail) >= 5 and rng.random() < 0.6:
            s2_src = avail[1]
            g.add_node("s2", "add", (s2_src, "s1"))
            final = "s2"
        g.set_outputs([final])

        # 4 tensors budget (x + 3 intermediates) is always feasible for binary-input chains
        budget = 4 * t_bytes
        sched = fg.schedule_with_budget(g, memory_budget_bytes=budget)
        peak, total_flops = _indep_sim(fg, g, sched, budget=budget)
        v_peak, v_flops = fg.verify_remat_schedule(g, sched, memory_budget_bytes=budget)
        check.equal((v_peak, v_flops), (peak, total_flops), label="verify matches simulator")
        check.that(peak <= budget, f"peak {peak} exceeded budget {budget}")

        x = rng.uniform(-1.0, 1.0, size=(n_elem,)).astype(np.float32)
        got = fg.eval_remat_schedule(g, sched, {"x": x})[0]
        exp = fg.eval_graph(g, {"x": x})[0]
        check.allclose(got, exp, rtol=1e-4, atol=1e-5, label="random DAG eval_remat_schedule")

    check.forall(prop, trials=12)

"""Tests for forge-elementwise-fusion, a lesson of the chain `forge`."""

import numpy as np

from learnai.judge import case, check


def _verify_plan_invariants(fg, plan):
    g = plan.graph
    compute_nodes = {
        n
        for n, nd in g.nodes.items()
        if nd.op not in ("input", "const") and nd.op not in fg.VIEW_OPS
    }
    seen: set[str] = set()
    produced: set[str] = {n for n, nd in g.nodes.items() if nd.op in ("input", "const")}
    clusters: list[set[str]] = []

    for k in plan.kernels:
        kset = set(k.nodes)
        check.that(len(kset) == len(k.nodes), f"kernel {k.name!r} has duplicate nodes")
        check.that(len(kset) > 0, f"kernel {k.name!r} is empty")
        overlap = seen & kset
        check.that(not overlap, f"nodes {sorted(overlap)} appear in multiple kernels")
        clusters.append(kset)
        local_done: set[str] = set()
        for n in k.nodes:
            check.that(n in compute_nodes, f"non-compute node {n!r} placed inside kernel {k.name!r}")
            for inp in g.nodes[n].inputs:
                if inp in kset:
                    check.that(inp in local_done, f"intra-kernel order violated: {inp!r} used before defined in {k.name!r}")
                elif g.nodes[inp].op != "const":
                    root, _ = fg._resolve_operand_view(g, inp)
                    check.that(
                        root in produced,
                        f"kernel {k.name!r} reads {inp!r} (root {root!r}) before any earlier kernel produces it",
                    )
                    check.that(root in k.inputs, f"root {root!r} missing from kernel.inputs of {k.name!r}")
                    check.that(inp in k.input_roots, f"operand {inp!r} missing from kernel.input_roots")
                    check.that(inp in k.input_views, f"operand {inp!r} missing from kernel.input_views")
            local_done.add(n)
        seen.update(kset)
        produced.update(k.outputs)

    check.equal(seen, compute_nodes, label="all compute nodes covered by plan kernels")
    check.that(
        fg.check_partition_acyclic(g, clusters),
        "kernel partition must be acyclic in the quotient graph",
    )


@case("worked example: vertical chain plus horizontal shared-input sibling fuses to 1 kernel", public=True)
def worked_example(ctx):
    # Catches no_horizontal_fusion and only_last_node_output
    fg = ctx.solution
    g = fg.Graph()
    g.add_input("x", (2, 3))
    g.add_node("a", "relu", ("x",))
    g.add_node("b", "exp", ("a",))
    g.add_node("c", "tanh", ("b",))
    g.add_node("d", "neg", ("x",))
    g.set_outputs(["c", "d"])

    orig_names = set(g.nodes.keys())
    plan = fg.fuse_elementwise(g)
    check.equal(set(g.nodes.keys()), orig_names, label="input graph not mutated")
    _verify_plan_invariants(fg, plan)

    check.at_most("kernels", len(plan.kernels), 1, unit="kernels")
    k0 = plan.kernels[0]
    check.equal(k0.kind, "elementwise", label="fused kernel kind")
    check.equal(set(k0.nodes), {"a", "b", "c", "d"}, label="fused kernel nodes")
    check.equal(k0.inputs, ("x",), label="fused kernel inputs")
    check.equal(set(k0.outputs), {"c", "d"}, label="multi-output kernel outputs")
    check.equal(k0.output_shape, (2, 3), label="fused kernel output_shape")

    x = np.array([[-1.0, 0.0, 1.0], [0.5, -0.5, 2.0]], dtype=np.float32)
    got_c, got_d = fg.eval_plan(plan, {"x": x})
    exp_c, exp_d = fg.eval_graph(g, {"x": x})
    check.allclose(got_c, exp_c, rtol=1e-4, atol=1e-5, label="worked example c")
    check.allclose(got_d, exp_d, rtol=1e-4, atol=1e-5, label="worked example d")
    check.allclose(
        got_c[0],
        np.array([0.761594, 0.761594, 0.991329], dtype=np.float32),
        rtol=1e-4,
        atol=1e-5,
        label="worked example c[0]",
    )
    check.allclose(
        got_d[0],
        np.array([1.0, 0.0, -1.0], dtype=np.float32),
        rtol=1e-4,
        atol=1e-5,
        label="worked example d[0]",
    )


@case("diamond with unfusible matmul barrier prevents cycle while fusing downstream chain", public=True)
def diamond_barrier_prevents_cycle(ctx):
    # Catches skips_cycle_check
    fg = ctx.solution
    g = fg.Graph()
    g.add_input("x", (3, 3))
    g.add_input("w", (3, 3), is_weight=True)
    g.add_node("p", "relu", ("x",))
    g.add_node("m", "matmul", ("p", "w"))
    g.add_node("c", "add", ("p", "m"))
    g.add_node("d", "silu", ("c",))
    g.set_outputs(["d"])

    plan = fg.fuse_elementwise(g)
    _verify_plan_invariants(fg, plan)
    check.at_most("kernels", len(plan.kernels), 3, unit="kernels")
    check.equal(len(plan.kernels), 3, label="diamond barrier kernel count ({p}, {m}, {c, d})")

    cluster_of = {n: idx for idx, k in enumerate(plan.kernels) for n in k.nodes}
    check.that(cluster_of["p"] != cluster_of["c"], "p and c must not fuse across matmul m")
    check.equal(cluster_of["c"], cluster_of["d"], label="c and d fuse vertically")

    rng = np.random.default_rng(7)
    ins = {
        "x": rng.standard_normal((3, 3)).astype(np.float32),
        "w": rng.standard_normal((3, 3)).astype(np.float32),
    }
    check.allclose(
        fg.eval_plan(plan, ins)[0],
        fg.eval_graph(g, ins)[0],
        rtol=1e-4,
        atol=1e-5,
        label="diamond barrier eval_plan",
    )


@case("views, weights, and non-contiguous graph output preserve topological order and values", public=True)
def views_weights_and_output_materialization(ctx):
    # Catches toposort_ignores_views
    fg = ctx.solution
    g = fg.Graph()
    g.add_input("x", (2, 3))
    g.add_input("bias", (3, 2), is_weight=True)
    g.add_node("a", "relu", ("x",))
    g.add_node("vt", "permute", ("a",), {"dims": (1, 0)})
    # a has shape (2, 3), vt has shape (3, 2), b has shape (3, 2) -> separate clusters ordered across vt!
    g.add_node("b", "add", ("vt", "bias"))
    g.add_node("out_v", "permute", ("b",), {"dims": (1, 0)})
    g.set_outputs(["out_v"])

    plan = fg.fuse_elementwise(g)
    _verify_plan_invariants(fg, plan)
    check.at_most("kernels", len(plan.kernels), 3, unit="kernels")

    k_b = next(k for k in plan.kernels if "b" in k.nodes)
    check.that("bias" in k_b.weight_inputs, "weight operand bias must appear in weight_inputs")
    check.equal(k_b.input_roots["vt"], "a", label="view operand vt resolves to root a")
    check.equal(k_b.input_views["vt"].strides, (1, 3), label="permuted input view strides")

    rng = np.random.default_rng(11)
    ins = {
        "x": rng.standard_normal((2, 3)).astype(np.float32),
        "bias": rng.standard_normal((3, 2)).astype(np.float32),
    }
    check.allclose(
        fg.eval_plan(plan, ins)[0],
        fg.eval_graph(g, ins)[0],
        rtol=1e-4,
        atol=1e-5,
        label="view + weight eval_plan",
    )


@case("broadcast shape mismatch stays unfused, and helper contracts raise GraphError", public=True)
def shape_mismatch_and_helper_contracts(ctx):
    # Catches fuses_mismatched_shapes and toposort_ignores_views
    fg = ctx.solution
    g = fg.Graph()
    g.add_input("s", (1, 4))
    g.add_input("big", (3, 4))
    g.add_node("a", "relu", ("s",))
    g.add_node("b", "add", ("a", "big"))
    g.set_outputs(["b"])

    plan = fg.fuse_elementwise(g)
    _verify_plan_invariants(fg, plan)
    check.equal(len(plan.kernels), 2, label="mismatched shapes (1, 4) vs (3, 4) must not fuse")

    rng = np.random.default_rng(19)
    ins = {
        "s": rng.standard_normal((1, 4)).astype(np.float32),
        "big": rng.standard_normal((3, 4)).astype(np.float32),
    }
    check.allclose(
        fg.eval_plan(plan, ins)[0],
        fg.eval_graph(g, ins)[0],
        rtol=1e-4,
        atol=1e-5,
        label="broadcast eval_plan",
    )

    # Direct _toposort_clusters cycle check and view-edge ordering
    g_cyc = fg.Graph()
    g_cyc.add_input("x", (2, 2))
    g_cyc.add_node("n1", "relu", ("x",))
    g_cyc.add_node("n2", "exp", ("n1",))
    g_cyc.add_node("n3", "add", ("n1", "n2"))
    g_cyc.set_outputs(["n3"])
    check.raises(
        fg.GraphError,
        fg._toposort_clusters,
        g_cyc,
        [{"n1", "n3"}, {"n2"}],
        label="_toposort_clusters rejects cyclic clusters",
    )

    g_v = fg.Graph()
    g_v.add_input("x", (2, 3))
    g_v.add_node("p", "relu", ("x",))
    g_v.add_node("v", "permute", ("p",), {"dims": (1, 0)})
    g_v.add_node("q", "exp", ("v",))
    g_v.set_outputs(["q"])
    # Pass consumer cluster before producer cluster to verify view-propagated sorting
    ordered = fg._toposort_clusters(g_v, [{"q"}, {"p"}])
    check.equal(ordered, [{"p"}, {"q"}], label="_toposort_clusters orders through VIEW_OPS")

    # Missing input raises GraphError in eval_plan
    check.raises(fg.GraphError, fg.eval_plan, plan, {"s": ins["s"]}, label="eval_plan missing input")


@case("unrelated siblings with disjoint inputs stay separate while shared-input siblings fuse")
def horizontal_requires_shared_input(ctx):
    # Catches fuses_unrelated_siblings and no_horizontal_fusion
    fg = ctx.solution
    g = fg.Graph()
    g.add_input("x", (2, 4))
    g.add_input("y", (2, 4))
    g.add_node("a1", "relu", ("x",))
    g.add_node("a2", "tanh", ("x",))
    g.add_node("b1", "exp", ("y",))
    g.set_outputs(["a1", "a2", "b1"])

    plan = fg.fuse_elementwise(g)
    _verify_plan_invariants(fg, plan)
    check.equal(len(plan.kernels), 2, label="shared-input {a1, a2} fuses; disjoint {b1} stays separate")
    cluster_of = {n: idx for idx, k in enumerate(plan.kernels) for n in k.nodes}
    check.equal(cluster_of["a1"], cluster_of["a2"], label="shared-input siblings fuse")
    check.that(cluster_of["a1"] != cluster_of["b1"], "disjoint-input sibling b1 must not fuse with a1")

    rng = np.random.default_rng(23)
    ins = {
        "x": rng.standard_normal((2, 4)).astype(np.float32),
        "y": rng.standard_normal((2, 4)).astype(np.float32),
    }
    for got, exp in zip(fg.eval_plan(plan, ins), fg.eval_graph(g, ins)):
        check.allclose(got, exp, rtol=1e-4, atol=1e-5, label="sibling outputs")


@case("live-out intermediate inside a fused chain is kept in kernel outputs")
def live_out_intermediate_in_fused_chain(ctx):
    # Catches only_last_node_output
    fg = ctx.solution
    g = fg.Graph()
    g.add_input("x", (3, 4))
    g.add_input("w", (4, 4), is_weight=True)
    g.add_node("a", "relu", ("x",))
    g.add_node("b", "exp", ("a",))
    g.add_node("m", "matmul", ("a", "w"))
    g.set_outputs(["b", "m"])

    plan = fg.fuse_elementwise(g)
    _verify_plan_invariants(fg, plan)
    check.at_most("kernels", len(plan.kernels), 2, unit="kernels")

    k_ew = next(k for k in plan.kernels if k.kind == "elementwise")
    check.equal(set(k_ew.nodes), {"a", "b"}, label="a and b fuse vertically")
    check.equal(set(k_ew.outputs), {"a", "b"}, label="intermediate a consumed by matmul stays in outputs")

    rng = np.random.default_rng(29)
    ins = {
        "x": rng.standard_normal((3, 4)).astype(np.float32),
        "w": rng.standard_normal((4, 4)).astype(np.float32),
    }
    for got, exp in zip(fg.eval_plan(plan, ins), fg.eval_graph(g, ins)):
        check.allclose(got, exp, rtol=1e-4, atol=1e-5, label="live-out intermediate eval")


@case("non-elementwise ops (matmul, sum, amax, contiguous) stay in singleton kernels")
def non_elementwise_ops_stay_singleton(ctx):
    fg = ctx.solution
    g = fg.Graph()
    g.add_input("x", (2, 4))
    g.add_input("w", (4, 4), is_weight=True)
    g.add_node("e1", "relu", ("x",))
    g.add_node("e2", "silu", ("e1",))
    g.add_node("r_sum", "sum", ("e2",), {"dim": -1, "keepdim": True})
    g.add_node("r_max", "amax", ("e2",), {"dim": -1, "keepdim": True})
    g.add_node("mm", "matmul", ("e2", "w"))
    g.add_node("e3", "tanh", ("mm",))
    g.add_node("e4", "neg", ("e3",))
    g.set_outputs(["r_sum", "r_max", "e4"])

    plan = fg.fuse_elementwise(g)
    _verify_plan_invariants(fg, plan)
    # 5 kernels: {e1, e2}, {r_sum}, {r_max}, {mm}, {e3, e4}
    check.at_most("kernels", len(plan.kernels), 5, unit="kernels")
    check.equal(len(plan.kernels), 5, label="exact kernel count with non-elementwise singletons")
    for k in plan.kernels:
        if k.kind != "elementwise":
            check.equal(len(k.nodes), 1, label=f"non-elementwise kernel {k.kind} stays singleton")

    rng = np.random.default_rng(31)
    ins = {
        "x": rng.standard_normal((2, 4)).astype(np.float32),
        "w": rng.standard_normal((4, 4)).astype(np.float32),
    }
    for got, exp in zip(fg.eval_plan(plan, ins), fg.eval_graph(g, ins)):
        check.allclose(got, exp, rtol=1e-4, atol=1e-5, label="mixed ops eval")


@case("inline constants stay out of kernel inputs and deep chains collapse to 1 kernel")
def constants_and_deep_chain_fusion(ctx):
    fg = ctx.solution
    g = fg.Graph()
    g.add_input("x", (4, 5))
    g.add_const("c_two", np.float32(2.0))
    g.add_const("c_zero", np.float32(0.0))
    g.add_node("s1", "mul", ("x", "c_two"))
    g.add_node("s2", "silu", ("s1",))
    g.add_node("s3", "add", ("s2", "x"))
    g.add_node("mask", "gt", ("s3", "c_zero"))
    g.add_node("s4", "where", ("mask", "s3", "c_zero"))
    g.add_node("sib", "tanh", ("x",))
    g.set_outputs(["s4", "sib"])

    plan = fg.fuse_elementwise(g)
    _verify_plan_invariants(fg, plan)
    check.at_most("kernels", len(plan.kernels), 1, unit="kernels")
    k0 = plan.kernels[0]
    check.equal(k0.inputs, ("x",), label="inline constants excluded from kernel.inputs")
    check.that("c_two" in k0.node_map and "c_zero" in k0.node_map, "constants recorded in node_map")

    rng = np.random.default_rng(37)
    ins = {"x": rng.standard_normal((4, 5)).astype(np.float32)}
    for got, exp in zip(fg.eval_plan(plan, ins), fg.eval_graph(g, ins)):
        check.allclose(got, exp, rtol=1e-4, atol=1e-5, label="deep chain with consts eval")


@case("const-only shared siblings stay separate and 2-cluster horizontal cycle trap stays acyclic")
def const_shared_siblings_and_two_cluster_cycle_trap(ctx):
    fg = ctx.solution

    # (a) Siblings sharing ONLY a const node must stay in 2 separate kernels
    g_const = fg.Graph()
    g_const.add_input("x", (2, 4))
    g_const.add_input("y", (2, 4))
    g_const.add_const("c", np.float32(1.5))
    g_const.add_node("a", "add", ("x", "c"))
    g_const.add_node("b", "add", ("y", "c"))
    g_const.set_outputs(["a", "b"])

    plan_c = fg.fuse_elementwise(g_const)
    _verify_plan_invariants(fg, plan_c)
    check.equal(len(plan_c.kernels), 2, label="siblings sharing only a const must not merge")
    cluster_c = {n: idx for idx, k in enumerate(plan_c.kernels) for n in k.nodes}
    check.that(cluster_c["a"] != cluster_c["b"], "const-only siblings must remain in different kernels")

    # (b) 2-cluster cycle trap: a1 -> m1 -> b1 and b2 -> m2 -> a2 where {a1, a2} share x
    # and {b1, b2} share y. Each pair is convex alone, but merging both forms a 2-cycle.
    g_cyc = fg.Graph()
    g_cyc.add_input("x", (4, 4))
    g_cyc.add_input("y", (4, 4))
    g_cyc.add_input("w1", (4, 4), is_weight=True)
    g_cyc.add_input("w2", (4, 4), is_weight=True)
    g_cyc.add_node("a1", "relu", ("x",))
    g_cyc.add_node("m1", "matmul", ("a1", "w1"))
    g_cyc.add_node("b1", "add", ("m1", "y"))
    g_cyc.add_node("b2", "tanh", ("y",))
    g_cyc.add_node("m2", "matmul", ("b2", "w2"))
    g_cyc.add_node("a2", "add", ("m2", "x"))
    g_cyc.set_outputs(["b1", "a2"])

    plan_cyc = fg.fuse_elementwise(g_cyc)
    _verify_plan_invariants(fg, plan_cyc)

    rng = np.random.default_rng(41)
    ins = {
        "x": rng.standard_normal((4, 4)).astype(np.float32),
        "y": rng.standard_normal((4, 4)).astype(np.float32),
        "w1": rng.standard_normal((4, 4)).astype(np.float32),
        "w2": rng.standard_normal((4, 4)).astype(np.float32),
    }
    for got, exp in zip(fg.eval_plan(plan_cyc, ins), fg.eval_graph(g_cyc, ins)):
        check.allclose(got, exp, rtol=1e-4, atol=1e-5, label="2-cluster cycle trap eval")


@case("view live-outs, contiguous view graph outputs, reduction output_shape, and out-of-order eval")
def view_live_outs_reduction_shape_and_order_errors(ctx):
    fg = ctx.solution

    # (c) Fused chain {a, b}: a is consumed outside only via reshape(a), and b is returned via reshape(b)
    g = fg.Graph()
    g.add_input("x", (2, 4))
    g.add_input("w", (8, 2), is_weight=True)
    g.add_node("a", "relu", ("x",))
    g.add_node("b", "exp", ("a",))
    g.add_node("va", "reshape", ("a",), {"shape": (1, 8)})
    g.add_node("m", "matmul", ("va", "w"))
    g.add_node("vb", "reshape", ("b",), {"shape": (8,)})
    g.set_outputs(["m", "vb"])

    plan = fg.fuse_elementwise(g)
    _verify_plan_invariants(fg, plan)
    k_ew = next(k for k in plan.kernels if k.kind == "elementwise")
    check.equal(set(k_ew.nodes), {"a", "b"}, label="a and b fuse into one elementwise kernel")
    check.equal(set(k_ew.outputs), {"a", "b"}, label="both view-consumed a and view-returned b stay in kernel outputs")

    rng = np.random.default_rng(43)
    ins = {
        "x": rng.standard_normal((2, 4)).astype(np.float32),
        "w": rng.standard_normal((8, 2)).astype(np.float32),
    }
    for got, exp in zip(fg.eval_plan(plan, ins), fg.eval_graph(g, ins)):
        check.allclose(got, exp, rtol=1e-4, atol=1e-5, label="view live-out and contiguous view output eval")

    # (d) Direct _build_kernel_from_cluster(..., kind="reduction") with row and scalar outputs (scalar last)
    g_red = fg.Graph()
    g_red.add_input("x", (3, 4))
    g_red.add_node("row_out", "relu", ("x",))
    g_red.add_node("red", "sum", ("row_out",), {"dim": -1, "keepdim": True})
    g_red.add_node("sc_out", "rsqrt", ("red",))
    g_red.set_outputs(["row_out", "sc_out"])
    fg.infer_types(g_red)
    k_red = fg._build_kernel_from_cluster(
        g_red,
        ["row_out", "red", "sc_out"],
        [{"row_out", "red", "sc_out"}],
        "k0_reduction",
        "reduction",
    )
    check.equal(k_red.outputs, ("row_out", "sc_out"), label="reduction kernel preserves output order")
    check.equal(k_red.output_shape, (3, 4), label="reduction kernel chooses largest output shape")

    # (e) eval_plan raises GraphError on an out-of-order KernelPlan
    bad_plan = fg.KernelPlan(plan.graph, list(reversed(plan.kernels)), list(plan.outputs))
    check.raises(
        fg.GraphError,
        fg.eval_plan,
        bad_plan,
        ins,
        label="eval_plan rejects out-of-order KernelPlan",
    )

"""Tests for forge-mincut-partition, a lesson of the chain `forge`."""

import math

import numpy as np

from learnai.judge import case, check


def _run_partitioned(fg, joint, fwd, bwd, saved, fwd_feed, tan_feed, label):
    fwd.validate()
    bwd.validate()
    joint_outs = fg.eval_graph(joint, {**fwd_feed, **tan_feed})
    # Split expected outputs by forward vs backward count
    n_bwd = len(bwd.outputs)
    n_fwd = len(joint_outs) - n_bwd
    check.equal(
        len(fwd.outputs),
        n_fwd + len(saved),
        label=f"{label}: fwd_graph output count must equal fwd_outs + saved_names",
    )
    fwd_res = fg.eval_graph(fwd, fwd_feed)
    fwd_outs = fwd_res[:n_fwd]
    saved_vals = dict(zip(saved, fwd_res[n_fwd:]))
    bwd_outs = fg.eval_graph(bwd, {**saved_vals, **tan_feed})
    for i, (got, exp) in enumerate(zip(fwd_outs, joint_outs[:n_fwd])):
        check.allclose(got, exp, rtol=1e-4, atol=1e-6, label=f"{label}: fwd_out[{i}]")
    for i, (got, exp) in enumerate(zip(bwd_outs, joint_outs[n_fwd:])):
        check.allclose(got, exp, rtol=1e-4, atol=1e-6, label=f"{label}: bwd_out[{i}]")


def _cut_capacity(caps, src_side):
    total = 0.0
    for u in src_side:
        for v, cap in caps.get(u, {}).items():
            if v not in src_side:
                total += float(cap)
    return total


def _saved_activation_bytes(fg, joint, saved):
    typed = fg.infer_types(joint.clone())
    total = 0
    for name in saved:
        node = typed.node(name)
        if node.op == "const" or (node.op == "input" and node.attrs.get("is_weight", False)):
            continue
        total += node.type.nbytes
    return total


@case("worked example: Edmonds-Karp and min-cut saves small input x instead of expanded relu z", public=True)
def worked_example(ctx):
    # Catches saves_all_boundary_nodes
    fg = ctx.solution
    caps = {
        "s": {"a": 10.0, "b": 5.0},
        "a": {"b": 15.0, "t": 5.0},
        "b": {"t": 10.0},
        "t": {},
    }
    flow, src_side = fg.edmonds_karp(caps, "s", "t")
    check.allclose(flow, 15.0, rtol=1e-6, atol=1e-6, label="worked example max flow")
    check.that("s" in src_side and "t" not in src_side, "source in source_side, sink not in source_side")
    check.allclose(
        _cut_capacity(caps, src_side),
        flow,
        rtol=1e-6,
        atol=1e-6,
        label="worked example cut capacity must equal max flow",
    )
    check.equal(caps["s"]["a"], 10.0, label="edmonds_karp must not mutate capacities")

    g = fg.Graph()
    g.add_input("x", (1, 4), "float32")
    g.add_input("dy", (4, 4), "float32")
    g.add_node("h", "expand", ("x",), {"shape": (4, 4)})
    g.add_node("z", "relu", ("h",))
    g.add_node("loss", "sum", ("z",), {"dim": None, "keepdim": False})
    g.add_node("dz", "mul", ("z", "dy"))
    g.add_node("dx", "sum", ("dz",), {"dim": 0, "keepdim": True})
    g.set_outputs(["loss", "dx"])
    fg.infer_types(g)

    fwd, bwd, saved = fg.mincut_partition(g, ["x"], ["dy"])
    check.equal(saved, ["x"], label="must save x (16 B) instead of z (64 B)")
    check.at_most("saved_bytes", _saved_activation_bytes(fg, g, saved), 16, unit="bytes")
    check.that("h" in bwd and "z" in bwd, "h and z must be recomputed in bwd_graph")

    x = np.array([[1.0, -2.0, 3.0, -0.5]], dtype=np.float32)
    dy = np.ones((4, 4), dtype=np.float32)
    _run_partitioned(fg, g, fwd, bwd, saved, {"x": x}, {"dy": dy}, "worked example")
    fwd_res = fg.eval_graph(fwd, {"x": x})
    check.allclose(fwd_res[0], np.array(16.0, dtype=np.float32), label="worked example loss")
    bwd_dx = fg.eval_graph(bwd, {"x": fwd_res[1], "dy": dy})[0]
    check.allclose(bwd_dx, np.array([[4.0, 0.0, 12.0, 0.0]], dtype=np.float32), label="worked example dx")


@case("edmonds_karp reroutes flow via reverse residual edges and handles infinite paths", public=True)
def edmonds_karp_reverse_and_inf(ctx):
    # Catches edmonds_karp_missing_reverse_edges
    fg = ctx.solution
    # Shortest path s->u->v->t (length 3) saturates u->v; second unit of flow MUST push back along v->u!
    caps = {
        "s": {"u": 1.0, "a1": 1.0},
        "u": {"v": 1.0, "b1": 1.0},
        "v": {"t": 1.0},
        "a1": {"a2": 1.0},
        "a2": {"v": 1.0},
        "b1": {"b2": 1.0},
        "b2": {"t": 1.0},
        "t": {},
    }
    flow, src_side = fg.edmonds_karp(caps, "s", "t")
    check.allclose(flow, 2.0, rtol=1e-6, atol=1e-6, label="max flow requiring reverse edge pushback")
    check.that("s" in src_side and "t" not in src_side, "valid s-t cut on reverse-edge graph")
    check.allclose(
        _cut_capacity(caps, src_side),
        flow,
        rtol=1e-6,
        atol=1e-6,
        label="reverse-edge cut capacity must equal max flow",
    )

    # Infinite-capacity path must return math.inf without NaN
    inf_caps = {"s": {"a": math.inf}, "a": {"t": math.inf}, "t": {}}
    inf_flow, _ = fg.edmonds_karp(inf_caps, "s", "t")
    check.that(math.isinf(inf_flow) and inf_flow > 0, "infinite path must return +inf flow")


@case("banned_ops (matmul) are never recomputed in bwd_graph even when input is smaller", public=True)
def banned_matmul_never_recomputed(ctx):
    # Catches allows_recomputing_banned_ops
    fg = ctx.solution
    g = fg.Graph()
    g.add_input("x", (2, 4), "float32")
    g.add_input("w", (4, 8), "float32", is_weight=True)
    g.add_input("dy", (2, 8), "float32")
    g.add_node("mm", "matmul", ("x", "w"))  # 64 B, larger than x (32 B), but BANNED from recompute!
    g.add_node("act", "relu", ("mm",))
    g.add_node("out", "sum", ("act",), {"dim": None, "keepdim": False})
    g.add_node("grad", "mul", ("act", "dy"))
    g.set_outputs(["out", "grad"])
    fg.infer_types(g)

    fwd, bwd, saved = fg.mincut_partition(g, ["x", "w"], ["dy"], banned_ops=("matmul",))
    check.that(
        not any(n.op == "matmul" for n in bwd.nodes.values()),
        "banned op 'matmul' must never appear in bwd_graph",
    )
    check.that("mm" in saved or "act" in saved, "cut must occur at or after banned matmul")
    check.at_most("saved_bytes", _saved_activation_bytes(fg, g, saved), 64, unit="bytes")

    x = ctx.randn(2, 4)
    w = ctx.randn(4, 8)
    dy = ctx.randn(2, 8)
    _run_partitioned(fg, g, fwd, bwd, saved, {"x": x, "w": w}, {"dy": dy}, "banned matmul")


@case("zero-copy view ops have infinite save cost and are always recomputed in backward", public=True)
def views_never_saved(ctx):
    # Catches saves_view_instead_of_recomputing
    fg = ctx.solution
    g = fg.Graph()
    g.add_input("x", (8, 4), "float32")  # 128 B
    g.add_input("dy", (2, 4), "float32")
    # Slice s is only 32 B, smaller than x (128 B), but it is a VIEW_OP (cost inf -> never save!)
    g.add_node("s", "slice", ("x",), {"starts": (0, 0), "stops": (2, 4), "steps": (1, 1)})
    g.add_node("loss", "sum", ("s",), {"dim": None, "keepdim": False})
    g.add_node("dz", "mul", ("s", "dy"))
    g.set_outputs(["loss", "dz"])
    fg.infer_types(g)

    fwd, bwd, saved = fg.mincut_partition(g, ["x"], ["dy"])
    check.that(
        not any(g.node(name).op in fg.VIEW_OPS for name in saved),
        f"zero-copy view op must never be saved; got saved={saved}",
    )
    check.equal(saved, ["x"], label="must save root x instead of view s")
    check.that("s" in bwd, "view s must be recomputed in bwd_graph")

    _run_partitioned(fg, g, fwd, bwd, saved, {"x": ctx.randn(8, 4)}, {"dy": ctx.randn(2, 4)}, "views recomputed")


@case("immutable weights and constants have 0 save cost; untyped joint_graph is not mutated")
def weights_are_free_to_save(ctx):
    # Catches charges_weights_full_bytes
    fg = ctx.solution
    g = fg.Graph()
    g.add_input("w", (16, 4), "float32", is_weight=True)  # 256 B, is_weight=True -> save cost 0
    g.add_const("c_big", np.ones((16, 4), dtype=np.float32), "float32")  # 256 B const -> save cost 0
    g.add_input("dy", (4,), "float32")
    g.add_node("h", "sum", ("w",), {"dim": 0, "keepdim": False})  # 16 B
    g.add_node("z", "relu", ("h",))  # 16 B
    g.add_node("ch", "sum", ("c_big",), {"dim": 0, "keepdim": False})  # 16 B
    g.add_node("cz", "relu", ("ch",))  # 16 B
    g.add_node("comb", "add", ("z", "cz"))  # 16 B
    g.add_node("loss", "sum", ("comb",), {"dim": None, "keepdim": False})
    g.add_node("dz", "mul", ("comb", "dy"))
    g.set_outputs(["loss", "dz"])
    # Intentionally do NOT call fg.infer_types(g): mincut_partition must infer on a clone

    fwd, bwd, saved = fg.mincut_partition(g, ["w"], ["dy"])
    check.that(
        g.node("h").type is None and g.node("z").type is None and g.node("comb").type is None,
        "mincut_partition must not mutate joint_graph",
    )
    check.that("w" in saved, "weight w has 0 save cost and must be saved over 16 B activation")
    check.that(
        bwd.node("w").attrs.get("is_weight") is True,
        "saved weight input w in bwd_graph must preserve is_weight=True",
    )
    check.at_most("saved_activation_bytes", _saved_activation_bytes(fg, g, saved), 0, unit="bytes")
    check.that(
        "z" in bwd and "h" in bwd and "cz" in bwd and "ch" in bwd,
        "cheap intermediates from free weight and const must recompute in backward",
    )

    _run_partitioned(fg, g, fwd, bwd, saved, {"w": ctx.randn(16, 4)}, {"dy": ctx.randn(4)}, "free weights and const")


@case("multi-step tangent closure keeps all backward-dependent nodes out of fwd_graph")
def multistep_tangent_closure(ctx):
    # Catches wrong_tangent_closure_direction
    fg = ctx.solution
    g = fg.Graph()
    g.add_input("x", (3, 4), "float32")
    g.add_input("dy", (3, 4), "float32")
    g.add_node("a", "tanh", ("x",))
    g.add_node("loss", "sum", ("a",), {"dim": None, "keepdim": False})
    # Multi-step backward chain depending on dy: t1 -> t2 -> t3
    g.add_node("t1", "mul", ("dy", "a"))
    g.add_node("t2", "add", ("t1", "x"))
    g.add_node("t3", "neg", ("t2",))
    g.set_outputs(["loss", "t3"])
    fg.infer_types(g)

    fwd, bwd, saved = fg.mincut_partition(g, ["x"], ["dy"])
    for bwd_only in ("dy", "t1", "t2", "t3"):
        check.that(bwd_only not in fwd, f"backward-only node {bwd_only!r} must not appear in fwd_graph")
    check.equal(bwd.outputs, ["t3"], label="bwd_graph outputs")

    _run_partitioned(fg, g, fwd, bwd, saved, {"x": ctx.randn(3, 4)}, {"dy": ctx.randn(3, 4)}, "tangent closure")


@case("bottleneck chain chooses the minimum-byte activation cut between two matmuls")
def bottleneck_cut_between_matmuls(ctx):
    fg = ctx.solution
    g = fg.Graph()
    g.add_input("x", (4, 8), "float32")
    g.add_input("w1", (8, 16), "float32", is_weight=True)
    g.add_input("w2", (16, 2), "float32", is_weight=True)
    g.add_input("dy", (4, 8), "float32")
    # mm1: (4, 16) = 256 B (banned), mm2: (4, 2) = 32 B (bottleneck! banned)
    g.add_node("mm1", "matmul", ("x", "w1"))
    g.add_node("h1", "silu", ("mm1",))  # 256 B
    g.add_node("mm2", "matmul", ("h1", "w2"))  # 32 B
    g.add_node("h2", "exp", ("mm2",))  # 32 B
    g.add_node("wide", "expand", ("h2",), {"shape": (4, 2)})
    g.add_node("h3", "add", ("wide", "mm2"))  # 32 B
    # Expand back to (4, 8) via tiled matmul-free path: sum -> expand -> mul
    g.add_node("s", "sum", ("h3",), {"dim": -1, "keepdim": True})  # (4, 1) = 16 B!
    g.add_node("big", "expand", ("s",), {"shape": (4, 8)})  # 128 B view
    g.add_node("act", "relu", ("big",))  # 128 B
    g.add_node("loss", "sum", ("act",), {"dim": None, "keepdim": False})
    g.add_node("grad", "mul", ("act", "dy"))
    g.set_outputs(["loss", "grad"])
    fg.infer_types(g)

    fwd, bwd, saved = fg.mincut_partition(g, ["x", "w1", "w2"], ["dy"], banned_ops=("matmul",))
    # Minimum cut after banned mm2 is s (4, 1) = 16 B!
    check.equal(saved, ["s"], label="min-cut must pick the 16 B bottleneck s")
    check.at_most("saved_bytes", _saved_activation_bytes(fg, g, saved), 16, unit="bytes")
    check.that(not any(n.op == "matmul" for n in bwd.nodes.values()), "no matmul in bwd")

    feed_f = {"x": ctx.randn(4, 8), "w1": ctx.randn(8, 16), "w2": ctx.randn(16, 2)}
    _run_partitioned(fg, g, fwd, bwd, saved, feed_f, {"dy": ctx.randn(4, 8)}, "bottleneck chain")


@case("property: random joint graphs preserve exact values, never recompute banned ops, and never save views")
def property_random_joint_partitions(ctx):
    fg = ctx.solution

    def prop(rng):
        b = int(rng.integers(2, 5))
        d_in = int(rng.integers(2, 5))
        d_mid = int(rng.integers(4, 9))
        d_out = int(rng.integers(2, 5))

        g = fg.Graph()
        g.add_input("x", (b, d_in), "float32")
        g.add_input("w1", (d_in, d_mid), "float32", is_weight=True)
        g.add_input("w2", (d_mid, d_out), "float32", is_weight=True)
        g.add_input("dy", (b, d_out), "float32")

        g.add_node("m1", "matmul", ("x", "w1"))
        g.add_node("a1", "relu", ("m1",))
        g.add_node("m2", "matmul", ("a1", "w2"))
        g.add_node("a2", "tanh", ("m2",))
        g.add_node("loss", "sum", ("a2",), {"dim": None, "keepdim": False})

        # Backward uses a2 and a1
        g.add_node("g2", "mul", ("a2", "dy"))
        g.add_node("g2_sum", "sum", ("g2",), {"dim": -1, "keepdim": True})
        g.add_node("g1", "mul", ("a1", "g2_sum"))
        g.set_outputs(["loss", "g1"])
        fg.infer_types(g)

        fwd, bwd, saved = fg.mincut_partition(g, ["x", "w1", "w2"], ["dy"], banned_ops=("matmul",))
        check.that(not any(n.op == "matmul" for n in bwd.nodes.values()), "matmul must stay in fwd")
        check.that(not any(g.node(n).op in fg.VIEW_OPS for n in saved), "views must never be saved")

        # Optimal cut cannot exceed saving m1 + m2 (each banned matmul output)
        opt_bound = g.node("m1").type.nbytes + g.node("m2").type.nbytes
        check.at_most("saved_bytes", _saved_activation_bytes(fg, g, saved), opt_bound, unit="bytes")

        feed_f = {
            "x": rng.standard_normal((b, d_in)).astype(np.float32),
            "w1": rng.standard_normal((d_in, d_mid)).astype(np.float32),
            "w2": rng.standard_normal((d_mid, d_out)).astype(np.float32),
        }
        _run_partitioned(
            fg,
            g,
            fwd,
            bwd,
            saved,
            feed_f,
            {"dy": rng.standard_normal((b, d_out)).astype(np.float32)},
            "property trial",
        )

    check.forall(prop, trials=8)

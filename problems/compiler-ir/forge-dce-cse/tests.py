"""Tests for forge-dce-cse, a lesson of the chain `forge`."""

import numpy as np

from learnai.judge import case, check


def _assert_same_outputs(fg, g_orig, g_opt, feed, label):
    g_opt.validate()
    orig_outs = fg.eval_graph(g_orig, feed)
    opt_outs = fg.eval_graph(g_opt, feed)
    check.equal(len(opt_outs), len(orig_outs), label=f"{label}: output count")
    for idx, (got, exp) in enumerate(zip(opt_outs, orig_outs)):
        tag = f"{label}[{idx}]" if len(orig_outs) > 1 else label
        check.shape(got, exp.shape, label=tag)
        check.that(got.dtype == exp.dtype, f"{tag}: dtype {got.dtype} != expected {exp.dtype}")
        if np.issubdtype(exp.dtype, np.floating):
            check.allclose(got, exp, rtol=1e-4, atol=1e-6, label=tag)
        else:
            check.equal(got, exp, label=tag)


@case("worked example: DCE + commutative CSE preserving non-weight inputs and sub", public=True)
def worked_example(ctx):
    fg = ctx.solution
    g = fg.Graph()
    g.add_input("a", (3,), "float32")
    g.add_input("b", (3,), "float32")
    g.add_input("unused", (3,), "float32")
    g.add_node("dead", "exp", ("a",))
    g.add_node("s1", "add", ("a", "b"))
    g.add_node("s2", "add", ("b", "a"))
    g.add_node("d1", "sub", ("a", "b"))
    g.add_node("d2", "sub", ("b", "a"))
    g.add_node("prod", "mul", ("s1", "s2"))
    g.add_node("diff_sum", "add", ("d1", "d2"))
    g.add_node("out", "add", ("prod", "diff_sum"))
    g.set_outputs(["out"])

    g_dce = fg.eliminate_dead_code(g)
    check.that("dead" in g, "eliminate_dead_code must not mutate the input graph")
    check.that("dead" not in g_dce, "DCE must remove unreachable node 'dead'")
    check.that("unused" in g_dce, "DCE must preserve unused non-weight runtime input 'unused'")
    check.at_most("nodes_after_dce", len(g_dce), 10, unit="nodes")

    g_opt = fg.eliminate_common_subexpressions(g_dce)
    check.that("s1" in g_dce and "s2" in g_dce, "CSE must not mutate its input graph")
    check.that(
        ("s1" in g_opt) ^ ("s2" in g_opt),
        "CSE must merge commutative duplicates s1=add(a,b) and s2=add(b,a) into one node",
    )
    check.that(
        "d1" in g_opt and "d2" in g_opt,
        "CSE must NOT merge non-commutative d1=sub(a,b) and d2=sub(b,a)",
    )
    check.at_most("nodes_after_cse", len(g_opt), 9, unit="nodes")

    vals = {
        "a": np.array([1.0, 2.0, -1.0], dtype=np.float32),
        "b": np.array([3.0, -0.5, 2.0], dtype=np.float32),
        "unused": np.zeros(3, dtype=np.float32),
    }
    _assert_same_outputs(fg, g, g_opt, vals, "worked example")
    got = fg.eval_graph(g_opt, vals)[0]
    check.allclose(got, np.array([16.0, 2.25, 1.0], dtype=np.float32), label="worked example values")


@case("replace_all_uses rewrites node inputs and graph outputs in place", public=True)
def replace_uses_contract(ctx):
    fg = ctx.solution
    g = fg.Graph()
    g.add_input("x", (3,), "float32")
    g.add_input("y", (3,), "float32")
    g.add_node("sq", "mul", ("x", "x"))
    g.add_node("z", "add", ("sq", "y"))
    g.set_outputs(["x", "z"])

    fg.replace_all_uses(g, "x", "y")
    check.equal(g.node("sq").inputs, ("y", "y"), label="both occurrences in mul(x, x) replaced")
    check.equal(g.outputs, ["y", "z"], label="graph.outputs must rewrite 'x' to 'y'")
    check.that("x" in g, "replace_all_uses must not delete the old node from graph.nodes")

    check.raises(fg.GraphError, fg.replace_all_uses, g, "missing", "y", label="missing old node")
    check.raises(fg.GraphError, fg.replace_all_uses, g, "y", "missing", label="missing new node")


@case("DCE removes multi-step dead chains, dead constants, and unused weights", public=True)
def dce_chains_and_weights(ctx):
    fg = ctx.solution
    g = fg.Graph()
    g.add_input("x", (2, 3), "float32", is_weight=False)
    g.add_input("unused_rt", (2, 3), "float32", is_weight=False)
    g.add_input("w_used", (3, 2), "float32", is_weight=True)
    g.add_input("w_dead", (3, 3), "float32", is_weight=True)
    g.add_const("c_dead", 7.0, "float32")
    # Multi-step dead chain: d1 -> d2 -> d3 (only d3 has 0 users initially)
    g.add_node("d1", "add", ("x", "c_dead"))
    g.add_node("d2", "relu", ("d1",))
    g.add_node("d3", "matmul", ("d2", "w_dead"))
    # Live path
    g.add_node("live", "matmul", ("x", "w_used"))
    g.set_outputs(["live"])

    out = fg.eliminate_dead_code(g)
    check.that("unused_rt" in out and "unused_rt" in out.inputs, "unused runtime input must remain")
    for dead_name in ("w_dead", "c_dead", "d1", "d2", "d3"):
        check.that(
            dead_name not in out,
            f"DCE must remove dead node {dead_name!r} (multi-step backward reachability)",
        )
    check.equal(out.inputs, ["x", "unused_rt", "w_used"], label="kept input order")
    check.at_most("nodes_after_dce", len(out), 4, unit="nodes")

    feed = {
        "x": ctx.randn(2, 3),
        "unused_rt": np.zeros((2, 3), dtype=np.float32),
        "w_used": ctx.randn(3, 2),
        "w_dead": ctx.randn(3, 3),
    }
    _assert_same_outputs(fg, g, out, feed, "DCE chains and weights")


@case("CSE merges commutative ops and identical constants, keeps non-commutative distinct", public=True)
def cse_commutativity_and_constants(ctx):
    fg = ctx.solution
    g = fg.Graph()
    g.add_input("a", (2, 2), "float32")
    g.add_input("b", (2, 2), "float32")
    # Identical vs distinct constants
    g.add_const("c1", 2.0, "float32")
    g.add_const("c2", 2.0, "float32")  # identical to c1 -> merge
    g.add_const("c_int", 2, "int64")  # different dtype -> distinct
    g.add_const("c_2d", [[2.0]], "float32")  # different shape (1, 1) vs (1,) -> distinct
    # Commutative duplicates
    g.add_node("m1", "mul", ("a", "b"))
    g.add_node("m2", "mul", ("b", "a"))  # merge with m1
    g.add_node("e1", "eq", ("a", "b"))
    g.add_node("e2", "eq", ("b", "a"))  # merge with e1
    # Non-commutative pairs that must stay distinct
    g.add_node("dv1", "div", ("a", "b"))
    g.add_node("dv2", "div", ("b", "a"))
    g.add_node("mm1", "matmul", ("a", "b"))
    g.add_node("mm2", "matmul", ("b", "a"))
    # Combine everything into live outputs
    g.add_node("t1", "add", ("m1", "m2"))
    g.add_node("t2", "add", ("dv1", "dv2"))
    g.add_node("t3", "add", ("mm1", "mm2"))
    g.add_node("t4", "add", ("c1", "c2"))
    g.add_node("t5", "add", ("t1", "t2"))
    g.add_node("t6", "add", ("t3", "t4"))
    g.add_node("t7", "add", ("t5", "t6"))
    g.add_node("out_f", "add", ("t7", "c_2d"))
    g.add_node("out_i", "add", ("c_int", "c_int"))
    g.add_node("out_b", "where", ("e1", "e2", "e1"))
    g.set_outputs(["out_f", "out_i", "out_b"])

    opt = fg.eliminate_common_subexpressions(g)
    # 24 original nodes minus 3 merged duplicates (c2, m2, e2) = 21
    check.at_most("nodes_after_cse", len(opt), 21, unit="nodes")
    check.equal(len(opt), 21, label="distinct constants and non-commutative ops must not be falsely merged")
    check.that("c_2d" in opt, "const c_2d with shape (1, 1) must not merge with shape (1,) const")
    check.that("c_int" in opt, "int64 const must not merge with float32 const")
    check.that("dv1" in opt and "dv2" in opt, "div(a, b) and div(b, a) must stay distinct")
    check.that("mm1" in opt and "mm2" in opt, "matmul(a, b) and matmul(b, a) must stay distinct")
    check.that("a" in opt and "b" in opt, "input nodes must never be merged")

    a = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    b = np.array([[2.0, -1.0], [0.5, 3.0]], dtype=np.float32)
    _assert_same_outputs(fg, g, opt, {"a": a, "b": b}, "CSE commutativity & constants")


@case("cascading CSE collapses multi-level duplicate subgraphs in one pass")
def cse_cascading(ctx):
    fg = ctx.solution
    g = fg.Graph()
    g.add_input("a", (3, 4), "float32")
    g.add_input("b", (3, 4), "float32")
    g.add_node("s1", "add", ("a", "b"))
    g.add_node("s2", "add", ("b", "a"))
    g.add_node("e1", "exp", ("s1",))
    g.add_node("e2", "exp", ("s2",))
    g.add_node("r1", "relu", ("e1",))
    g.add_node("r2", "relu", ("e2",))
    g.add_node("out", "mul", ("r1", "r2"))
    g.set_outputs(["out"])

    opt = fg.eliminate_common_subexpressions(g)
    # Must collapse s2->s1, e2->e1, r2->r1 leaving 6 nodes: a, b, s1, e1, r1, out
    check.at_most("nodes_after_cse", len(opt), 6, unit="nodes")
    feed = {"a": ctx.randn(3, 4), "b": ctx.randn(3, 4)}
    _assert_same_outputs(fg, g, opt, feed, "cascading CSE")


@case("CSE includes semantic attrs (dim, keepdim, dims, shape, slice) in its key")
def cse_attrs_distinction(ctx):
    fg = ctx.solution
    g = fg.Graph()
    g.add_input("x", (2, 3, 4), "float32")
    g.add_input("v", (1, 3, 1), "float32")
    g.add_node("sum0", "sum", ("x",), {"dim": 0, "keepdim": False})
    g.add_node("sum1", "sum", ("x",), {"dim": 1, "keepdim": False})
    g.add_node("sum0_k", "sum", ("x",), {"dim": 0, "keepdim": True})
    g.add_node("sum0_dup", "sum", ("x",), {"dim": 0, "keepdim": False})  # merges with sum0
    g.add_node("p1", "permute", ("x",), {"dims": (0, 2, 1)})
    g.add_node("p2", "permute", ("x",), {"dims": (2, 1, 0)})
    g.add_node("r1", "reshape", ("x",), {"shape": (2, 12)})
    g.add_node("r2", "reshape", ("x",), {"shape": [2, 12]})  # list vs tuple -> merges with r1
    g.add_node("sl1", "slice", ("x",), {"starts": (0, 0, 0), "stops": (2, 2, 4), "steps": (1, 1, 1)})
    g.add_node("sl2", "slice", ("x",), {"starts": (0, 1, 0), "stops": (2, 3, 4), "steps": (1, 1, 1)})
    g.add_node("sl3", "slice", ("x",), {"starts": (0, 0, 0), "stops": (2, 2, 4), "steps": (1, 1, 2)})
    g.add_node("ex1", "expand", ("v",), {"shape": (2, 3, 4)})
    g.add_node("ex2", "expand", ("v",), {"shape": (4, 3, 2)})
    g.add_node("ex1_dup", "expand", ("v",), {"shape": (2, 3, 4)})  # merges with ex1
    g.set_outputs(
        [
            "sum0",
            "sum1",
            "sum0_k",
            "sum0_dup",
            "p1",
            "p2",
            "r1",
            "r2",
            "sl1",
            "sl2",
            "sl3",
            "ex1",
            "ex2",
            "ex1_dup",
        ]
    )

    opt = fg.eliminate_common_subexpressions(g)
    # 16 original nodes minus 3 true duplicates (sum0_dup, r2, ex1_dup) = 13
    check.at_most("nodes_after_cse", len(opt), 13, unit="nodes")
    check.equal(len(opt), 13, label="distinct attrs must not be falsely merged")
    check.that("sl1" in opt and "sl3" in opt, "slices differing only in steps must stay distinct")
    check.that("ex1" in opt and "ex2" in opt, "expands differing in shape must stay distinct")
    _assert_same_outputs(
        fg,
        g,
        opt,
        {"x": ctx.randn(2, 3, 4), "v": ctx.randn(1, 3, 1)},
        "CSE semantic attrs",
    )


@case("CSE remaps duplicate graph outputs and deep-copies constant arrays")
def cse_duplicate_outputs_and_immutability(ctx):
    fg = ctx.solution
    g = fg.Graph()
    g.add_input("a", (4,), "float32")
    g.add_input("b", (4,), "float32")
    g.add_const("k", np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32))
    g.add_node("s1", "add", ("a", "b"))
    g.add_node("s2", "add", ("b", "a"))
    g.add_node("y", "add", ("s1", "k"))
    g.set_outputs(["s1", "s2", "y"])

    opt = fg.eliminate_common_subexpressions(g)
    check.equal(len(opt.outputs), 3, label="output arity preserved")
    check.equal(opt.outputs[0], opt.outputs[1], label="duplicate outputs remap to same node")
    check.at_most("nodes_after_cse", len(opt), 5, unit="nodes")

    # Mutating opt's constant array must not mutate original graph's constant array
    opt.node("k").attrs["value"][0] = 999.0
    check.equal(float(g.node("k").attrs["value"][0]), 1.0, label="original const array unchanged")

    # Restore and verify numerical equivalence on a fresh pass
    opt2 = fg.eliminate_common_subexpressions(g)
    _assert_same_outputs(fg, g, opt2, {"a": ctx.randn(4), "b": ctx.randn(4)}, "duplicate outputs")


@case("seeded duplicated subgraphs: exact node reduction and semantic preservation")
def seeded_duplicated_dags(ctx):
    fg = ctx.solution
    for trial in range(5):
        rng = ctx.child_rng(trial)
        g = fg.Graph()
        g.add_input("a", (2, 4), "float32")
        g.add_input("b", (2, 4), "float32")
        g.add_input("unused_w", (2, 4), "float32", is_weight=True)

        # Build two identical 3-op subtrees with swapped commutative inputs + 1 dead 2-op chain
        g.add_node("u1", "add", ("a", "b"))
        g.add_node("u2", "add", ("b", "a"))
        g.add_node("v1", "tanh", ("u1",))
        g.add_node("v2", "tanh", ("u2",))
        g.add_node("w1", "mul", ("v1", "a"))
        g.add_node("w2", "mul", ("a", "v2"))
        g.add_node("dead1", "exp", ("unused_w",))
        g.add_node("dead2", "silu", ("dead1",))
        g.add_node("out", "add", ("w1", "w2"))
        g.set_outputs(["out"])

        opt = fg.eliminate_common_subexpressions(fg.eliminate_dead_code(g))
        # Surviving nodes: a, b, u1, v1, w1, out = 6 nodes (from 12 original)
        check.at_most("nodes_after_cse", len(opt), 6, unit="nodes")
        feed = {
            "a": rng.standard_normal((2, 4)).astype(np.float32),
            "b": rng.standard_normal((2, 4)).astype(np.float32),
            "unused_w": rng.standard_normal((2, 4)).astype(np.float32),
        }
        _assert_same_outputs(fg, g, opt, feed, f"seeded trial {trial}")

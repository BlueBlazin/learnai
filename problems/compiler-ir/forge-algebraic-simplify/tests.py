"""Tests for forge-algebraic-simplify, a lesson of the chain `forge`."""

import numpy as np

from learnai.judge import case, check


def _assert_same_outputs(fg, g_orig, g_opt, feed, label):
    g_opt.validate()
    with np.errstate(invalid="ignore", divide="ignore"):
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


def _compute_count(g):
    return sum(1 for n in g.nodes.values() if n.op not in ("input", "const"))


@case("worked example: constant folding, identities, and fixed-point permute cancellation", public=True)
def worked_example(ctx):
    fg = ctx.solution
    g = fg.Graph()
    g.add_input("x", (2, 3), "float32")
    g.add_const("c2", 2.0, "float32")
    g.add_const("c3", 3.0, "float32")
    g.add_node("c5", "add", ("c2", "c3"))
    g.add_const("zero", 0.0, "float32")
    g.add_const("one", 1.0, "float32")
    g.add_node("t1", "add", ("x", "zero"))
    g.add_node("t2", "mul", ("t1", "one"))
    g.add_node("t3", "neg", ("t2",))
    g.add_node("t4", "neg", ("t3",))
    g.add_node("p1", "permute", ("t4",), {"dims": (1, 0)})
    g.add_node("p2", "permute", ("p1",), {"dims": (1, 0)})
    g.add_node("y", "add", ("p2", "c5"))
    g.set_outputs(["y"])

    opt = fg.simplify_algebra(g)
    check.equal(len(g), 13, label="simplify_algebra must not mutate input graph")
    check.at_most("compute_ops", _compute_count(opt), 1, unit="ops")
    check.at_most("total_nodes", len(opt), 3, unit="nodes")

    x = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)
    _assert_same_outputs(fg, g, opt, {"x": x}, "worked example")
    got = fg.eval_graph(opt, {"x": x})[0]
    expected = np.array([[6.0, 7.0, 8.0], [9.0, 10.0, 11.0]], dtype=np.float32)
    check.allclose(got, expected, label="worked example values")


@case("fold_constants evaluates multi-step constant subgraphs and drops dead intermediates", public=True)
def fold_constants_multistep(ctx):
    # Catches fold_constants_skips_dce
    fg = ctx.solution
    g = fg.Graph()
    g.add_input("x", (2, 2), "float32")
    g.add_const("a", [[1.0, 2.0], [3.0, 4.0]], "float32")
    g.add_const("b", [[2.0, 0.0], [0.0, 2.0]], "float32")
    g.add_node("mm", "matmul", ("a", "b"))
    g.add_node("shifted", "add", ("mm", "a"))
    g.add_node("out", "add", ("x", "shifted"))
    g.set_outputs(["out"])

    folded = fg.fold_constants(g)
    check.equal(len(g), 6, label="fold_constants must not mutate input graph")
    check.that("shifted" in folded and folded.node("shifted").op == "const", "folded subgraph must become const")
    for dead in ("a", "b", "mm"):
        check.that(dead not in folded, f"fold_constants must remove dead intermediate constant {dead!r}")
    check.at_most("nodes_after_fold", len(folded), 3, unit="nodes")

    x = ctx.randn(2, 2)
    _assert_same_outputs(fg, g, folded, {"x": x}, "fold_constants multistep")


@case("IEEE NaN/Inf guard: x*0 and x-x stay untouched unless assume_finite=True", public=True)
def ieee_nan_inf_guard(ctx):
    # Catches unsafe_zero_fold
    fg = ctx.solution
    g = fg.Graph()
    g.add_input("x", (4,), "float32")
    g.add_const("zero", 0.0, "float32")
    g.add_node("m1", "mul", ("x", "zero"))
    g.add_node("m2", "mul", ("zero", "x"))
    g.add_node("s", "sub", ("x", "x"))
    g.set_outputs(["m1", "m2", "s"])

    x_special = np.array([1.0, np.inf, -np.inf, np.nan], dtype=np.float32)

    safe = fg.simplify_algebra(g, assume_finite=False)
    _assert_same_outputs(fg, g, safe, {"x": x_special}, "assume_finite=False")
    with np.errstate(invalid="ignore"):
        m1_s, m2_s, s_s = fg.eval_graph(safe, {"x": x_special})
    for label, arr in (("x*0", m1_s), ("0*x", m2_s), ("x-x", s_s)):
        check.that(
            bool(np.isnan(arr[1]) and np.isnan(arr[2]) and np.isnan(arr[3])),
            f"{label} with assume_finite=False must keep NaN for inf/-inf/nan inputs",
        )

    fast = fg.simplify_algebra(g, assume_finite=True)
    check.at_most("compute_ops_assume_finite", _compute_count(fast), 0, unit="ops")
    m1_f, m2_f, s_f = fg.eval_graph(fast, {"x": x_special})
    zeros = np.zeros(4, dtype=np.float32)
    check.equal(m1_f, zeros, label="x*0 with assume_finite=True")
    check.equal(m2_f, zeros, label="0*x with assume_finite=True")
    check.equal(s_f, zeros, label="x-x with assume_finite=True")


@case("non-commutative identities: x-0, x/1, x**1 simplify while 0-x, 1/x, 1**x do not", public=True)
def non_commutative_identities(ctx):
    # Catches folds_non_commutative_left
    fg = ctx.solution
    g = fg.Graph()
    g.add_input("x", (3,), "float32")
    g.add_const("zero", 0.0, "float32")
    g.add_const("one", 1.0, "float32")
    # Should simplify away to x
    g.add_node("a1", "add", ("zero", "x"))
    g.add_node("s1", "sub", ("a1", "zero"))
    g.add_node("m1", "mul", ("one", "s1"))
    g.add_node("d1", "div", ("m1", "one"))
    g.add_node("p1", "pow", ("d1", "one"))
    # Must NOT simplify to x
    g.add_node("neg_x", "sub", ("zero", "x"))
    g.add_node("inv_x", "div", ("one", "x"))
    g.add_node("one_pow", "pow", ("one", "x"))
    g.set_outputs(["p1", "neg_x", "inv_x", "one_pow"])

    opt = fg.simplify_algebra(g)
    check.equal(opt.outputs[0], "x", label="right identities must collapse directly to x")
    check.at_most("compute_ops", _compute_count(opt), 3, unit="ops")

    x = np.array([2.0, -4.0, 0.5], dtype=np.float32)
    _assert_same_outputs(fg, g, opt, {"x": x}, "non-commutative identities")


@case("shape and dtype guard: int64 + float32(0.0) and rank-broadcasting + 0.0 stay intact")
def shape_and_dtype_promotion_guard(ctx):
    # Catches drops_dtype_shape_guard
    fg = ctx.solution
    g = fg.Graph()
    g.add_input("xi", (3,), "int64")
    g.add_input("xs", (), "float32")
    g.add_const("z_f32", 0.0, "float32")
    g.add_const("o_f32", 1.0, "float32")
    g.add_const("o_i64", 1, "int64")
    g.add_const("z_2d", [[0.0]], "float32")
    # Dtype promotion: int64 + float32(0.0) -> float32 (cannot replace with int64 xi)
    g.add_node("prom_add", "add", ("xi", "z_f32"))
    g.add_node("prom_mul", "mul", ("xi", "o_f32"))
    # div(int64, int64(1)) promotes to float32 (cannot replace with int64 xi)
    g.add_node("prom_div", "div", ("xi", "o_i64"))
    # Shape broadcast: () + (1, 1) -> (1, 1) (cannot replace with 0-D xs)
    g.add_node("bcast_add", "add", ("xs", "z_2d"))
    g.set_outputs(["prom_add", "prom_mul", "prom_div", "bcast_add"])

    opt = fg.simplify_algebra(g)
    feed = {
        "xi": np.array([1, 2, 3], dtype=np.int64),
        "xs": np.array(5.0, dtype=np.float32),
    }
    _assert_same_outputs(fg, g, opt, feed, "shape/dtype promotion guard")
    opt_div = fg.eval_graph(opt, feed)[2]
    check.that(opt_div.dtype == np.float32, "div(int64, int64(1)) must keep float32 output dtype")


@case("view rewrites: nested permute composition order, reshape, expand, and contiguous")
def view_algebraic_rewrites(ctx):
    # Catches wrong_permute_composition
    fg = ctx.solution
    g = fg.Graph()
    g.add_input("x", (2, 3, 4), "float32")
    # Non-symmetric nested permutes: (1, 2, 0) then (1, 0, 2) => (2, 1, 0), NOT (0, 2, 1)
    g.add_node("p1", "permute", ("x",), {"dims": (1, 2, 0)})
    g.add_node("p2", "permute", ("p1",), {"dims": (1, 0, 2)})
    # Nested reshape + no-op reshape
    g.add_node("r1", "reshape", ("x",), {"shape": (6, 4)})
    g.add_node("r2", "reshape", ("r1",), {"shape": (2, 12)})
    g.add_node("r_noop", "reshape", ("r2",), {"shape": (2, 12)})
    # No-op expand and double contiguous
    g.add_node("e_noop", "expand", ("x",), {"shape": (2, 3, 4)})
    g.add_node("c1", "contiguous", ("p2",))
    g.add_node("c2", "contiguous", ("c1",))
    g.set_outputs(["c2", "r_noop", "e_noop"])

    opt = fg.simplify_algebra(g)
    check.that("p1" not in opt, "nested permute p1 must be absorbed into p2")
    check.that("r1" not in opt, "nested reshape r1 must be absorbed into r2")
    check.that("r_noop" not in opt, "same-shape reshape must be eliminated")
    check.that("e_noop" not in opt, "same-shape expand must be eliminated")
    check.that(
        ("c1" in opt) ^ ("c2" in opt),
        "double contiguous must collapse c1 and c2 into a single contiguous node",
    )
    check.equal(
        sum(1 for n in opt.nodes.values() if n.op == "contiguous"),
        1,
        label="contiguous op count after collapsing double contiguous",
    )
    check.at_most("compute_ops", _compute_count(opt), 3, unit="ops")

    x = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    _assert_same_outputs(fg, g, opt, {"x": x}, "view algebraic rewrites")


@case("multi-pass cascade: constant fold -> identity rewrite -> CSE -> finite sub(a, a)")
def multipass_fixed_point_cascade(ctx):
    # Catches single_pass_only
    fg = ctx.solution
    g = fg.Graph()
    g.add_input("x", (2, 3, 4), "float32")
    g.add_const("c1", 3.0, "float32")
    g.add_const("c2", 3.0, "float32")
    g.add_node("cz", "sub", ("c1", "c2"))  # folds to 0.0
    # 3-step permute cycle: (1, 2, 0) -> (1, 2, 0) -> (1, 2, 0) == identity (needs >1 pass)
    g.add_node("p1", "permute", ("x",), {"dims": (1, 2, 0)})
    g.add_node("p2", "permute", ("p1",), {"dims": (1, 2, 0)})
    g.add_node("p3", "permute", ("p2",), {"dims": (1, 2, 0)})
    # Branch 1 and Branch 2 become identical after simplifying p3 -> x and + 0 -> x
    g.add_node("b1", "add", ("p3", "cz"))
    g.add_node("n1", "neg", ("x",))
    g.add_node("b2", "neg", ("n1",))
    # With assume_finite=True, after CSE merges b1 and b2 to x, sub(x, x) -> const 0!
    g.add_node("diff", "sub", ("b1", "b2"))
    g.set_outputs(["diff"])

    opt_safe = fg.simplify_algebra(g, assume_finite=False)
    # p1,p2,p3 -> x; cz -> 0; b1 -> x; b2 -> x; only diff = sub(x, x) remains
    check.at_most("compute_ops_safe", _compute_count(opt_safe), 1, unit="ops")
    x = ctx.randn(2, 3, 4)
    _assert_same_outputs(fg, g, opt_safe, {"x": x}, "cascade safe")

    opt_fast = fg.simplify_algebra(g, assume_finite=True)
    check.at_most("compute_ops_fast", _compute_count(opt_fast), 0, unit="ops")
    _assert_same_outputs(fg, g, opt_fast, {"x": x}, "cascade assume_finite")


@case("fold_constants preserves int64 and bool dtypes on constant expressions")
def fold_constants_int_and_bool(ctx):
    fg = ctx.solution
    g = fg.Graph()
    g.add_input("x", (3,), "float32")
    g.add_const("i1", [1, 2, 3], "int64")
    g.add_const("i2", [4, 2, 1], "int64")
    g.add_node("isum", "add", ("i1", "i2"))
    g.add_node("mask", "gt", ("i1", "i2"))
    g.add_node("y", "where", ("mask", "x", "x"))
    g.set_outputs(["isum", "mask", "y"])

    folded = fg.fold_constants(g)
    check.equal(folded.node("isum").type.dtype, "int64", label="folded int64 dtype")
    check.equal(folded.node("mask").type.dtype, "bool", label="folded bool dtype")
    _assert_same_outputs(fg, g, folded, {"x": ctx.randn(3)}, "fold int64 and bool")


@case("seeded random algebraic chains preserve exact numerical semantics and shrink graph")
def seeded_algebraic_chains(ctx):
    fg = ctx.solution
    for trial in range(5):
        rng = ctx.child_rng(trial)
        g = fg.Graph()
        g.add_input("x", (2, 4), "float32")
        g.add_const("z", 0.0, "float32")
        g.add_const("o", 1.0, "float32")
        g.add_const("k1", float(rng.uniform(-2.0, 2.0)), "float32")
        g.add_const("k2", float(rng.uniform(0.5, 2.0)), "float32")
        g.add_node("kprod", "mul", ("k1", "k2"))
        g.add_node("t1", "add", ("x", "z"))
        g.add_node("t2", "div", ("t1", "o"))
        g.add_node("t3", "neg", ("t2",))
        g.add_node("t4", "neg", ("t3",))
        g.add_node("t5", "reshape", ("t4",), {"shape": (8,)})
        g.add_node("t6", "reshape", ("t5",), {"shape": (2, 4)})
        g.add_node("out", "add", ("t6", "kprod"))
        g.set_outputs(["out"])

        opt = fg.simplify_algebra(g)
        check.at_most("compute_ops", _compute_count(opt), 1, unit="ops")
        x = rng.standard_normal((2, 4)).astype(np.float32)
        _assert_same_outputs(fg, g, opt, {"x": x}, f"seeded trial {trial}")

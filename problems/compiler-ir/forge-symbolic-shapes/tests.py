"""Tests for forge-symbolic-shapes, a lesson of the chain `forge`."""

from learnai.judge import case, check


@case("worked example: 0/1 specialization, static weight matmul, and runtime guard checks", public=True)
def worked_example(ctx):
    fg = ctx.solution
    g = fg.Graph()
    g.add_input("x", (1, 8, 16), "float32", is_weight=False)
    g.add_input("w", (16, 32), "float32", is_weight=True)
    g.add_node("y", "matmul", ("x", "w"))
    g.set_outputs(["y"])

    env = fg.ShapeEnv()
    sym = fg.infer_symbolic_shapes(g, env)

    check.equal(sym["x"][0], 1, label="x axis 0 specializes to concrete 1")
    check.that(isinstance(sym["x"][1], fg.SymDim), "x axis 1 (val=8) must be symbolic SymDim")
    check.equal(sym["w"], (16, 32), label="weight w keeps concrete shape")
    check.equal(sym["y"][0], 1, label="y axis 0")
    check.equal(sym["y"][1], sym["x"][1], label="y axis 1 propagates x_1")
    check.equal(sym["y"][2], 32, label="y axis 2 is concrete 32")

    check.that(
        fg.check_guards(env.guards, {"x": (1, 20, 16)}),
        "shape (1, 20, 16) satisfies x_0==1, x_1>=2, x_2==16",
    )
    check.that(
        not fg.check_guards(env.guards, {"x": (2, 20, 16)}),
        "shape (2, 20, 16) violates specialized guard x_0 == 1",
    )
    check.that(
        not fg.check_guards(env.guards, {"x": (1, 1, 16)}),
        "shape (1, 1, 16) violates dynamic guard x_1 >= 2",
    )
    check.that(
        not fg.check_guards(env.guards, {"x": (1, 20, 12)}),
        "shape (1, 20, 12) violates contracting equality guard x_2 == 16",
    )


@case("ShapeEnv.bind_dim enforces 0/1 specialization and >= 2 guards", public=True)
def zero_one_specialization_rule(ctx):
    # Catches no_zero_one_specialization and missing_ge2_guard
    fg = ctx.solution
    env = fg.ShapeEnv()
    d0 = env.bind_dim("s0", 0)
    d1 = env.bind_dim("s1", 1)
    d8 = env.bind_dim("s2", 8)

    check.that(type(d0) is int and d0 == 0, "bind_dim('s0', 0) must return concrete int 0")
    check.that(type(d1) is int and d1 == 1, "bind_dim('s1', 1) must return concrete int 1")
    check.that(isinstance(d8, fg.SymDim) and d8.symbol == "s2", "bind_dim('s2', 8) must return SymDim('s2')")
    check.equal(d8.eval({"s2": 16}), 16, label="SymDim.eval")

    check.that(fg.check_guards(env.guards, {"s0": 0, "s1": 1, "s2": 2}), "boundary s2=2 must pass")
    check.that(fg.check_guards(env.guards, {"s0": 0, "s1": 1, "s2": 128}), "s2=128 must pass")
    check.that(not fg.check_guards(env.guards, {"s0": 1, "s1": 1, "s2": 8}), "s0=1 violates s0==0")
    check.that(not fg.check_guards(env.guards, {"s0": 0, "s1": 2, "s2": 8}), "s1=2 violates s1==1")
    check.that(not fg.check_guards(env.guards, {"s0": 0, "s1": 1, "s2": 1}), "s2=1 violates s2>=2")
    check.that(not fg.check_guards(env.guards, {"s0": 0, "s1": 1, "s2": 0}), "s2=0 violates s2>=2")
    check.raises(fg.ShapeError, env.bind_dim, "neg", -1, label="negative dim")


@case("SymDim linear algebra: eval, __add__, __mul__, cancellation, and error cases", public=True)
def symdim_arithmetic(ctx):
    # Catches symdim_add_ignores_distinct_symbols
    fg = ctx.solution
    s = fg.SymDim("s", 1, 0)
    t = fg.SymDim("t", 1, 0)
    c5 = fg.SymDim.concrete(5)

    expr = s * 2 + 4
    check.equal(expr.eval({"s": 7}), 18, label="(2*s + 4).eval(s=7)")
    check.equal((expr + c5).eval({"s": 7}), 23, label="(2*s + 4 + 5).eval(s=7)")
    check.equal((c5 + s).eval({"s": 3}), 8, label="(5 + s).eval(s=3)")

    # Same-symbol cancellation collapses to concrete
    cancelled = (s * 3 + 2) + (s * -3 + 5)
    check.that(cancelled.is_concrete, "3*s + 2 + (-3*s + 5) must collapse to concrete")
    check.equal(cancelled.eval({}), 7, label="cancelled concrete value")

    # Zero multiplication collapses to concrete 0
    zeroed = (s * 4 + 1) * 0
    check.that(zeroed.is_concrete and zeroed.eval({}) == 0, "scaling by 0 produces concrete 0")

    # Error checks
    check.raises(fg.ShapeError, s.eval, {}, label="missing symbol binding")
    check.raises(fg.ShapeError, lambda: s + t, label="adding distinct symbols")
    check.raises(fg.ShapeError, lambda: s * 1.5, label="non-int scale factor")


@case("symbol-to-symbol equality guards on binary ops and static weights", public=True)
def binary_equality_guards_and_weights(ctx):
    # Catches missing_equality_guard and binds_weights_symbolically
    fg = ctx.solution
    g = fg.Graph()
    g.add_input("a", (4, 1, 8), "float32", is_weight=False)
    g.add_input("b", (4, 6, 8), "float32", is_weight=False)
    g.add_input("bias", (8,), "float32", is_weight=True)
    g.add_node("s", "add", ("a", "b"))
    g.add_node("out", "add", ("s", "bias"))
    g.set_outputs(["out"])

    env = fg.ShapeEnv()
    sym = fg.infer_symbolic_shapes(g, env)

    # Weight must stay concrete, never appear as symbolic guard
    check.equal(sym["bias"], (8,), label="weight stays concrete")
    check.that(not any(gd.symbol.startswith("bias_") for gd in env.guards), "weight dims must not be bound")
    check.equal(sym["out"][2], 8, label="last dim unified with concrete weight dim 8")

    # Matching dynamic batch (a_0 == b_0) and dynamic middle dim b_1 >= 2 passes
    check.that(
        fg.check_guards(env.guards, {"a": (10, 1, 8), "b": (10, 12, 8)}),
        "matching a_0==b_0 and b_1>=2 must pass",
    )
    # Mismatched a_0 != b_0 must FAIL
    check.that(
        not fg.check_guards(env.guards, {"a": (10, 1, 8), "b": (12, 12, 8)}),
        "mismatched a_0 != b_0 must fail equality guard",
    )
    # Changing broadcast axis a_1 from 1 to 12 must FAIL (specialized to 1)
    check.that(
        not fg.check_guards(env.guards, {"a": (10, 12, 8), "b": (10, 12, 8)}),
        "a_1 == 1 guard must reject a_1 = 12",
    )
    # Changing last dim from 8 to 16 must FAIL (bound to weight bias)
    check.that(
        not fg.check_guards(env.guards, {"a": (10, 1, 16), "b": (10, 12, 16)}),
        "last dim must stay equal to static weight size 8",
    )


@case("symbolic propagation across reductions, permute, where, reshape/sym_shape, and slice/sym_stops")
def propagation_across_all_ops(ctx):
    fg = ctx.solution
    g = fg.Graph()
    g.add_input("x", (2, 6, 8), "float32", is_weight=False)
    g.add_input("cond", (2, 1, 8), "bool", is_weight=False)
    g.add_const("c_bias", [[1.0, 2.0]], "float32")
    g.add_node("u_relu", "relu", ("x",))
    g.add_node("u_exp", "exp", ("u_relu",))
    g.add_node("r_keep", "sum", ("x",), {"dim": -1, "keepdim": True})
    g.add_node("r_drop", "amax", ("x",), {"dim": 1, "keepdim": False})
    g.add_node("p", "permute", ("x",), {"dims": (0, 2, 1)})
    g.add_node("ct", "contiguous", ("p",))
    g.add_node("w", "where", ("cond", "x", "r_keep"))
    # Explicit sym_shape (like FX shape unpacking)
    g.add_node(
        "rs",
        "reshape",
        ("x",),
        {"shape": (2, 6, 2, 4), "sym_shape": (("x", 0), ("x", 1), 2, -1)},
    )
    # Fallback reshape without sym_shape
    g.add_node("rs_fb", "reshape", ("x",), {"shape": (2, 48)})
    # Expand with and without sym_shape
    g.add_node(
        "ex_sym",
        "expand",
        ("r_keep",),
        {"shape": (2, 6, 8), "sym_shape": (("x", 0), ("x", 1), ("x", 2))},
    )
    g.add_node("ex_fb", "expand", ("r_keep",), {"shape": (2, 6, 8)})
    # Explicit sym_stops on slice
    g.add_node(
        "sl",
        "slice",
        ("x",),
        {
            "starts": (0, 0, 0),
            "stops": (2, 5, 8),
            "steps": (1, 1, 1),
            "sym_stops": (("x", 0), 5, ("x", 2)),
        },
    )
    # Fallback slice without sym_stops
    g.add_node(
        "sl_fb",
        "slice",
        ("x",),
        {"starts": (0, 1, 0), "stops": (2, 4, 8), "steps": (1, 1, 2)},
    )
    g.set_outputs(
        ["c_bias", "u_exp", "r_keep", "r_drop", "p", "ct", "w", "rs", "rs_fb", "ex_sym", "ex_fb", "sl", "sl_fb"]
    )
    fg.infer_types(g)

    env = fg.ShapeEnv()
    sym = fg.infer_symbolic_shapes(g, env)

    x0, x1, x2 = sym["x"]
    check.equal(sym["c_bias"], (1, 2), label="const keeps concrete shape")
    check.equal(sym["u_relu"], (x0, x1, x2), label="unary relu preserves symbolic shape")
    check.equal(sym["u_exp"], (x0, x1, x2), label="unary exp preserves symbolic shape")
    check.equal(sym["r_keep"], (x0, x1, 1), label="sum keepdim=True")
    check.equal(sym["r_drop"], (x0, x2), label="amax keepdim=False")
    check.equal(sym["p"], (x0, x2, x1), label="permute")
    check.equal(sym["ct"], (x0, x2, x1), label="contiguous preserves symbolic shape")
    check.equal(sym["w"][1], x1, label="where broadcast middle dim")
    w_eval = tuple(
        d if isinstance(d, int) else d.eval({"x_0": 5, "x_1": 9, "x_2": 10, "cond_0": 5, "cond_2": 10})
        for d in sym["w"]
    )
    check.equal(w_eval, (5, 9, 10), label="where symbolic broadcast evaluation")
    check.that(
        fg.check_guards(env.guards, {"x": (5, 9, 10), "cond": (5, 1, 10)}),
        "matching cond/x shapes must pass guards",
    )
    check.that(
        not fg.check_guards(env.guards, {"x": (5, 9, 10), "cond": (7, 1, 10)}),
        "mismatched cond_0 != x_0 must fail guards",
    )
    check.equal(sym["rs"], (x0, x1, 2, 4), label="reshape with sym_shape and -1")
    check.equal(sym["rs_fb"], (x0, 48), label="fallback reshape without sym_shape")
    check.equal(sym["ex_sym"], (x0, x1, x2), label="expand with sym_shape")
    check.equal(sym["ex_fb"], (x0, x1, 8), label="fallback expand without sym_shape")
    check.equal(sym["sl"], (x0, 5, x2), label="slice with sym_stops")
    check.equal(sym["sl_fb"], (2, 3, 4), label="fallback slice without sym_stops")


@case("require_equal rejects incompatible hints and handles flat vs tuple runtime_shapes")
def require_equal_errors_and_check_guards(ctx):
    # Catches check_guards_ignores_tuples
    fg = ctx.solution
    env = fg.ShapeEnv()
    a = env.bind_dim("a_0", 4)
    b = env.bind_dim("b_0", 6)
    check.raises(fg.ShapeError, env.require_equal, a, b, label="mismatched symbolic hints")
    check.raises(fg.ShapeError, env.require_equal, a, 5, label="mismatched symbolic vs concrete")
    check.raises(fg.ShapeError, env.require_equal, 3, 4, label="mismatched concrete ints")

    # Both flat symbol dict and tensor-shape dict formats must work
    check.that(fg.check_guards(env.guards, {"a_0": 4, "b_0": 6}), "flat bindings dict passes")
    check.that(fg.check_guards(env.guards, {"a": (4,), "b": (6,)}), "tuple shape dict passes")
    check.that(not fg.check_guards(env.guards, {"a": (1,), "b": (6,)}), "tuple shape dict rejects a_0=1")

    # Missing rhs_symbol in Guard.check / check_guards must return False, not KeyError
    eq_guard = fg.Guard("a_0 == b_0", "a_0", "==", 0, rhs_symbol="b_0")
    check.that(
        not fg.check_guards([eq_guard], {"a": (4,)}),
        "check_guards must return False when rhs_symbol is missing from bindings",
    )
    check.that(
        fg.check_guards([eq_guard], {"a": (4,), "b": (4,)}),
        "check_guards must pass when symbol and rhs_symbol match",
    )

    # Untyped input must raise ShapeError
    g_untyped = fg.Graph()
    g_untyped.add_input("u", None, "float32")
    g_untyped.set_outputs(["u"])
    check.raises(
        fg.ShapeError,
        fg.infer_symbolic_shapes,
        g_untyped,
        fg.ShapeEnv(),
        label="untyped input raises ShapeError",
    )


@case("property: every runtime shape passing guards produces exact concrete shapes matching symbolic eval")
def property_guards_soundness(ctx):
    fg = ctx.solution

    def prop(rng):
        b0 = int(rng.choice([1, 2, 4]))
        t0 = int(rng.integers(2, 7))
        d0 = int(rng.choice([4, 8]))
        k0 = int(rng.choice([4, 6]))

        g = fg.Graph()
        g.add_input("x", (b0, t0, d0), "float32", is_weight=False)
        g.add_input("y", (b0, 1, d0), "float32", is_weight=False)
        g.add_input("w", (d0, k0), "float32", is_weight=True)
        g.add_node("s", "add", ("x", "y"))
        g.add_node("out", "matmul", ("s", "w"))
        g.set_outputs(["out"])

        env = fg.ShapeEnv()
        sym = fg.infer_symbolic_shapes(g, env)

        # Draw a valid new runtime shape obeying specialization & equality guards
        b_rt = 1 if b0 == 1 else int(rng.integers(2, 12))
        t_rt = int(rng.integers(2, 15))
        rt_shapes = {"x": (b_rt, t_rt, d0), "y": (b_rt, 1, d0)}
        check.that(
            fg.check_guards(env.guards, rt_shapes),
            f"valid runtime shape {rt_shapes} failed guards {[gd.expr for gd in env.guards]}",
        )

        # Evaluate symbolic output shape and compare with concrete infer_types
        bindings = {
            "x_0": b_rt,
            "x_1": t_rt,
            "x_2": d0,
            "y_0": b_rt,
            "y_1": 1,
            "y_2": d0,
        }
        eval_out_shape = tuple(d if isinstance(d, int) else d.eval(bindings) for d in sym["out"])
        check.equal(eval_out_shape, (b_rt, t_rt, k0), label="symbolic output shape evaluation")

        # Violating t_rt >= 2 (setting t_rt = 1) must always fail guards
        bad_t = {"x": (b_rt, 1, d0), "y": (b_rt, 1, d0)}
        check.that(not fg.check_guards(env.guards, bad_t), "t_rt=1 must violate x_1 >= 2 guard")

        # Violating contracting dim (d0 + 2) must always fail guards
        bad_d = {"x": (b_rt, t_rt, d0 + 2), "y": (b_rt, 1, d0 + 2)}
        check.that(not fg.check_guards(env.guards, bad_d), "wrong contracting dim must fail guard")

    check.forall(prop, trials=12)

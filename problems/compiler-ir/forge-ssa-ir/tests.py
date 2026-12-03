"""Tests for forge-ssa-ir, a lesson of the chain `forge`."""

import numpy as np

from learnai.judge import case, check


def _assert_allclose(got, expected, label, rtol=1e-4, atol=1e-6):
    check.that(
        isinstance(got, np.ndarray),
        f"{label}: expected np.ndarray, got {type(got).__name__}",
    )
    check.shape(got, expected.shape, label=label)
    check.that(
        got.dtype == expected.dtype,
        f"{label}: got dtype {got.dtype}, expected {expected.dtype}",
    )
    if np.issubdtype(expected.dtype, np.floating):
        check.allclose(got, expected, rtol=rtol, atol=atol, label=label)
    else:
        check.equal(got, expected, label=label)


@case("worked example: five-node relu-sum graph", public=True)
def worked_example(ctx):
    fg = ctx.solution
    g = fg.Graph()
    nx = g.add_input("x", (2, 2), "float32")
    nc = g.add_const("scale", 2.0, "float32")
    ns = g.add_node("scaled", "mul", ("x", "scale"))
    na = g.add_node("act", "relu", ("scaled",))
    no = g.add_node("out", "sum", ("act",), {"dim": -1, "keepdim": True})
    g.set_outputs(["out"])
    g.validate()

    check.equal(nx.op, "input", label="x.op")
    check.equal(nx.type, fg.TensorType.contiguous((2, 2), "float32"), label="x.type")
    check.equal(nc.op, "const", label="scale.op")
    check.equal(ns.inputs, ("x", "scale"), label="scaled.inputs")
    check.equal(na.op, "relu", label="act.op")
    check.equal(no.attrs, {"dim": -1, "keepdim": True}, label="out.attrs")
    check.equal(g.inputs, ["x"], label="g.inputs (const must not be in inputs)")
    check.equal(g.users("x"), ["scaled"], label="users(x)")
    check.equal(g.users("scaled"), ["act"], label="users(scaled)")
    order = g.topo_sort()
    check.equal(set(order), {"x", "scale", "scaled", "act", "out"}, label="topo_sort set")
    check.that(
        order.index("x") < order.index("scaled") < order.index("act") < order.index("out")
        and order.index("scale") < order.index("scaled"),
        f"topo_sort violated producer-before-consumer order: {order}",
    )

    x = np.array([[1.0, -2.0], [0.5, 3.0]], dtype=np.float32)
    outs = fg.eval_graph(g, {"x": x})
    check.equal(len(outs), 1, label="number of outputs")
    _assert_allclose(outs[0], np.array([[2.0], [7.0]], dtype=np.float32), "worked example out")


@case("unary, binary, where, and add_const dtype inference", public=True)
def unary_binary_const(ctx):
    fg = ctx.solution
    g = fg.Graph()
    g.add_input("a", (2, 3), "float32")
    g.add_input("b", (2, 3), "float32")
    c_bool = g.add_const("c_bool", True)
    c_int = g.add_const("c_int", 2)
    c_flt = g.add_const("c_flt", 0.5)
    c_arr = g.add_const("c_arr", np.array([1, 2, 3], dtype=np.int32))

    check.equal(
        c_bool.type,
        fg.TensorType.contiguous((1,), "bool"),
        label="add_const(True) must infer bool, not int64",
    )
    check.equal(c_int.type, fg.TensorType.contiguous((1,), "int64"), label="add_const(2) dtype")
    check.equal(c_flt.type, fg.TensorType.contiguous((1,), "float32"), label="add_const(0.5) dtype")
    check.equal(c_arr.type, fg.TensorType.contiguous((3,), "int64"), label="int32 array -> int64")

    g.add_node("n_neg", "neg", ("a",))
    g.add_node("n_exp", "exp", ("n_neg",))
    g.add_node("n_log", "log", ("a",))
    g.add_node("n_sqrt", "sqrt", ("a",))
    g.add_node("n_rsqrt", "rsqrt", ("a",))
    g.add_node("n_silu", "silu", ("a",))
    g.add_node("n_relu", "relu", ("n_neg",))
    g.add_node("n_tanh", "tanh", ("a",))
    g.add_node("n_add", "add", ("a", "b"))
    g.add_node("n_sub", "sub", ("a", "b"))
    g.add_node("n_mul", "mul", ("a", "c_flt"))
    g.add_node("n_div", "div", ("a", "b"))
    g.add_node("n_pow", "pow", ("a", "c_int"))
    g.add_node("n_gt", "gt", ("a", "b"))
    g.add_node("n_lt", "lt", ("a", "b"))
    g.add_node("n_eq", "eq", ("a", "a"))
    g.add_node("n_where", "where", ("n_gt", "a", "b"))
    out_names = [
        "n_neg",
        "n_exp",
        "n_log",
        "n_sqrt",
        "n_rsqrt",
        "n_silu",
        "n_relu",
        "n_tanh",
        "n_add",
        "n_sub",
        "n_mul",
        "n_div",
        "n_pow",
        "n_gt",
        "n_lt",
        "n_eq",
        "n_where",
    ]
    g.set_outputs(out_names)

    a = np.array([[0.5, 1.5, 2.0], [3.0, 0.25, 1.0]], dtype=np.float32)
    b = np.array([[1.0, 1.5, 0.5], [2.0, 0.5, 4.0]], dtype=np.float32)
    outs = fg.eval_graph(g, {"a": a, "b": b})
    expected = [
        -a,
        np.exp(-a).astype(np.float32),
        np.log(a).astype(np.float32),
        np.sqrt(a).astype(np.float32),
        (np.float32(1.0) / np.sqrt(a)).astype(np.float32),
        (a / (np.float32(1.0) + np.exp(-a))).astype(np.float32),
        np.maximum(-a, np.float32(0.0)),
        np.tanh(a).astype(np.float32),
        a + b,
        a - b,
        a * np.float32(0.5),
        (a / b).astype(np.float32),
        np.power(a, np.float32(2.0)).astype(np.float32),
        a > b,
        a < b,
        np.equal(a, a),
        np.where(a > b, a, b),
    ]
    for nm, got, exp in zip(out_names, outs, expected):
        _assert_allclose(got, exp, nm)


@case("reductions, matmul, views (with -1 expand), and contiguous", public=True)
def reductions_matmul_views(ctx):
    fg = ctx.solution
    g = fg.Graph()
    g.add_input("x", (2, 3, 4), "float32")
    g.add_input("v", (1, 4), "float32")
    g.add_node("s_all", "sum", ("x",))
    g.add_node("s_tup", "sum", ("x",), {"dim": (0, 2), "keepdim": False})
    g.add_node("m_axis", "amax", ("x",), {"dim": -1, "keepdim": True})
    g.add_node("perm", "permute", ("x",), {"dims": (0, 2, 1)})
    g.add_node("mm", "matmul", ("x", "perm"))
    g.add_node("resh", "reshape", ("x",), {"shape": (2, -1)})
    g.add_node(
        "sl",
        "slice",
        ("x",),
        {"starts": (0, 1, 0), "stops": (2, 3, 4), "steps": (1, 1, 2)},
    )
    g.add_node("expd", "expand", ("v",), {"shape": (2, 3, -1)})
    g.add_node("cont", "contiguous", ("perm",))
    g.set_outputs(["s_all", "s_tup", "m_axis", "perm", "mm", "resh", "sl", "expd", "cont"])

    x = ctx.randn(2, 3, 4)
    v = ctx.randn(1, 4)
    outs = fg.eval_graph(g, {"x": x, "v": v})
    _assert_allclose(outs[0], np.sum(x, dtype=np.float32), "sum(dim=None)")
    _assert_allclose(outs[1], np.sum(x, axis=(0, 2), dtype=np.float32), "sum(dim=(0,2))")
    _assert_allclose(outs[2], np.max(x, axis=-1, keepdims=True), "amax(dim=-1, keepdim=True)")
    _assert_allclose(outs[3], np.transpose(x, (0, 2, 1)), "permute")
    _assert_allclose(outs[4], np.matmul(x, np.transpose(x, (0, 2, 1))), "batched matmul")
    _assert_allclose(outs[5], x.reshape(2, 12), "reshape with -1")
    _assert_allclose(outs[6], x[:, 1:3, 0:4:2], "strided slice")
    _assert_allclose(outs[7], np.broadcast_to(v, (2, 3, 4)), "expand with -1 and prepended axis")
    _assert_allclose(outs[8], np.ascontiguousarray(np.transpose(x, (0, 2, 1))), "contiguous")
    check.that(outs[8].flags.c_contiguous, "contiguous output must be C-contiguous")


@case("duplicate inputs on one node: users and topo_sort", public=True)
def duplicate_inputs_and_out_of_order(ctx):
    fg = ctx.solution
    g = fg.Graph()
    # Add consumer before producer to test out-of-order construction
    g.add_node("sq", "mul", ("x", "x"))
    g.add_node("neg_x", "neg", ("x",))
    g.add_node("dbl", "add", ("sq", "sq"))
    g.add_node("final", "add", ("dbl", "neg_x"))
    g.add_input("x", (3,), "float32")
    g.set_outputs(["final"])
    g.validate()

    check.equal(
        g.users("x"),
        ["sq", "neg_x"],
        label="users(x) must preserve insertion order without duplicating 'sq'",
    )
    check.equal(g.users("sq"), ["dbl"], label="users(sq)")
    order = g.topo_sort()
    check.equal(order[0], "x", label="producer x must come first in topo_sort")
    check.that(
        order.index("x") < order.index("sq") < order.index("dbl") < order.index("final")
        and order.index("x") < order.index("neg_x") < order.index("final"),
        f"topo_sort violated dependencies: {order}",
    )
    x = np.array([2.0, -3.0, 0.5], dtype=np.float32)
    outs = fg.eval_graph(g, {"x": x})
    _assert_allclose(outs[0], 2.0 * (x * x) - x, "2 * x^2 - x")


@case("structural errors: duplicates, unknown ops/dtypes/outputs, missing runtime input")
def structural_errors(ctx):
    fg = ctx.solution
    g = fg.Graph()
    g.add_input("x", (2,), "float32")
    check.raises(fg.GraphError, g.add_input, "x", (2,), label="duplicate add_input")
    check.raises(fg.GraphError, g.add_input, "y", (2,), "float16", label="unknown input dtype")
    check.raises(fg.GraphError, g.add_const, "x", 1.0, label="duplicate add_const")
    check.raises(fg.GraphError, g.add_const, "c", 1.0, "float64", label="unknown const dtype")
    check.raises(fg.GraphError, g.add_node, "x", "neg", ("x",), label="duplicate add_node")
    check.raises(fg.GraphError, g.add_node, "bad", "sin", ("x",), label="unknown op")

    g.set_outputs(["x"])
    check.raises(fg.GraphError, g.set_outputs, ["x", "missing"], label="unknown output")
    check.equal(g.outputs, ["x"], label="failed set_outputs must leave previous outputs intact")
    check.raises(fg.GraphError, g.users, "missing", label="users on unknown node")
    check.raises(fg.GraphError, fg.eval_graph, g, {}, label="missing runtime input")

    # Corrupted graph directly mutated in nodes / outputs
    g_bad_key = g.clone()
    g_bad_key.nodes["x"].name = "renamed"
    check.raises(fg.GraphError, g_bad_key.validate, label="validate mismatched node.name")

    g_bad_op = g.clone()
    g_bad_op.nodes["x"].op = "bogus"
    check.raises(fg.GraphError, g_bad_op.validate, label="validate unknown op")

    g_bad_out = g.clone()
    g_bad_out.outputs = ["ghost"]
    check.raises(fg.GraphError, g_bad_out.validate, label="validate unknown output")


@case("cycles and unknown producer references rejected by topo_sort and validate")
def cycles_and_unknown_inputs(ctx):
    fg = ctx.solution

    # Self-loop
    g_self = fg.Graph()
    g_self.add_node("a", "neg", ("a",))
    g_self.set_outputs(["a"])
    check.raises(fg.GraphError, g_self.topo_sort, label="self-loop topo_sort")
    check.raises(fg.GraphError, g_self.validate, label="self-loop validate")

    # Two-node cycle with a valid prefix
    g_cyc = fg.Graph()
    g_cyc.add_input("x", (2,))
    g_cyc.add_node("a", "add", ("x", "b"))
    g_cyc.add_node("b", "relu", ("a",))
    g_cyc.set_outputs(["b"])
    check.raises(fg.GraphError, g_cyc.topo_sort, label="2-node cycle topo_sort")
    check.raises(fg.GraphError, g_cyc.validate, label="2-node cycle validate")

    # Missing input reference
    g_miss = fg.Graph()
    g_miss.add_node("a", "relu", ("nope",))
    g_miss.set_outputs(["a"])
    check.raises(fg.GraphError, g_miss.topo_sort, label="missing input topo_sort")
    check.raises(fg.GraphError, g_miss.validate, label="missing input validate")


@case("integer and bool promotion, float32 div, and untyped/weight inputs")
def dtypes_and_weights(ctx):
    fg = ctx.solution
    g = fg.Graph()
    w = g.add_input("w", (3,), "int64", is_weight=True)
    m = g.add_input("m", (3,), "bool")
    u = g.add_input("u", None, "float32")
    g.add_input("f", (3,), "float32")
    check.equal(w.attrs["is_weight"], True, label="is_weight=True")
    check.equal(m.attrs["is_weight"], False, label="is_weight=False")
    check.that(u.type is None, "add_input with shape=None must leave type=None")

    g.add_node("neg_w", "neg", ("w",))
    g.add_node("relu_w", "relu", ("w",))
    g.add_node("div_w", "div", ("w", "c2"))
    g.add_const("c2", 2)
    g.add_node("add_ww", "add", ("w", "c2"))
    g.add_node("mul_wm", "mul", ("w", "m"))
    g.add_node("pow_wc", "pow", ("w", "c2"))
    g.add_node("sum_m", "sum", ("m",))
    g.add_node("sum_w", "sum", ("w",))
    g.add_node("sel", "where", ("m", "w", "u"))
    g.set_outputs(["neg_w", "relu_w", "div_w", "add_ww", "mul_wm", "pow_wc", "sum_m", "sum_w", "sel", "f"])

    w_arr = np.array([-3, 0, 5], dtype=np.int64)
    m_arr = np.array([True, False, True], dtype=np.bool_)
    u_arr = np.array([1.5, 2.5, 3.5], dtype=np.float32)
    f64_arr = np.array([1.25, -2.5, 3.75], dtype=np.float64)
    outs = fg.eval_graph(g, {"w": w_arr, "m": m_arr, "u": u_arr, "f": f64_arr})
    _assert_allclose(outs[0], -w_arr, "neg preserves int64")
    _assert_allclose(outs[1], np.maximum(w_arr, 0), "relu preserves int64")
    _assert_allclose(outs[2], (w_arr.astype(np.float32) / np.float32(2.0)), "div returns float32")
    _assert_allclose(outs[3], (w_arr + np.int64(2)).astype(np.int64), "int64 + int64 -> int64")
    _assert_allclose(outs[4], (w_arr * m_arr.astype(np.int64)).astype(np.int64), "int64 * bool -> int64")
    _assert_allclose(outs[5], np.power(w_arr, np.int64(2)).astype(np.int64), "int64 ** int64 -> int64")
    _assert_allclose(outs[6], np.asarray(2, dtype=np.int64), "sum(bool) -> int64")
    _assert_allclose(outs[7], np.asarray(2, dtype=np.int64), "sum(int64) -> int64")
    _assert_allclose(
        outs[8],
        np.where(m_arr, w_arr.astype(np.float32), u_arr),
        "where promotes int64 + float32 -> float32",
    )
    _assert_allclose(
        outs[9],
        f64_arr.astype(np.float32),
        "float64 runtime array cast to input node float32 dtype",
    )


@case("random DAGs: topological ordering and interpreter match NumPy")
def random_dag_property(ctx):
    fg = ctx.solution
    unary_choices = ("neg", "relu", "tanh", "silu")
    binary_choices = ("add", "sub", "mul")

    def prop(rng):
        g = fg.Graph()
        shape = (int(rng.integers(2, 4)), int(rng.integers(2, 5)))
        x0 = rng.uniform(-2.0, 2.0, size=shape).astype(np.float32)
        x1 = rng.uniform(-2.0, 2.0, size=shape).astype(np.float32)

        # Build node specs first, then insert in shuffled order to test topo_sort
        specs = [("x0", "input", ()), ("x1", "input", ())]
        env_ref = {"x0": x0, "x1": x1}
        avail = ["x0", "x1"]
        n_ops = int(rng.integers(4, 9))
        for i in range(n_ops):
            nm = f"n{i}"
            if rng.random() < 0.45:
                op = unary_choices[int(rng.integers(0, len(unary_choices)))]
                src = avail[int(rng.integers(0, len(avail)))]
                specs.append((nm, op, (src,)))
                a = env_ref[src]
                if op == "neg":
                    env_ref[nm] = -a
                elif op == "relu":
                    env_ref[nm] = np.maximum(a, np.float32(0.0))
                elif op == "tanh":
                    env_ref[nm] = np.tanh(a).astype(np.float32)
                else:
                    env_ref[nm] = (a / (np.float32(1.0) + np.exp(-a))).astype(np.float32)
            else:
                op = binary_choices[int(rng.integers(0, len(binary_choices)))]
                s1 = avail[int(rng.integers(0, len(avail)))]
                # Sometimes pick same producer twice to stress duplicate edges
                s2 = s1 if rng.random() < 0.3 else avail[int(rng.integers(0, len(avail)))]
                specs.append((nm, op, (s1, s2)))
                a, b = env_ref[s1], env_ref[s2]
                env_ref[nm] = a + b if op == "add" else (a - b if op == "sub" else a * b)
            avail.append(nm)

        perm = rng.permutation(len(specs))
        for idx in perm:
            nm, op, inps = specs[int(idx)]
            if op == "input":
                g.add_input(nm, shape, "float32")
            else:
                g.add_node(nm, op, inps)
        out_names = [avail[-1], avail[-2]]
        g.set_outputs(out_names)
        g.validate()

        order = g.topo_sort()
        check.equal(len(order), len(g), label="topo_sort length")
        pos = {nm: i for i, nm in enumerate(order)}
        for nm, node in g.nodes.items():
            for inp in node.inputs:
                check.that(
                    pos[inp] < pos[nm],
                    f"topo_sort placed {nm} before its producer {inp}",
                )

        got = fg.eval_graph(g, {"x0": x0, "x1": x1})
        for nm, arr in zip(out_names, got):
            _assert_allclose(arr, env_ref[nm], f"eval_graph({nm})", rtol=1e-4, atol=1e-5)

    check.forall(prop, trials=12)

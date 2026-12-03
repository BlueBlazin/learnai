"""Tests for forge-shape-inference, a lesson of the chain `forge`."""

import numpy as np
import torch

from learnai.judge import case, check


@case("worked example: permute, expand, add, sum, and matmul type propagation", public=True)
def worked_example(ctx):
    fg = ctx.solution
    g = fg.Graph()
    g.add_input("x", (2, 3, 4), "float32")
    g.add_input("bias", (1, 4), "int64")
    g.add_node("xt", "permute", ("x",), {"dims": (0, 2, 1)})
    g.add_node("eb", "expand", ("bias",), {"shape": (2, 3, 4)})
    g.add_node("sum_xb", "add", ("x", "eb"))
    g.add_node("red", "sum", ("sum_xb",), {"dim": -1, "keepdim": True})
    g.add_node("mm", "matmul", ("x", "xt"))
    g.set_outputs(["red", "mm"])

    ret = fg.infer_types(g)
    check.that(ret is g, "infer_types(graph) must return the same graph instance")
    expected = {
        "x": fg.TensorType((2, 3, 4), (12, 4, 1), "float32"),
        "bias": fg.TensorType((1, 4), (4, 1), "int64"),
        "xt": fg.TensorType((2, 4, 3), (12, 1, 4), "float32"),
        "eb": fg.TensorType((2, 3, 4), (0, 0, 1), "int64"),
        "sum_xb": fg.TensorType((2, 3, 4), (12, 4, 1), "float32"),
        "red": fg.TensorType((2, 3, 1), (3, 1, 1), "float32"),
        "mm": fg.TensorType((2, 3, 3), (9, 3, 1), "float32"),
    }
    for nm, exp_t in expected.items():
        check.equal(g.node(nm).type, exp_t, label=f"node {nm!r} TensorType")


@case("promote_dtype and right-aligned broadcast_shapes", public=True)
def promotion_and_broadcast(ctx):
    fg = ctx.solution
    check.equal(fg.promote_dtype("bool", "bool"), "bool", label="bool + bool")
    check.equal(fg.promote_dtype("bool", "int64"), "int64", label="bool + int64")
    check.equal(fg.promote_dtype("int64", "bool"), "int64", label="int64 + bool")
    check.equal(fg.promote_dtype("bool", "float32"), "float32", label="bool + float32")
    check.equal(fg.promote_dtype("int64", "float32"), "float32", label="int64 + float32")
    check.equal(fg.promote_dtype("float32", "int64"), "float32", label="float32 + int64")
    check.raises(fg.ShapeError, fg.promote_dtype, "float16", "float32", label="unknown dtype")

    check.equal(fg.broadcast_shapes((2, 1, 4), (3, 1)), (2, 3, 4), label="(2,1,4) + (3,1)")
    check.equal(fg.broadcast_shapes((4,), (2, 3, 4)), (2, 3, 4), label="right-aligned (4,) + (2,3,4)")
    check.equal(fg.broadcast_shapes((), (2, 3)), (2, 3), label="scalar + (2,3)")
    check.equal(fg.broadcast_shapes((0, 3), (1, 3)), (0, 3), label="zero-sized broadcast")
    check.raises(fg.ShapeError, fg.broadcast_shapes, (2, 3), (2, 4), label="incompatible broadcast")
    check.raises(fg.ShapeError, fg.broadcast_shapes, (2, 3), (2,), label="(2,3) vs (2,) must fail")


@case("infer_matmul_shape and infer_reduce_shape", public=True)
def matmul_and_reduce(ctx):
    fg = ctx.solution
    check.equal(fg.infer_matmul_shape((5,), (5,)), (), label="1D @ 1D")
    check.equal(fg.infer_matmul_shape((3,), (2, 3, 4)), (2, 4), label="1D @ 3D")
    check.equal(fg.infer_matmul_shape((2, 5, 3), (3,)), (2, 5), label="3D @ 1D")
    check.equal(fg.infer_matmul_shape((3, 5), (5, 7)), (3, 7), label="2D @ 2D")
    check.equal(
        fg.infer_matmul_shape((2, 1, 5, 3), (4, 3, 7)),
        (2, 4, 5, 7),
        label="batched matmul broadcast",
    )
    check.raises(fg.ShapeError, fg.infer_matmul_shape, (), (3,), label="0D matmul")
    check.raises(fg.ShapeError, fg.infer_matmul_shape, (3, 4), (5, 2), label="contracting mismatch")
    check.raises(
        fg.ShapeError, fg.infer_matmul_shape, (2, 3, 4), (5, 4, 2), label="batch mismatch"
    )

    check.equal(fg.infer_reduce_shape((2, 3, 4), None, False), (), label="reduce all keepdim=False")
    check.equal(
        fg.infer_reduce_shape((2, 3, 4), None, True), (1, 1, 1), label="reduce all keepdim=True"
    )
    check.equal(fg.infer_reduce_shape((2, 3, 4), -1, True), (2, 3, 1), label="dim=-1 keepdim=True")
    check.equal(fg.infer_reduce_shape((2, 3, 4), (0, -1), False), (3,), label="tuple dim (0,-1)")
    check.raises(fg.ShapeError, fg.infer_reduce_shape, (2, 3), 2, False, label="dim out of range")
    check.raises(fg.ShapeError, fg.infer_reduce_shape, (2, 3), (0, -2), False, label="duplicate dim")


@case("infer_view_type: reshape, permute, slice, and expand strides", public=True)
def view_strides(ctx):
    fg = ctx.solution
    t = fg.TensorType.contiguous((2, 3, 4), "float32")

    r = fg.infer_view_type(t, "reshape", {"shape": (2, -1)})
    check.equal(r, fg.TensorType((2, 12), (12, 1), "float32"), label="reshape (2, -1)")

    p = fg.infer_view_type(t, "permute", {"dims": (0, -1, 1)})
    check.equal(
        p,
        fg.TensorType((2, 4, 3), (12, 1, 4), "float32"),
        label="permute must reorder input strides, not emit contiguous strides",
    )

    s = fg.infer_view_type(
        t,
        "slice",
        {"starts": (0, 1, 0), "stops": (2, 3, 4), "steps": (1, 1, 2)},
    )
    check.equal(
        s,
        fg.TensorType((2, 2, 2), (12, 4, 2), "float32"),
        label="slice must multiply strides by step",
    )

    # Expand from a non-contiguous sliced type to ensure preserved axes keep their strides
    s1 = fg.TensorType((1, 3), (6, 2), "int64")
    e = fg.infer_view_type(s1, "expand", {"shape": (4, 5, -1)})
    check.equal(
        e,
        fg.TensorType((4, 5, 3), (0, 0, 2), "int64"),
        label="expand sets stride 0 on prepended/expanded axes and keeps unchanged strides",
    )


@case("infer_view_type rejects invalid reshape, permute, slice, and expand parameters")
def view_errors(ctx):
    fg = ctx.solution
    t = fg.TensorType.contiguous((2, 3, 4), "float32")
    check.raises(fg.ShapeError, fg.infer_view_type, t, "reshape", {"shape": (-1, -1)}, label="two -1")
    check.raises(fg.ShapeError, fg.infer_view_type, t, "reshape", {"shape": (-2, 12)}, label="dim < -1")
    check.raises(fg.ShapeError, fg.infer_view_type, t, "reshape", {"shape": (5, -1)}, label="indivisible -1")
    check.raises(fg.ShapeError, fg.infer_view_type, t, "reshape", {"shape": (5, 5)}, label="wrong numel")
    check.raises(fg.ShapeError, fg.infer_view_type, t, "permute", {"dims": (0, 1)}, label="permute wrong rank")
    check.raises(fg.ShapeError, fg.infer_view_type, t, "permute", {"dims": (0, 0, 1)}, label="permute duplicate")
    check.raises(
        fg.ShapeError,
        fg.infer_view_type,
        t,
        "slice",
        {"starts": (0, 0), "stops": (2, 3), "steps": (1, 1)},
        label="slice rank mismatch",
    )
    check.raises(
        fg.ShapeError,
        fg.infer_view_type,
        t,
        "slice",
        {"starts": (0, 0, 0), "stops": (2, 3, 4), "steps": (1, 0, 1)},
        label="slice step <= 0",
    )
    check.raises(
        fg.ShapeError, fg.infer_view_type, t, "expand", {"shape": (3, 4)}, label="expand lower rank"
    )
    check.raises(
        fg.ShapeError,
        fg.infer_view_type,
        t,
        "expand",
        {"shape": (-1, 2, 3, 4)},
        label="expand -1 in prepended dim",
    )
    check.raises(
        fg.ShapeError,
        fg.infer_view_type,
        t,
        "expand",
        {"shape": (2, 5, 4)},
        label="expand non-1 dim",
    )
    check.raises(fg.ShapeError, fg.infer_view_type, t, "bogus", {}, label="unknown view op")


@case("infer_types across unary, binary, where, reductions, const, and contiguous")
def infer_types_all_ops(ctx):
    fg = ctx.solution
    g = fg.Graph()
    g.add_input("xi", (2, 3), "int64")
    g.add_input("xb", (2, 3), "bool")
    g.add_input("wa", (1, 3), "float32")
    g.add_input("wb", (1, 1), "int64")
    c = g.add_const("c", 2.0, "float32")
    c.type = None  # force infer_types to populate const type

    g.add_node("neg_i", "neg", ("xi",))
    g.add_node("relu_i", "relu", ("xi",))
    g.add_node("exp_i", "exp", ("xi",))
    g.add_node("div_i", "div", ("xi", "xi"))
    g.add_node("gt_i", "gt", ("xi", "c"))
    g.add_node("sel", "where", ("gt_i", "xi", "c"))
    g.add_node("sel_cond", "where", ("xb", "wa", "wb"))
    g.add_node("sum_b", "sum", ("xb",), {"dim": 1, "keepdim": False})
    g.add_node("amax_i", "amax", ("xi",), {"dim": 0, "keepdim": True})
    g.add_node("p", "permute", ("sel",), {"dims": (1, 0)})
    g.add_node("ct", "contiguous", ("p",))
    g.set_outputs(["neg_i", "relu_i", "exp_i", "div_i", "sel", "sel_cond", "sum_b", "amax_i", "ct"])

    fg.infer_types(g)
    check.equal(g.node("c").type, fg.TensorType((1,), (1,), "float32"), label="inferred const type")
    check.equal(g.node("neg_i").type, fg.TensorType.contiguous((2, 3), "int64"), label="neg(int64)")
    check.equal(g.node("relu_i").type, fg.TensorType.contiguous((2, 3), "int64"), label="relu(int64)")
    check.equal(g.node("exp_i").type, fg.TensorType.contiguous((2, 3), "float32"), label="exp(int64)")
    check.equal(g.node("div_i").type, fg.TensorType.contiguous((2, 3), "float32"), label="div(int64)")
    check.equal(g.node("gt_i").type, fg.TensorType.contiguous((2, 3), "bool"), label="gt -> bool")
    check.equal(g.node("sel").type, fg.TensorType.contiguous((2, 3), "float32"), label="where promotion")
    check.equal(
        g.node("sel_cond").type,
        fg.TensorType.contiguous((2, 3), "float32"),
        label="where broadcasts cond=(2,3), a=(1,3), b=(1,1) -> (2,3)",
    )
    check.equal(
        g.node("sum_b").type,
        fg.TensorType.contiguous((2,), "int64"),
        label="sum on bool must promote to int64",
    )
    check.equal(g.node("amax_i").type, fg.TensorType.contiguous((1, 3), "int64"), label="amax(int64)")
    check.equal(g.node("p").type, fg.TensorType((3, 2), (1, 3), "float32"), label="permuted strides")
    check.equal(g.node("ct").type, fg.TensorType((3, 2), (2, 1), "float32"), label="contiguous resets strides")


@case("infer_types rejects untyped input, non-bool where cond, and shape mismatches")
def infer_types_errors(ctx):
    fg = ctx.solution

    g_untyped = fg.Graph()
    g_untyped.add_input("x", None, "float32")
    g_untyped.set_outputs(["x"])
    check.raises(fg.ShapeError, fg.infer_types, g_untyped, label="untyped input")

    g_where = fg.Graph()
    g_where.add_input("cond", (2, 3), "int64")
    g_where.add_input("a", (2, 3), "float32")
    g_where.add_input("b", (2, 3), "float32")
    g_where.add_node("w", "where", ("cond", "a", "b"))
    g_where.set_outputs(["w"])
    check.raises(fg.ShapeError, fg.infer_types, g_where, label="where with non-bool condition")

    g_where_shape = fg.Graph()
    g_where_shape.add_input("cond", (2, 4), "bool")
    g_where_shape.add_input("a", (2, 3), "float32")
    g_where_shape.add_input("b", (2, 3), "float32")
    g_where_shape.add_node("w", "where", ("cond", "a", "b"))
    g_where_shape.set_outputs(["w"])
    check.raises(fg.ShapeError, fg.infer_types, g_where_shape, label="where with unbroadcastable cond shape")

    g_bad_add = fg.Graph()
    g_bad_add.add_input("a", (2, 3), "float32")
    g_bad_add.add_input("b", (2, 4), "float32")
    g_bad_add.add_node("s", "add", ("a", "b"))
    g_bad_add.set_outputs(["s"])
    check.raises(fg.ShapeError, fg.infer_types, g_bad_add, label="bad broadcast in add")


@case("random view chains and graphs match PyTorch strides and eval_graph shapes/dtypes")
def random_views_property(ctx):
    fg = ctx.solution

    def prop(rng):
        d0 = int(rng.integers(2, 4))
        d1 = int(rng.integers(3, 5))
        d2 = int(rng.integers(4, 7))
        shape = (d0, d1, d2)
        g = fg.Graph()
        g.add_input("x", shape, "float32")
        g.add_input("b", (1, d2), "int64")

        perm = tuple(int(i) for i in rng.permutation(3))
        step = int(rng.integers(1, 3))
        g.add_node("p", "permute", ("x",), {"dims": perm})
        p_shape = tuple(shape[i] for i in perm)
        g.add_node(
            "sl",
            "slice",
            ("p",),
            {"starts": (0, 0, 0), "stops": p_shape, "steps": (1, step, 1)},
        )
        g.add_node("e", "expand", ("b",), {"shape": (d0, d1, -1)})
        g.add_node("added", "add", ("x", "e"))
        g.add_node("red", "sum", ("added",), {"dim": int(rng.integers(-3, 3)), "keepdim": bool(rng.integers(0, 2))})
        g.set_outputs(["sl", "e", "added", "red"])
        fg.infer_types(g)

        # Verify view strides directly against PyTorch
        tx = torch.zeros(shape, dtype=torch.float32)
        tp = tx.permute(*perm)
        tsl = tp[:, ::step, :]
        tb = torch.zeros((1, d2), dtype=torch.int64)
        te = tb.expand(d0, d1, -1)

        check.equal(g.node("p").type.shape, tuple(tp.shape), label="permute shape vs torch")
        check.equal(g.node("p").type.strides, tuple(tp.stride()), label="permute strides vs torch")
        check.equal(g.node("sl").type.shape, tuple(tsl.shape), label="slice shape vs torch")
        check.equal(g.node("sl").type.strides, tuple(tsl.stride()), label="slice strides vs torch")
        check.equal(g.node("e").type.shape, tuple(te.shape), label="expand shape vs torch")
        check.equal(g.node("e").type.strides, tuple(te.stride()), label="expand strides vs torch")

        # Verify inferred shapes and dtypes match actual eval_graph outputs
        nx = rng.standard_normal(shape).astype(np.float32)
        nb = rng.integers(-5, 5, size=(1, d2), dtype=np.int64)
        outs = fg.eval_graph(g, {"x": nx, "b": nb})
        for nm, arr in zip(["sl", "e", "added", "red"], outs):
            tt = g.node(nm).type
            check.equal(tt.shape, arr.shape, label=f"{nm} shape vs eval_graph")
            check.equal(fg.DTYPE_TO_NP[tt.dtype], arr.dtype, label=f"{nm} dtype vs eval_graph")

    check.forall(prop, trials=12)

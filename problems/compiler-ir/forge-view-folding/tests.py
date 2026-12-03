"""Tests for forge-view-folding, a lesson of the chain `forge`."""

import numpy as np

from learnai.judge import case, check


def _materialize_view(flat: np.ndarray, vd) -> np.ndarray:
    """Reference indexing of flat storage using a ViewDescriptor."""
    out = np.empty(vd.shape, dtype=flat.dtype)
    if vd.numel == 0:
        return out
    for idx in np.ndindex(vd.shape):
        pos = vd.offset + sum(i * s for i, s in zip(idx, vd.strides))
        out[idx] = flat[pos]
    return out


def _contig_count(g) -> int:
    return sum(1 for n in g.nodes.values() if n.op == "contiguous")


@case("worked example: ViewDescriptor ops and fold_views with minimal contiguous copy", public=True)
def worked_example(ctx):
    fg = ctx.solution
    v0 = fg.ViewDescriptor.contiguous((2, 3, 4))
    check.that(v0.is_contiguous(), "contiguous (2, 3, 4) descriptor must report is_contiguous() == True")
    c0 = v0.coalesce_axes()
    check.equal(c0.shape, (24,), label="coalesced shape of contiguous (2, 3, 4)")
    check.equal(c0.strides, (1,), label="coalesced strides of contiguous (2, 3, 4)")

    vp = v0.compose_permute((0, 2, 1))
    check.equal(vp.shape, (2, 4, 3), label="permuted shape")
    check.equal(vp.strides, (12, 1, 4), label="permuted strides")
    check.that(not vp.is_contiguous(), "permuted (2, 4, 3) with strides (12, 1, 4) is not contiguous")
    check.that(vp.try_compose_reshape((2, 12)) is None, "reshape((2, 12)) crosses non-contiguous boundary -> None")
    vr = vp.try_compose_reshape((2, 4, 3, 1))
    check.that(vr is not None, "reshape((2, 4, 3, 1)) only inserts size-1 axis -> zero-copy")
    check.equal(vr.strides, (12, 1, 4, 1), label="reshape((2, 4, 3, 1)) strides")
    vr_s1 = vp.try_compose_reshape((1, 2, 1, 4, 3))
    check.that(vr_s1 is not None, "reshape((1, 2, 1, 4, 3)) inserts leading/middle size-1 axes -> zero-copy")
    check.equal(vr_s1.strides, (24, 12, 4, 1, 4), label="reshape((1, 2, 1, 4, 3)) exact strides")

    vs = v0.compose_slice((0, 1, 0), (2, 3, 4), (1, 1, 2))
    check.equal(vs.offset, 4, label="sliced offset")
    check.equal(vs.shape, (2, 2, 2), label="sliced shape")
    check.equal(vs.strides, (12, 4, 2), label="sliced strides")

    ve = fg.ViewDescriptor.contiguous((1, 4)).compose_expand((3, 4))
    check.equal(ve.shape, (3, 4), label="expanded shape")
    check.equal(ve.strides, (0, 1), label="expanded strides")

    g = fg.Graph()
    g.add_input("x", (2, 3, 4), "float32")
    g.add_node("c_red", "contiguous", ("x",))
    g.add_node("p", "permute", ("c_red",), {"dims": (0, 2, 1)})
    g.add_node("r", "reshape", ("p",), {"shape": (2, 12)})
    g.set_outputs(["r"])

    folded = fg.fold_views(g)
    folded.validate()
    check.that("c_red" in g, "fold_views must not mutate input graph")
    check.that("c_red" not in folded, "redundant contiguous on zero-offset contiguous input must be elided")
    check.at_most("contiguous_copies", _contig_count(folded), 1, unit="copies")
    check.equal(_contig_count(folded), 1, label="required contiguous copy before non-contiguous reshape")
    check.equal(folded.node("p").attrs["view_root"], "x", label="permute shares root x")
    check.that(folded.node("r").attrs["view_root"] != "x", "copied reshape must get new view_root")

    x = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    got = fg.eval_graph(folded, {"x": x})[0]
    exp = fg.eval_graph(g, {"x": x})[0]
    check.equal(got, exp, label="worked example output")
    check.equal(
        got[0].tolist(),
        [0.0, 4.0, 8.0, 1.0, 5.0, 9.0, 2.0, 6.0, 10.0, 3.0, 7.0, 11.0],
        label="worked example row 0",
    )


@case("is_contiguous ignores arbitrary strides on size-1 axes and handles empty views", public=True)
def is_contiguous_size_one_and_empty(ctx):
    # Catches is_contiguous_fails_size_one
    fg = ctx.solution
    # Size-1 axes can have any stride (0, 99, etc.) and remain contiguous
    v1 = fg.ViewDescriptor(offset=0, shape=(2, 1, 3, 1), strides=(3, 99, 1, 0))
    check.that(v1.is_contiguous(), "size-1 axes with arbitrary strides must still be contiguous")
    v2 = fg.ViewDescriptor(offset=7, shape=(1, 4, 1), strides=(0, 1, 42))
    check.that(v2.is_contiguous(), "non-zero offset view with unit-stride row-major layout is contiguous")
    v_empty = fg.ViewDescriptor(offset=0, shape=(2, 0, 4), strides=(99, 77, 55))
    check.that(v_empty.is_contiguous(), "empty view (numel == 0) is always contiguous")
    v_bad = fg.ViewDescriptor(offset=0, shape=(2, 3), strides=(4, 1))
    check.that(not v_bad.is_contiguous(), "row stride 4 != 3 on shape (2, 3) is not contiguous")


@case("zero-copy reshape on non-contiguous views inserts zero contiguous copies", public=True)
def zero_copy_reshape_on_noncontiguous(ctx):
    # Catches always_copies_noncontiguous_reshape
    fg = ctx.solution
    g = fg.Graph()
    g.add_input("x", (2, 3, 4), "float32")
    # permute -> (2, 4, 3), strides (12, 1, 4), which is non-contiguous
    g.add_node("p", "permute", ("x",), {"dims": (0, 2, 1)})
    # Splitting axis of size 4 (stride 1) into (2, 2) (strides 2, 1) is valid zero-copy!
    g.add_node("r", "reshape", ("p",), {"shape": (2, 2, 2, 3)})
    g.set_outputs(["r"])

    folded = fg.fold_views(g)
    folded.validate()
    check.at_most("contiguous_copies", _contig_count(folded), 0, unit="copies")
    vr = folded.node("r").attrs["view"]
    check.equal(vr.shape, (2, 2, 2, 3), label="zero-copy reshaped shape")
    check.equal(vr.strides, (12, 2, 1, 4), label="zero-copy reshaped strides")
    check.equal(folded.node("r").attrs["view_root"], "x", label="zero-copy reshape keeps view_root x")

    x = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    check.equal(_materialize_view(x.reshape(-1), vr), fg.eval_graph(g, {"x": x})[0], label="view indexing")


@case("contiguous after a non-zero-offset contiguous slice is NOT elided", public=True)
def contiguous_after_nonzero_offset_slice(ctx):
    # Catches ignores_offset_in_elision and slice_forgets_offset
    fg = ctx.solution
    g = fg.Graph()
    g.add_input("x", (4, 3), "float32")
    # x[1:3, :] has offset=3, shape=(2, 3), strides=(3, 1): is_contiguous() == True, offset != 0!
    g.add_node("sl", "slice", ("x",), {"starts": (1, 0), "stops": (3, 3), "steps": (1, 1)})
    g.add_node("c", "contiguous", ("sl",))
    g.set_outputs(["c"])

    folded = fg.fold_views(g)
    folded.validate()
    sl_view = folded.node("sl").attrs["view"]
    check.equal(sl_view.offset, 3, label="slice offset must advance by start * stride")
    check.that(sl_view.is_contiguous(), "row slice of contiguous 2D tensor is contiguous")
    check.that("c" in folded, "contiguous must NOT be elided when input view has non-zero offset")
    check.equal(folded.node("c").attrs["view"].offset, 0, label="materialized contiguous view has offset 0")
    check.equal(folded.node("c").attrs["source_view"], sl_view, label="source_view recorded on contiguous")
    check.equal(folded.node("c").attrs["source_root"], "x", label="source_root recorded on contiguous")

    x = np.arange(12, dtype=np.float32).reshape(4, 3)
    check.equal(fg.eval_graph(folded, {"x": x})[0], fg.eval_graph(g, {"x": x})[0], label="sliced contiguous")


@case("compose_expand sets stride 0 on prepended and expanded axes and preserves -1")
def compose_expand_and_broadcast_view(ctx):
    # Catches expand_keeps_nonzero_stride
    fg = ctx.solution
    v = fg.ViewDescriptor(offset=2, shape=(1, 3, 1), strides=(12, 4, 1))
    ve = v.compose_expand((5, 2, -1, 4))
    check.equal(ve.offset, 2, label="expand preserves offset")
    check.equal(ve.shape, (5, 2, 3, 4), label="expanded shape")
    check.equal(ve.strides, (0, 0, 4, 0), label="expanded strides (0 on prepended and stretched axes)")

    # Verify view indexing matches NumPy broadcast_to
    flat = np.arange(30, dtype=np.float32)
    base_arr = _materialize_view(flat, v)
    exp_arr = np.broadcast_to(base_arr, (5, 2, 3, 4))
    got_arr = _materialize_view(flat, ve)
    check.equal(got_arr, exp_arr, label="expanded view materialization")


@case("chained slice -> permute -> expand -> reshape: view descriptor matches exact elements")
def complex_view_chain_folding(ctx):
    # Catches never_inserts_contiguous_copy and slice_forgets_offset
    fg = ctx.solution
    g = fg.Graph()
    g.add_input("x", (3, 4, 6), "float32")
    # Slice -> offset = 1*24 + 1*6 + 0 = 30, shape = (2, 2, 3), strides = (24, 6, 2)
    g.add_node("s1", "slice", ("x",), {"starts": (1, 1, 0), "stops": (3, 3, 6), "steps": (1, 1, 2)})
    # Permute -> shape = (2, 3, 2), strides = (6, 2, 24)
    g.add_node("p1", "permute", ("s1",), {"dims": (1, 2, 0)})
    # Unsqueeze + expand -> shape = (2, 4, 3, 2), strides = (6, 0, 2, 24), stays zero-copy on root x
    g.add_node("r_unsq", "reshape", ("p1",), {"shape": (2, 1, 3, 2)})
    g.add_node("e1", "expand", ("r_unsq",), {"shape": (2, 4, 3, 2)})
    # Reshape to (6, 2): chunks of p1 are (2, 6) and (3, 2) which coalesce (6 == 3*2) into (6, 2) plus (2, 24)!
    # So (6, 2) IS zero-copy with strides (2, 24)!
    g.add_node("r_ok", "reshape", ("p1",), {"shape": (6, 2)})
    # Now reshape (6, 2) (strides (2, 24)) to (3, 4): chunk (6, 2) cannot supply factor 4 -> needs copy!
    g.add_node("r_copy", "reshape", ("r_ok",), {"shape": (3, 4)})
    g.set_outputs(["r_ok", "r_copy", "e1"])

    folded = fg.fold_views(g)
    folded.validate()
    check.equal(folded.node("r_ok").attrs["view_root"], "x", label="r_ok must stay zero-copy on root x")
    check.equal(folded.node("r_ok").attrs["view"].offset, 30, label="r_ok preserves slice offset 30")
    check.equal(folded.node("r_ok").attrs["view"].strides, (2, 24), label="r_ok coalesced strides")
    check.equal(folded.node("e1").attrs["view_root"], "x", label="expand e1 must stay zero-copy on root x")
    check.equal(folded.node("e1").attrs["view"].offset, 30, label="expand e1 preserves slice offset 30")
    check.equal(folded.node("e1").attrs["view"].strides, (6, 0, 2, 24), label="expand e1 stride 0 on expanded axis")
    check.at_most("contiguous_copies", _contig_count(folded), 1, unit="copies")
    check.equal(_contig_count(folded), 1, label="r_copy must trigger exactly one contiguous copy")

    x = np.arange(72, dtype=np.float32).reshape(3, 4, 6)
    got_ok, got_cp, got_e1 = fg.eval_graph(folded, {"x": x})
    exp_ok, exp_cp, exp_e1 = fg.eval_graph(g, {"x": x})
    check.equal(_materialize_view(x.reshape(-1), folded.node("r_ok").attrs["view"]), exp_ok, label="r_ok view")
    check.equal(_materialize_view(x.reshape(-1), folded.node("e1").attrs["view"]), exp_e1, label="e1 view")
    check.equal(got_ok, exp_ok, label="r_ok eval")
    check.equal(got_cp, exp_cp, label="r_copy eval")
    check.equal(got_e1, exp_e1, label="e1 eval")


@case("coalesce_axes, -1 reshape, 0-D and all-ones edge cases, and ShapeError checks")
def edge_cases_and_errors(ctx):
    fg = ctx.solution
    # 0-D scalar
    v_scalar = fg.ViewDescriptor.contiguous(())
    check.equal(v_scalar.coalesce_axes(), v_scalar, label="coalesce 0-D")
    check.equal(v_scalar.try_compose_reshape((1, 1)), fg.ViewDescriptor(0, (1, 1), (1, 1)), label="0-D to (1,1)")
    # All-ones view
    v_ones = fg.ViewDescriptor(offset=5, shape=(1, 1, 1), strides=(7, 3, 9))
    check.equal(v_ones.coalesce_axes(), fg.ViewDescriptor(5, (1,), (1,)), label="coalesce all-ones")
    check.equal(v_ones.try_compose_reshape(()), fg.ViewDescriptor(5, (), ()), label="all-ones to 0-D")
    # Empty view
    v_emp = fg.ViewDescriptor(offset=3, shape=(2, 0, 3), strides=(0, 3, 1))
    check.equal(v_emp.coalesce_axes(), fg.ViewDescriptor(3, (0,), (1,)), label="coalesce empty")
    check.equal(v_emp.try_compose_reshape((0, 6)), fg.ViewDescriptor(3, (0, 6), (6, 1)), label="reshape empty")
    # -1 inference in try_compose_reshape
    v_234 = fg.ViewDescriptor.contiguous((2, 3, 4))
    check.equal(v_234.try_compose_reshape((4, -1)), fg.ViewDescriptor(0, (4, 6), (6, 1)), label="-1 reshape")
    # Negative permute dims
    check.equal(v_234.compose_permute((0, -1, -2)).strides, (12, 1, 4), label="negative permute dims")

    # Error checks
    check.raises(fg.ShapeError, v_234.compose_permute, (0, 0, 1), label="duplicate permute dim")
    check.raises(fg.ShapeError, v_234.compose_permute, (0, 1), label="wrong permute rank")
    check.raises(fg.ShapeError, v_234.compose_slice, (0, 0), (2, 3), (1, 1), label="slice rank mismatch")
    check.raises(fg.ShapeError, v_234.compose_slice, (0, 0, 0), (2, 3, 4), (1, 0, 1), label="zero slice step")
    check.raises(fg.ShapeError, v_234.compose_expand, (3, 4), label="expand lower rank")
    check.raises(fg.ShapeError, v_234.compose_expand, (-1, 2, 3, 4), label="expand prepended -1")
    check.raises(fg.ShapeError, v_234.compose_expand, (2, 5, 4), label="expand non-1 axis")
    check.raises(fg.ShapeError, v_234.try_compose_reshape, (-1, -1), label="two -1 dims")
    check.raises(fg.ShapeError, v_234.try_compose_reshape, (5, 5), label="mismatched numel")


@case("seeded random view chains: folded ViewDescriptor matches exact NumPy tensor values")
def seeded_random_view_chains(ctx):
    fg = ctx.solution
    for trial in range(6):
        rng = ctx.child_rng(trial)
        base_shape = (3, 4, 5)
        x = rng.standard_normal(base_shape).astype(np.float32)
        g = fg.Graph()
        g.add_input("x", base_shape, "float32")
        s0 = int(rng.integers(0, 2))
        s1 = int(rng.integers(0, 2))
        step2 = int(rng.choice([1, 2]))
        g.add_node("sl", "slice", ("x",), {"starts": (s0, s1, 0), "stops": (3, 4, 5), "steps": (1, 1, step2)})
        perm = tuple(int(p) for p in rng.permutation(3))
        g.add_node("p", "permute", ("sl",), {"dims": perm})
        # Also test a reshape to flat (-1,) which may or may not need a copy
        g.add_node("flat", "reshape", ("p",), {"shape": (-1,)})
        g.set_outputs(["p", "flat"])

        folded = fg.fold_views(g)
        folded.validate()
        for n in folded.nodes.values():
            check.that("view" in n.attrs and "view_root" in n.attrs, f"node {n.name!r} missing view attrs")

        p_view = folded.node("p").attrs["view"]
        got_p, got_flat = fg.eval_graph(folded, {"x": x})
        exp_p, exp_flat = fg.eval_graph(g, {"x": x})
        check.allclose(_materialize_view(x.reshape(-1), p_view), exp_p, label=f"trial {trial} view indexing")
        check.allclose(got_p, exp_p, label=f"trial {trial} p eval")
        check.allclose(got_flat, exp_flat, label=f"trial {trial} flat eval")

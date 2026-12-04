"""Tests for forge-index-lowering, a lesson of the chain `forge`."""

import re

from learnai.judge import case, check


def _ref_storage_offset(view, linear_idx: int) -> int:
    """Compute exact flat storage offset for linear_idx in row-major order."""
    rem = linear_idx
    total = view.offset
    for d in range(len(view.shape) - 1, -1, -1):
        size = view.shape[d]
        coord = rem % size
        rem //= size
        total += coord * view.strides[d]
    return total


def _verify_lowered_view(fg, view, linear_var: str = "idx", label: str = "view") -> str:
    expr = fg.lower_index_expr(view, linear_var)
    check.that(isinstance(expr, str) and len(expr) > 0, f"{label}: lower_index_expr must return a non-empty string")
    check.that(
        not re.search(r"(?<![A-Za-z0-9_])\d+(?![A-Za-z0-9_])", expr),
        f"{label}: WGSL u32 integer literals must carry the 'u' suffix, got {expr!r}",
    )
    check.that(
        not re.search(r"\*\s*1u?\b", expr),
        f"{label}: unit-stride terms must omit '* 1u', got {expr!r}",
    )
    for idx in range(view.numel):
        got = fg.eval_index_expr(expr, idx, linear_var)
        expected = _ref_storage_offset(view, idx)
        check.equal(
            got,
            expected,
            label=f"{label} offset at {linear_var}={idx} (expr={expr!r})",
        )
    return expr


@case("worked example: contiguous, offset, permuted, and broadcast views", public=True)
def worked_example(ctx):
    # Catches drops_offset, keeps_broadcast_terms, no_contiguous_collapse, wrong_tail_divisor, eval_uses_float_div
    fg = ctx.solution

    # 1. Contiguous (4, 8), offset 0
    v_contig = fg.ViewDescriptor.contiguous((4, 8))
    e_contig = _verify_lowered_view(fg, v_contig, "idx", label="contiguous (4, 8)")
    check.that(
        "/" not in e_contig and "%" not in e_contig and "*" not in e_contig,
        f"contiguous view must collapse without '/', '%', or '*', got {e_contig!r}",
    )

    # 2. Contiguous (4, 8), offset 16
    v_off = fg.ViewDescriptor(offset=16, shape=(4, 8), strides=(8, 1))
    e_off = _verify_lowered_view(fg, v_off, "idx", label="contiguous offset 16")
    check.that(
        "/" not in e_off and "%" not in e_off and "*" not in e_off,
        f"offset contiguous view must collapse without '/', '%', or '*', got {e_off!r}",
    )

    # 3. Permuted (2, 3, 4) -> (0, 2, 1)
    v_perm = fg.ViewDescriptor.contiguous((2, 3, 4)).compose_permute((0, 2, 1))
    e_perm = _verify_lowered_view(fg, v_perm, "idx", label="permuted (2, 4, 3)")
    first8 = [fg.eval_index_expr(e_perm, i, "idx") for i in range(8)]
    check.equal(first8, [0, 4, 8, 1, 5, 9, 2, 6], label="permuted first 8 offsets")

    # 4. Broadcast (1, 4) -> (3, 2, 4)
    v_bcast = fg.lower_broadcast_view(fg.ViewDescriptor.contiguous((1, 4)), (3, 2, 4))
    check.equal(v_bcast.shape, (3, 2, 4), label="broadcast shape")
    check.equal(v_bcast.strides, (0, 0, 1), label="broadcast strides")
    e_bcast = _verify_lowered_view(fg, v_bcast, "idx", label="broadcast (1,4)->(3,2,4)")
    check.that(
        not re.search(r"\*\s*0u?\b", e_bcast),
        f"broadcast expression must drop stride-0 axes (no '* 0u'), got {e_bcast!r}",
    )
    check.that(
        "/" not in e_bcast,
        f"broadcast (3, 2, 4) with strides (0, 0, 1) needs no division, got {e_bcast!r}",
    )


@case("lower_broadcast_view aligns shapes and raises ShapeError on mismatch", public=True)
def broadcast_view_contract(ctx):
    fg = ctx.solution
    v_same = fg.ViewDescriptor.contiguous((3, 5))
    check.equal(fg.lower_broadcast_view(v_same, (3, 5)), v_same, label="identical shape unchanged")

    v_col = fg.ViewDescriptor(offset=7, shape=(3, 1), strides=(2, 2))
    v_exp = fg.lower_broadcast_view(v_col, (2, 3, 5))
    check.equal(v_exp.offset, 7, label="broadcast preserves offset")
    check.equal(v_exp.shape, (2, 3, 5), label="broadcast target shape")
    check.equal(v_exp.strides, (0, 2, 0), label="broadcast strides")
    e_exp = _verify_lowered_view(fg, v_exp, "tid", label="broadcast (3,1)->(2,3,5)")
    check.that(
        not re.search(r"\*\s*0u?\b", e_exp),
        f"broadcast (3,1)->(2,3,5) must drop stride-0 axes, got {e_exp!r}",
    )

    check.raises(
        fg.ShapeError,
        fg.lower_broadcast_view,
        fg.ViewDescriptor.contiguous((3, 4)),
        (3, 5),
        label="incompatible broadcast (3, 4) -> (3, 5)",
    )
    check.raises(
        fg.ShapeError,
        fg.lower_broadcast_view,
        fg.ViewDescriptor.contiguous((2, 3, 4)),
        (3, 4),
        label="lower-rank target (2, 3, 4) -> (3, 4)",
    )


@case("scalar, all-stride-0, size-1, and custom variable name lowering", public=True)
def scalar_and_degenerate_views(ctx):
    # Catches drops_offset, keeps_broadcast_terms
    fg = ctx.solution

    # 0-D scalar view with offset
    v_scalar = fg.ViewDescriptor(offset=11, shape=(), strides=())
    e_scalar = fg.lower_index_expr(v_scalar, "flat_i")
    check.equal(e_scalar, "11u", label="0-D scalar literal carries u suffix")
    check.equal(fg.eval_index_expr(e_scalar, 0, "flat_i"), 11, label="0-D scalar offset")
    check.that("flat_i" not in e_scalar, f"scalar view should not reference linear_var, got {e_scalar!r}")

    # Empty view (numel == 0) with non-zero offset
    v_empty = fg.ViewDescriptor(offset=5, shape=(0, 4), strides=(4, 1))
    e_empty = fg.lower_index_expr(v_empty, "flat_i")
    check.equal(e_empty, "5u", label="empty view returns offset literal with u suffix")

    # 1-element view with offset
    v_one = fg.ViewDescriptor(offset=9, shape=(1, 1, 1), strides=(4, 2, 1))
    e_one = fg.lower_index_expr(v_one, "flat_i")
    check.equal(fg.eval_index_expr(e_one, 0, "flat_i"), 9, label="1-element view offset")
    check.that("flat_i" not in e_one, f"1-element view should not reference linear_var, got {e_one!r}")

    # All-stride-0 broadcast with offset == 0 and offset > 0
    v_zero0 = fg.ViewDescriptor(offset=0, shape=(3, 4), strides=(0, 0))
    e_zero0 = _verify_lowered_view(fg, v_zero0, "flat_i", label="all-zero strides offset 0")
    check.that("flat_i" not in e_zero0, f"all-stride-0 view should be constant, got {e_zero0!r}")

    v_zero5 = fg.ViewDescriptor(offset=5, shape=(2, 3), strides=(0, 0))
    e_zero5 = _verify_lowered_view(fg, v_zero5, "flat_i", label="all-zero strides offset 5")
    check.that("flat_i" not in e_zero5, f"all-stride-0 offset-5 view should be constant, got {e_zero5!r}")

    # Contiguous with interleaved size-1 axes collapses after coalesce_axes
    v_ones = fg.ViewDescriptor(offset=4, shape=(1, 3, 1, 5, 1), strides=(99, 5, 77, 1, 33))
    e_ones = _verify_lowered_view(fg, v_ones, "flat_i", label="size-1 interleaved contiguous")
    check.that(
        "/" not in e_ones and "%" not in e_ones and "*" not in e_ones,
        f"contiguous view with size-1 axes must collapse without '/', '%', '*', got {e_ones!r}",
    )


@case("eval_index_expr enforces integer floor division and rejects unsafe AST nodes", public=True)
def eval_index_expr_safety(ctx):
    # Catches eval_uses_float_div, eval_allows_unsafe_calls
    fg = ctx.solution
    res = fg.eval_index_expr("((idx / 3u) % 4u) * 2u + (idx % 3u) + 10u", 7, "idx")
    check.that(type(res) is int, f"eval_index_expr must return int, got {type(res).__name__}")
    check.equal(res, ((7 // 3) % 4) * 2 + (7 % 3) + 10, label="integer floor division result")

    # Subtraction and custom variable name
    check.equal(fg.eval_index_expr("(pos - 2u) * 3u", 5, "pos"), 9, label="subtraction with custom var")

    # Rejects unsafe or unsupported AST nodes, booleans, and syntax errors with ValueError
    for bad in [
        "abs(idx)",
        "__import__('os')",
        "idx ** 2u",
        "idx << 1u",
        "other_var + 1u",
        "idx.bit_length()",
        "True",
        "False",
        "idx + True",
        "idx +",
        "(idx * 2u",
    ]:
        check.raises(
            ValueError,
            fg.eval_index_expr,
            bad,
            3,
            "idx",
            label=f"reject unsupported expr {bad!r}",
        )


@case("sliced, stepped, and multi-axis coalesced views lower to exact offsets")
def sliced_and_coalesced_views(ctx):
    # Catches drops_offset, wrong_tail_divisor, no_contiguous_collapse
    fg = ctx.solution
    # Sliced + stepped view with non-zero offset
    v_slice = fg.ViewDescriptor.contiguous((3, 5, 4)).compose_slice(
        (1, 1, 0), (3, 5, 4), (1, 2, 1)
    )
    _verify_lowered_view(fg, v_slice, "idx", label="sliced stepped (2, 2, 4)")

    # Outer stride non-contiguous, inner two axes contiguous: (2, 3, 4) strides (24, 4, 1)
    # Coalesces to (2, 12) strides (24, 1), so only one '/' and one '%' needed
    v_coal = fg.ViewDescriptor(offset=3, shape=(2, 3, 4), strides=(24, 4, 1))
    e_coal = _verify_lowered_view(fg, v_coal, "idx", label="partially coalesced (2, 3, 4)")
    check.that(
        e_coal.count("%") <= 1 and e_coal.count("/") <= 1,
        f"coalescing inner contiguous axes (3, 4) should need at most 1 '/' and 1 '%', got {e_coal!r}",
    )

    # Non-symmetric 4-D permutation
    v_4d = fg.ViewDescriptor.contiguous((2, 3, 5, 4)).compose_permute((2, 0, 3, 1))
    _verify_lowered_view(fg, v_4d, "g_idx", label="4-D permute (5, 2, 4, 3)")


@case("property: random permuted, sliced, and broadcast views match exact strided offsets")
def property_random_views(ctx):
    # Catches wrong_tail_divisor, drops_offset, keeps_broadcast_terms, eval_uses_float_div
    fg = ctx.solution

    def prop(rng):
        rank = int(rng.integers(1, 5))
        base_shape = tuple(int(rng.integers(2, 6)) for _ in range(rank))
        vd = fg.ViewDescriptor.contiguous(base_shape)

        # Random slice with optional step and offset
        starts = tuple(int(rng.integers(0, max(1, s - 1))) for s in base_shape)
        stops = tuple(int(rng.integers(st + 1, s + 1)) for st, s in zip(starts, base_shape))
        steps = tuple(int(rng.integers(1, 3)) for _ in base_shape)
        vd = vd.compose_slice(starts, stops, steps)

        # Random permutation
        perm = tuple(int(x) for x in rng.permutation(rank))
        vd = vd.compose_permute(perm)

        # Optionally broadcast any size-1 axes or prepend a broadcast axis
        if rng.random() < 0.5:
            target = list(vd.shape)
            for i, s in enumerate(target):
                if s == 1:
                    target[i] = int(rng.integers(2, 4))
            if len(target) < 4 and rng.random() < 0.5:
                target = [int(rng.integers(2, 4)), *target]
            vd = fg.lower_broadcast_view(vd, tuple(target))

        var = str(rng.choice(["idx", "tid", "elem_i"]))
        expr = _verify_lowered_view(fg, vd, var, label=f"random view {vd}")
        check.that(
            not re.search(r"\*\s*0u?\b", expr),
            f"random view must drop stride-0 axes, got {expr!r}",
        )
        if vd.is_contiguous():
            check.that(
                "/" not in expr and "%" not in expr and "*" not in expr,
                f"contiguous random view must collapse without '/', '%', '*', got {expr!r}",
            )

    check.forall(prop, trials=25)

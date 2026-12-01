"""Tests for nabla-broadcast-arith, a lesson of the chain `nabla`."""

import random

import numpy as np
import torch

import dyad as dd
from learnai.judge import case, check


def _assert_tensor_close(got, expected_torch, label, *, rtol=1e-9, atol=1e-9):
    """Compare a nabla.Tensor against a torch.Tensor on shape and values."""
    check.that(got is not None, f"{label}: expected Tensor, got None")
    check.equal(got.shape, tuple(expected_torch.shape), label=f"{label} shape")
    got_arr = np.asarray(got.tolist(), dtype=np.float64)
    exp_arr = expected_torch.detach().cpu().numpy().astype(np.float64)
    check.allclose(got_arr, exp_arr, rtol=rtol, atol=atol, label=label)


def _assert_grad_close(got_grad, expected_torch, label, *, rtol=1e-9, atol=1e-9):
    """Compare a leaf's nabla.Tensor .grad against a torch.Tensor .grad."""
    check.that(got_grad is not None, f"{label}: expected a Tensor gradient, got None")
    check.equal(got_grad.shape, tuple(expected_torch.shape), label=f"{label} shape")
    check.that(
        got_grad.requires_grad is False and got_grad.grad_fn is None,
        f"{label}: leaf .grad must have requires_grad=False and grad_fn=None",
    )
    got_arr = np.asarray(got_grad.tolist(), dtype=np.float64)
    exp_arr = expected_torch.detach().cpu().numpy().astype(np.float64)
    check.allclose(got_arr, exp_arr, rtol=rtol, atol=atol, label=label)


@case("worked example: broadcast (a - b) / b matches PyTorch and gradcheck", public=True)
def worked_example(ctx):
    nb = ctx.solution
    a_v = [[2.0], [4.0]]
    b_v = [1.0, 2.0, 4.0]
    seed_v = [[1.0, 2.0, 4.0], [2.0, 4.0, 8.0]]

    a = nb.tensor(a_v, dtype=dd.float64, requires_grad=True)
    b = nb.tensor(b_v, dtype=dd.float64, requires_grad=True)
    out = (a - b) / b
    out.backward(nb.tensor(seed_v, dtype=dd.float64))

    at = torch.tensor(a_v, dtype=torch.float64, requires_grad=True)
    bt = torch.tensor(b_v, dtype=torch.float64, requires_grad=True)
    out_t = (at - bt) / bt
    out_t.backward(torch.tensor(seed_v, dtype=torch.float64))

    _assert_tensor_close(out, out_t, "forward (a - b) / b")
    _assert_grad_close(a.grad, at.grad, "a.grad (shape (2, 1))")
    _assert_grad_close(b.grad, bt.grad, "b.grad (shape (3,))")
    check.that(
        nb.gradcheck(lambda u, v: (u - v) / v, (a, b)) is True,
        "gradcheck must pass on broadcast (a - b) / b",
    )


@case("sum_to_size forward, errors, backward, and gradcheck match PyTorch", public=True)
def sum_to_size_forward_and_backward(ctx):
    nb = ctx.solution
    raw = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
    g = nb.tensor(raw, dtype=dd.float64)
    gt = torch.tensor(raw, dtype=torch.float64)

    # Same shape returns the same object.
    check.that(
        nb.sum_to_size(g, (2, 3)) is g,
        "sum_to_size(g, g.shape) must return g directly",
    )

    # Forward reductions across leading axes, size-1 axes, and scalar ().
    for target in [(1, 3), (3,), (2, 1), ()]:
        _assert_tensor_close(
            nb.sum_to_size(g, target),
            gt.sum_to_size(target),
            f"sum_to_size((2, 3) -> {target})",
        )
    # Method forwarding via Tensor.sum_to_size.
    _assert_tensor_close(g.sum_to_size(1, 3), gt.sum_to_size(1, 3), "g.sum_to_size(1, 3)")
    _assert_tensor_close(g.sum_to_size((2, 1)), gt.sum_to_size((2, 1)), "g.sum_to_size((2, 1))")

    # Non-expandable shapes must raise RuntimeError.
    for bad in [(1, 2, 3), (2, 4), (3, 3)]:
        check.raises(
            RuntimeError,
            lambda _b=bad: nb.sum_to_size(g, _b),
            label=f"sum_to_size incompatible shape {bad}",
        )

    # Differentiable sum_to_size: backward matches PyTorch sum_to_size AND passes gradcheck.
    # Catches sum_to_size_backward_no_expand mutant.
    for target, seed_vals in [
        ((1, 3), [[0.5, -1.2, 2.4]]),
        ((3,), [0.5, -1.2, 2.4]),
        ((2, 1), [[1.5], [-0.7]]),
        ((), 2.25),
    ]:
        x = nb.tensor(raw, dtype=dd.float64, requires_grad=True)
        xt = torch.tensor(raw, dtype=torch.float64, requires_grad=True)
        y = nb.sum_to_size(x, target)
        yt = xt.sum_to_size(target)
        check.that(
            isinstance(y.grad_fn, nb.SumToSizeBackward),
            f"sum_to_size({target}) must attach SumToSizeBackward",
        )
        y.backward(nb.tensor(seed_vals, dtype=dd.float64))
        yt.backward(torch.tensor(seed_vals, dtype=torch.float64))
        _assert_grad_close(x.grad, xt.grad, f"sum_to_size backward for target {target}")
        check.that(
            nb.gradcheck(lambda t, _sh=target: nb.sum_to_size(t, _sh), x) is True,
            f"gradcheck must pass for sum_to_size({target})",
        )

    # Squeeze-only differentiable sum_to_size: (1, 3) -> (3,) preserves numel but still attaches SumToSizeBackward.
    # Catches sum_to_size_drops_grad_on_squeeze_only.
    raw_sq = [[1.0, -2.5, 3.5]]
    seed_sq = [0.4, -1.2, 2.0]
    x_sq = nb.tensor(raw_sq, dtype=dd.float64, requires_grad=True)
    xt_sq = torch.tensor(raw_sq, dtype=torch.float64, requires_grad=True)
    y_sq = nb.sum_to_size(x_sq, (3,))
    yt_sq = xt_sq.sum_to_size((3,))
    check.that(
        y_sq.requires_grad and isinstance(y_sq.grad_fn, nb.SumToSizeBackward),
        "squeeze-only sum_to_size((1, 3) -> (3,)) must attach SumToSizeBackward",
    )
    y_sq.backward(nb.tensor(seed_sq, dtype=dd.float64))
    yt_sq.backward(torch.tensor(seed_sq, dtype=torch.float64))
    _assert_grad_close(x_sq.grad, xt_sq.grad, "squeeze-only sum_to_size((1, 3) -> (3,)) backward")
    check.that(
        nb.gradcheck(lambda t: nb.sum_to_size(t, (3,)), x_sq) is True,
        "gradcheck must pass for squeeze-only sum_to_size((1, 3) -> (3,))",
    )


@case("broadcast add, sub, mul, div, neg across bias, 3-D, and 0-D shapes match PyTorch and gradcheck", public=True)
def broadcast_all_five_arithmetic_ops(ctx):
    nb = ctx.solution

    # 1. Bias-like (4, 3) + (3,) and (2, 1, 4) with (3, 4).
    a_v = [[[0.6, -1.2, 0.9, 1.4]], [[-0.8, 2.1, -0.5, 0.3]]]  # (2, 1, 4)
    b_v = [[1.5, -0.4, 2.0, 0.8], [-1.1, 0.7, 1.3, -0.9], [0.5, 1.8, -1.6, 2.2]]  # (3, 4)
    bias_v = [0.4, -0.9, 1.2, -0.3]  # (4,)
    scalar_v = 1.75  # ()

    def expr(a, b, bias, s):
        return -((a + b) * (a - bias)) / (b * b + s)

    a = nb.tensor(a_v, dtype=dd.float64, requires_grad=True)
    b = nb.tensor(b_v, dtype=dd.float64, requires_grad=True)
    bias = nb.tensor(bias_v, dtype=dd.float64, requires_grad=True)
    s = nb.tensor(scalar_v, dtype=dd.float64, requires_grad=True)

    at = torch.tensor(a_v, dtype=torch.float64, requires_grad=True)
    bt = torch.tensor(b_v, dtype=torch.float64, requires_grad=True)
    biast = torch.tensor(bias_v, dtype=torch.float64, requires_grad=True)
    st = torch.tensor(scalar_v, dtype=torch.float64, requires_grad=True)

    out = expr(a, b, bias, s)
    out_t = expr(at, bt, biast, st)
    _assert_tensor_close(out, out_t, "3-D broadcast arithmetic forward")

    seed_v = [
        [[0.2, -0.5, 0.8, 0.1], [0.4, 0.7, -0.3, 0.9], [-0.6, 0.3, 1.1, -0.2]],
        [[-0.3, 0.9, -0.4, 0.6], [0.8, -0.1, 0.5, -0.7], [0.2, 0.4, -0.9, 0.3]],
    ]
    out.backward(nb.tensor(seed_v, dtype=dd.float64))
    out_t.backward(torch.tensor(seed_v, dtype=torch.float64))

    _assert_grad_close(a.grad, at.grad, "3-D broadcast a.grad (2, 1, 4)")
    _assert_grad_close(b.grad, bt.grad, "3-D broadcast b.grad (3, 4)")
    _assert_grad_close(bias.grad, biast.grad, "3-D broadcast bias.grad (4,)")
    _assert_grad_close(s.grad, st.grad, "3-D broadcast scalar s.grad ()")
    check.that(
        nb.gradcheck(expr, (a, b, bias, s)) is True,
        "gradcheck must pass on 3-D + bias + scalar broadcast arithmetic",
    )


@case("reflected and scalar operators (2 - x, 2 / x, x - c, x / c, -x) match PyTorch and gradcheck", public=True)
def reflected_and_scalar_ops(ctx):
    nb = ctx.solution
    raw = [[1.5, -2.5, 0.8], [3.2, -0.6, 1.9]]
    seed_v = [[0.7, -1.1, 0.4], [-0.3, 1.5, 0.9]]

    def fn(x):
        return (2.0 - x) + (3.5 / x) - (x - 1.25) + (x / 2.5) + (-x)

    x = nb.tensor(raw, dtype=dd.float64, requires_grad=True)
    xt = torch.tensor(raw, dtype=torch.float64, requires_grad=True)

    out = fn(x)
    out_t = fn(xt)
    _assert_tensor_close(out, out_t, "reflected and scalar arithmetic forward")

    out.backward(nb.tensor(seed_v, dtype=dd.float64))
    out_t.backward(torch.tensor(seed_v, dtype=torch.float64))
    _assert_grad_close(x.grad, xt.grad, "reflected and scalar arithmetic x.grad")
    check.that(
        nb.gradcheck(fn, x) is True,
        "gradcheck must pass on reflected and scalar arithmetic",
    )


@case("backward nodes use differentiable nabla ops under _grad_enabled=True and return None for non-grad edges", public=True)
def backward_nodes_differentiable_and_none_edges(ctx):
    nb = ctx.solution
    a = nb.tensor([[2.0, -3.0, 1.5], [0.5, 4.0, -1.0]], dtype=dd.float64, requires_grad=True)
    b = nb.tensor([[1.2, 2.5, -0.8], [2.0, -1.5, 3.0]], dtype=dd.float64, requires_grad=True)
    c_no = nb.tensor([[1.2, 2.5, -0.8], [2.0, -1.5, 3.0]], dtype=dd.float64, requires_grad=False)
    g = nb.tensor([[0.5, -1.0, 2.0], [1.5, 0.25, -0.5]], dtype=dd.float64, requires_grad=True)

    prev = nb._grad_enabled
    nb._grad_enabled = True
    try:
        # NegBackward
        neg_node = (-a).grad_fn
        (gn,) = neg_node.apply(g)
        check.that(
            gn.requires_grad and gn.grad_fn is not None,
            "NegBackward.apply must use differentiable nabla ops under _grad_enabled=True",
        )

        # SubBackward: both grad + one non-grad edge
        sub_both = (a - b).grad_fn
        gs0, gs1 = sub_both.apply(g)
        check.that(
            gs0.requires_grad and gs1.requires_grad and gs1.grad_fn is not None,
            "SubBackward.apply must produce differentiable Tensor outputs under _grad_enabled=True",
        )
        gs_only_a, gs_none_b = (a - c_no).grad_fn.apply(g)
        check.that(
            gs_only_a is not None and gs_none_b is None,
            "SubBackward.apply must return None for a non-grad right operand",
        )
        gs_none_a, gs_only_b = (c_no - b).grad_fn.apply(g)
        check.that(
            gs_none_a is None and gs_only_b is not None,
            "SubBackward.apply must return None for a non-grad left operand",
        )

        # DivBackward: catches div_raw_data_not_differentiable and div_detaches_b_in_ga!
        div_both = (a / b).grad_fn
        gd0, gd1 = div_both.apply(g)
        check.that(
            gd0.requires_grad and gd0.grad_fn is not None,
            "DivBackward.apply ga must use differentiable nabla ops under _grad_enabled=True",
        )
        check.that(
            gd1.requires_grad and gd1.grad_fn is not None,
            "DivBackward.apply gb must use differentiable nabla ops under _grad_enabled=True",
        )
        g_nograd = nb.tensor([[0.5, -1.0, 2.0], [1.5, 0.25, -0.5]], dtype=dd.float64, requires_grad=False)
        gd0_ng, gd1_ng = div_both.apply(g_nograd)
        check.that(
            gd0_ng.requires_grad and gd0_ng.grad_fn is not None,
            "DivBackward.apply ga with non-grad g must stay differentiable through saved b",
        )
        check.that(
            gd1_ng.requires_grad and gd1_ng.grad_fn is not None,
            "DivBackward.apply gb with non-grad g must stay differentiable through saved a and b",
        )
        gd_only_a, gd_none_b = (a / c_no).grad_fn.apply(g)
        check.that(
            gd_only_a is not None and gd_none_b is None,
            "DivBackward.apply must return None for a non-grad denominator",
        )
        gd_none_a, gd_only_b = (c_no / b).grad_fn.apply(g)
        check.that(
            gd_none_a is None and gd_only_b is not None and gd_only_b.requires_grad,
            "DivBackward.apply must return None for a non-grad numerator",
        )

        # SumToSizeBackward: differentiable expand + non-grad edge check.
        s_node = nb.sum_to_size(a, (1, 3)).grad_fn
        g_small = nb.tensor([[0.5, -1.0, 2.0]], dtype=dd.float64, requires_grad=True)
        (g_exp,) = s_node.apply(g_small)
        check.equal(g_exp.shape, (2, 3), label="SumToSizeBackward.apply output shape")
        check.that(
            g_exp.requires_grad and g_exp.grad_fn is not None,
            "SumToSizeBackward.apply must use differentiable nabla ops under _grad_enabled=True",
        )
        s_nograd = nb.SumToSizeBackward(c_no)
        check.that(
            s_nograd.apply(g_small) == (None,),
            "SumToSizeBackward.apply must return (None,) when input edge has function is None",
        )
    finally:
        nb._grad_enabled = prev


@case("broadcast preserves size-1 axes on both operands: (3, 1) + (1, 4) and (2, 1, 3) * (1, 4, 1)")
def broadcast_preserves_size_one_axes(ctx):
    nb = ctx.solution
    # Catches drops_size_one_dims and forgets_engine_sum_to_size mutants.
    a1_v = [[1.5], [-2.0], [0.75]]  # (3, 1)
    b1_v = [[0.5, -1.0, 2.5, 1.25]]  # (1, 4)
    seed1_v = [[0.2, 0.4, -0.6, 0.8], [1.0, -0.5, 0.3, -0.7], [-0.4, 0.9, 0.1, 0.6]]

    a1 = nb.tensor(a1_v, dtype=dd.float64, requires_grad=True)
    b1 = nb.tensor(b1_v, dtype=dd.float64, requires_grad=True)
    (a1 + b1).backward(nb.tensor(seed1_v, dtype=dd.float64))

    a1t = torch.tensor(a1_v, dtype=torch.float64, requires_grad=True)
    b1t = torch.tensor(b1_v, dtype=torch.float64, requires_grad=True)
    (a1t + b1t).backward(torch.tensor(seed1_v, dtype=torch.float64))
    _assert_grad_close(a1.grad, a1t.grad, "(3, 1) + (1, 4) a.grad")
    _assert_grad_close(b1.grad, b1t.grad, "(3, 1) + (1, 4) b.grad")

    a2_v = [[[0.5, -1.5, 2.0]], [[1.2, 0.8, -0.4]]]  # (2, 1, 3)
    b2_v = [[[1.0], [-2.0], [0.5], [1.5]]]  # (1, 4, 1)
    seed2_v = [
        [[0.1 * (i * 12 + j * 3 + k + 1) for k in range(3)] for j in range(4)] for i in range(2)
    ]

    a2 = nb.tensor(a2_v, dtype=dd.float64, requires_grad=True)
    b2 = nb.tensor(b2_v, dtype=dd.float64, requires_grad=True)
    (a2 * b2).backward(nb.tensor(seed2_v, dtype=dd.float64))

    a2t = torch.tensor(a2_v, dtype=torch.float64, requires_grad=True)
    b2t = torch.tensor(b2_v, dtype=torch.float64, requires_grad=True)
    (a2t * b2t).backward(torch.tensor(seed2_v, dtype=torch.float64))
    _assert_grad_close(a2.grad, a2t.grad, "(2, 1, 3) * (1, 4, 1) a.grad")
    _assert_grad_close(b2.grad, b2t.grad, "(2, 1, 3) * (1, 4, 1) b.grad")


@case("division fan-out x / x and rational expression (a - b) / (a + b) match PyTorch and gradcheck")
def division_fanout_and_rational(ctx):
    nb = ctx.solution
    # x / x has exact derivative 0 everywhere (catches div_wrong_sign_on_b and div_missing_b_squared).
    x_v = [[1.5, -2.0, 3.0], [0.7, 2.5, -1.2]]
    seed_v = [[1.0, -0.5, 2.0], [0.3, 1.2, -0.8]]
    x = nb.tensor(x_v, dtype=dd.float64, requires_grad=True)
    (x / x).backward(nb.tensor(seed_v, dtype=dd.float64))
    xt = torch.tensor(x_v, dtype=torch.float64, requires_grad=True)
    (xt / xt).backward(torch.tensor(seed_v, dtype=torch.float64))
    _assert_grad_close(x.grad, xt.grad, "x / x grad (must be 0)")

    # (a - b) / (a + b) with broadcast b of shape (1, 3).
    a_v = [[2.5, 1.2, -0.8], [0.9, 3.1, 1.7]]
    b_v = [[1.1, 2.4, 3.5]]
    a = nb.tensor(a_v, dtype=dd.float64, requires_grad=True)
    b = nb.tensor(b_v, dtype=dd.float64, requires_grad=True)
    ((a - b) / (a + b)).backward(nb.tensor(seed_v, dtype=dd.float64))

    at = torch.tensor(a_v, dtype=torch.float64, requires_grad=True)
    bt = torch.tensor(b_v, dtype=torch.float64, requires_grad=True)
    ((at - bt) / (at + bt)).backward(torch.tensor(seed_v, dtype=torch.float64))
    _assert_grad_close(a.grad, at.grad, "(a - b) / (a + b) a.grad")
    _assert_grad_close(b.grad, bt.grad, "(a - b) / (a + b) b.grad")
    check.that(
        nb.gradcheck(lambda u, v: (u - v) / (u + v), (a, b)) is True,
        "gradcheck must pass on broadcast (a - b) / (a + b)",
    )


@case("float32 precision and non-grad paths produce no grad_fn")
def float32_and_non_grad_paths(ctx):
    nb = ctx.solution
    a_v = [[1.5, -2.0, 0.7], [3.1, 0.4, -1.2]]
    b_v = [0.8, -1.3, 2.5]
    seed_v = [[0.4, -0.2, 1.1], [-0.5, 0.8, 0.3]]

    a = nb.tensor(a_v, dtype=dd.float32, requires_grad=True)
    b = nb.tensor(b_v, dtype=dd.float32, requires_grad=True)
    out = -(a - b) / (b * b + 1.0)
    out.backward(nb.tensor(seed_v, dtype=dd.float32))

    at = torch.tensor(a_v, dtype=torch.float32, requires_grad=True)
    bt = torch.tensor(b_v, dtype=torch.float32, requires_grad=True)
    out_t = -(at - bt) / (bt * bt + 1.0)
    out_t.backward(torch.tensor(seed_v, dtype=torch.float32))
    _assert_tensor_close(out, out_t, "float32 forward", rtol=1e-5, atol=1e-6)
    _assert_grad_close(a.grad, at.grad, "float32 a.grad", rtol=1e-5, atol=1e-6)
    _assert_grad_close(b.grad, bt.grad, "float32 b.grad", rtol=1e-5, atol=1e-6)

    # Non-grad inputs must produce requires_grad=False and grad_fn=None.
    p = nb.tensor(a_v, dtype=dd.float64, requires_grad=False)
    q = nb.tensor(b_v, dtype=dd.float64, requires_grad=False)
    for name, res in [
        ("neg", -p),
        ("sub", p - q),
        ("div", p / q),
        ("sum_to_size", nb.sum_to_size(p, (3,))),
    ]:
        check.that(
            res.requires_grad is False and res.grad_fn is None,
            f"{name} on requires_grad=False inputs must return requires_grad=False and grad_fn=None",
        )


@case("seeded random broadcast arithmetic expressions match PyTorch 2.15 and gradcheck")
def seeded_random_broadcast_property(ctx):
    nb = ctx.solution
    rng = random.Random(ctx.seed)

    def rand_nested(sh, low=-1.5, high=1.5):
        if not sh:
            return rng.uniform(low, high)
        return [rand_nested(sh[1:], low, high) for _ in range(sh[0])]

    shape_triples = [
        ((2, 3), (1, 3), (3,)),
        ((2, 1, 3), (4, 3), (1, 3)),
        ((3, 1), (1, 4), ()),
        ((2, 3), (2, 1), (1, 3)),
    ]
    for trial, (sa, sb, sc) in enumerate(shape_triples):
        a_v = rand_nested(sa)
        b_v = rand_nested(sb)
        # Keep denominator bounded away from 0.
        c_v = rand_nested(sc, 0.8, 2.5)

        a = nb.tensor(a_v, dtype=dd.float64, requires_grad=True)
        b = nb.tensor(b_v, dtype=dd.float64, requires_grad=True)
        c = nb.tensor(c_v, dtype=dd.float64, requires_grad=True)

        at = torch.tensor(a_v, dtype=torch.float64, requires_grad=True)
        bt = torch.tensor(b_v, dtype=torch.float64, requires_grad=True)
        ct = torch.tensor(c_v, dtype=torch.float64, requires_grad=True)

        def fn(u, v, w):
            return (-u + v) * (u - w) / (w + 0.5)

        out = fn(a, b, c)
        out_t = fn(at, bt, ct)
        _assert_tensor_close(out, out_t, f"trial {trial} forward")

        seed_v = rand_nested(out.shape)
        out.backward(nb.tensor(seed_v, dtype=dd.float64))
        out_t.backward(torch.tensor(seed_v, dtype=torch.float64))
        _assert_grad_close(a.grad, at.grad, f"trial {trial} a.grad")
        _assert_grad_close(b.grad, bt.grad, f"trial {trial} b.grad")
        _assert_grad_close(c.grad, ct.grad, f"trial {trial} c.grad")
        check.that(
            nb.gradcheck(fn, (a, b, c)) is True,
            f"trial {trial}: gradcheck failed on random broadcast expression",
        )

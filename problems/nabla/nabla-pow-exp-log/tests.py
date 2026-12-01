"""Tests for nabla-pow-exp-log, a lesson of the chain `nabla`."""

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


@case("worked example: x ** y, zero-exponent guard, sqrt, log, and exp match PyTorch and gradcheck", public=True)
def worked_example(ctx):
    nb = ctx.solution

    # 1. Tensor power: [2.0, 4.0] ** [3.0, 0.5] -> [8.0, 2.0].
    x = nb.tensor([2.0, 4.0], dtype=dd.float64, requires_grad=True)
    y = nb.tensor([3.0, 0.5], dtype=dd.float64, requires_grad=True)
    z = x ** y
    z.backward(nb.ones(2, dtype=dd.float64))

    xt = torch.tensor([2.0, 4.0], dtype=torch.float64, requires_grad=True)
    yt = torch.tensor([3.0, 0.5], dtype=torch.float64, requires_grad=True)
    zt = xt ** yt
    zt.backward(torch.ones(2, dtype=torch.float64))
    _assert_tensor_close(z, zt, "x ** y forward")
    _assert_grad_close(x.grad, xt.grad, "x ** y base grad")
    _assert_grad_close(y.grad, yt.grad, "x ** y exponent grad")
    check.that(nb.gradcheck(lambda u, v: u ** v, (x, y)) is True, "gradcheck on x ** y")

    # 2. Zero-exponent guard: [0.0, 2.0, -3.0] ** 0 -> grad [0.0, 0.0, 0.0] (no NaN).
    xz = nb.tensor([0.0, 2.0, -3.0], dtype=dd.float64, requires_grad=True)
    (xz ** 0).backward(nb.ones(3, dtype=dd.float64))
    xzt = torch.tensor([0.0, 2.0, -3.0], dtype=torch.float64, requires_grad=True)
    (xzt ** 0).backward(torch.ones(3, dtype=torch.float64))
    _assert_grad_close(xz.grad, xzt.grad, "x ** 0 grad at x = 0")

    # 3. sqrt, log, exp with unit seeds.
    for name, vals, fn_n, fn_t in [
        ("sqrt", [1.0, 4.0, 9.0], lambda t: t.sqrt(), lambda t: t.sqrt()),
        ("log", [1.0, 2.0, 4.0], lambda t: t.log(), lambda t: t.log()),
        ("exp", [0.0, 1.0, 2.0], lambda t: t.exp(), lambda t: t.exp()),
    ]:
        u = nb.tensor(vals, dtype=dd.float64, requires_grad=True)
        ut = torch.tensor(vals, dtype=torch.float64, requires_grad=True)
        out = fn_n(u)
        out_t = fn_t(ut)
        _assert_tensor_close(out, out_t, f"{name} forward")
        out.backward(nb.ones(3, dtype=dd.float64))
        out_t.backward(torch.ones(3, dtype=torch.float64))
        _assert_grad_close(u.grad, ut.grad, f"{name} grad")
        check.that(nb.gradcheck(fn_n, u) is True, f"gradcheck must pass on {name}")


@case("scalar pow (0, 1, 2.5, -1), reflected 2.0 ** x, and module exp/log/sqrt match PyTorch and gradcheck", public=True)
def scalar_pow_and_rpow(ctx):
    nb = ctx.solution
    raw = [[0.5, 1.4, 2.2], [0.9, 1.8, 3.1]]
    seed_v = [[0.3, -0.7, 1.2], [0.5, 0.9, -0.4]]

    for c in [0, 1, 2.5, -1]:
        x = nb.tensor(raw, dtype=dd.float64, requires_grad=True)
        xt = torch.tensor(raw, dtype=torch.float64, requires_grad=True)
        out = x ** c
        out_t = xt ** c
        _assert_tensor_close(out, out_t, f"x ** {c} forward")
        out.backward(nb.tensor(seed_v, dtype=dd.float64))
        out_t.backward(torch.tensor(seed_v, dtype=torch.float64))
        _assert_grad_close(x.grad, xt.grad, f"x ** {c} grad")
        check.that(nb.gradcheck(lambda t, _c=c: t ** _c, x) is True, f"gradcheck on x ** {c}")

    # Reflected 2.0 ** x via __rpow__, plus module-level exp/log/sqrt.
    def fn_n(t):
        return (2.0 ** t) + nb.exp(t * 0.25) + nb.log(t + 1.0) + nb.sqrt(t + 0.5)

    def fn_t(t):
        return (2.0 ** t) + torch.exp(t * 0.25) + torch.log(t + 1.0) + torch.sqrt(t + 0.5)

    x = nb.tensor(raw, dtype=dd.float64, requires_grad=True)
    xt = torch.tensor(raw, dtype=torch.float64, requires_grad=True)
    out = fn_n(x)
    out_t = fn_t(xt)
    _assert_tensor_close(out, out_t, "2.0 ** x + exp + log + sqrt forward")
    out.backward(nb.tensor(seed_v, dtype=dd.float64))
    out_t.backward(torch.tensor(seed_v, dtype=torch.float64))
    _assert_grad_close(x.grad, xt.grad, "2.0 ** x + exp + log + sqrt grad")
    check.that(nb.gradcheck(fn_n, x) is True, "gradcheck on 2.0 ** x + exp + log + sqrt")


@case("tensor pow with broadcast shapes and zero-domain edges matches PyTorch and gradcheck", public=True)
def tensor_pow_broadcast_and_zeros(ctx):
    nb = ctx.solution

    # Broadcast shapes (2, 1, 3) ** (1, 4, 3).
    a_v = [[[0.6, 1.5, 2.3]], [[1.1, 2.0, 0.8]]]
    b_v = [[[1.2, -0.5, 0.7], [0.4, 2.0, -1.0], [1.5, 0.3, 1.8], [-0.8, 1.1, 0.5]]]
    seed_v = [
        [[0.2 * (i * 12 + j * 3 + k + 1) - 1.5 for k in range(3)] for j in range(4)]
        for i in range(2)
    ]

    a = nb.tensor(a_v, dtype=dd.float64, requires_grad=True)
    b = nb.tensor(b_v, dtype=dd.float64, requires_grad=True)
    at = torch.tensor(a_v, dtype=torch.float64, requires_grad=True)
    bt = torch.tensor(b_v, dtype=torch.float64, requires_grad=True)

    out = a ** b
    out_t = at ** bt
    _assert_tensor_close(out, out_t, "broadcast (2, 1, 3) ** (1, 4, 3) forward")
    out.backward(nb.tensor(seed_v, dtype=dd.float64))
    out_t.backward(torch.tensor(seed_v, dtype=torch.float64))
    _assert_grad_close(a.grad, at.grad, "broadcast tensor pow a.grad")
    _assert_grad_close(b.grad, bt.grad, "broadcast tensor pow b.grad")
    check.that(
        nb.gradcheck(lambda u, v: u ** v, (a, b)) is True,
        "gradcheck must pass on broadcast tensor pow",
    )

    # Zero-domain edge cases: x == 0 with y in {0, 1, 2} (catches pow_tensor_missing_zero_guard).
    for yvals in ([0.0, 3.0], [1.0, 3.0], [2.0, 3.0]):
        u = nb.tensor([0.0, 2.0], dtype=dd.float64, requires_grad=True)
        v = nb.tensor(yvals, dtype=dd.float64, requires_grad=True)
        ut = torch.tensor([0.0, 2.0], dtype=torch.float64, requires_grad=True)
        vt = torch.tensor(yvals, dtype=torch.float64, requires_grad=True)
        (u ** v).backward(nb.ones(2, dtype=dd.float64))
        (ut ** vt).backward(torch.ones(2, dtype=torch.float64))
        _assert_grad_close(u.grad, ut.grad, f"x=0 tensor pow gx for y={yvals}")
        _assert_grad_close(v.grad, vt.grad, f"x=0 tensor pow gy for y={yvals}")


@case("combined expression with all five ops matches PyTorch and gradcheck", public=True)
def combined_all_five_ops(ctx):
    nb = ctx.solution
    x_v = [[0.5, 1.4, 2.2], [0.9, 1.8, 3.1]]
    y_v = [[1.5, -0.5, 2.0], [0.7, 1.2, -1.0]]
    seed_v = [[0.3, -0.7, 1.2], [0.5, 0.9, -0.4]]

    def fn(a, b):
        return (a ** 2.5) + (a ** b) + a.sqrt() + (a * 0.3).exp() + (a + 1.0).log()

    x = nb.tensor(x_v, dtype=dd.float64, requires_grad=True)
    y = nb.tensor(y_v, dtype=dd.float64, requires_grad=True)
    xt = torch.tensor(x_v, dtype=torch.float64, requires_grad=True)
    yt = torch.tensor(y_v, dtype=torch.float64, requires_grad=True)

    out = fn(x, y)
    out_t = fn(xt, yt)
    _assert_tensor_close(out, out_t, "combined forward")
    out.backward(nb.tensor(seed_v, dtype=dd.float64))
    out_t.backward(torch.tensor(seed_v, dtype=torch.float64))
    _assert_grad_close(x.grad, xt.grad, "combined x.grad")
    _assert_grad_close(y.grad, yt.grad, "combined y.grad")
    check.that(nb.gradcheck(fn, (x, y)) is True, "gradcheck on combined expression")


@case("backward nodes use differentiable nabla ops under _grad_enabled=True and respect non-grad edges", public=True)
def backward_nodes_differentiable_and_none_edges(ctx):
    nb = ctx.solution
    x = nb.tensor([[1.5, 2.5, 3.5], [0.8, 1.9, 4.2]], dtype=dd.float64, requires_grad=True)
    y = nb.tensor([[1.2, 2.0, 0.5], [2.5, -0.5, 1.5]], dtype=dd.float64, requires_grad=True)
    y_no = nb.tensor([[2.0, 3.0, 2.0], [3.0, 2.0, 4.0]], dtype=dd.float64, requires_grad=False)
    x_no = nb.tensor([[1.5, 2.5, 3.5], [0.8, 1.9, 4.2]], dtype=dd.float64, requires_grad=False)
    g = nb.tensor([[0.5, -1.0, 2.0], [1.2, -0.4, 0.8]], dtype=dd.float64, requires_grad=True)

    prev = nb._grad_enabled
    nb._grad_enabled = True
    try:
        # Catches pow_scalar_raw_data_math and any raw .data backward node.
        for name, node in [
            ("PowScalarBackward", (x ** 2.5).grad_fn),
            ("SqrtBackward", x.sqrt().grad_fn),
            ("ExpBackward", x.exp().grad_fn),
            ("LogBackward", x.log().grad_fn),
        ]:
            (gin,) = node.apply(g)
            check.that(
                gin.requires_grad and gin.grad_fn is not None,
                f"{name}.apply must use differentiable nabla ops under _grad_enabled=True",
            )

        # PowTensorBackward on positive non-zero inputs: both outputs differentiable.
        gx, gy = (x ** y).grad_fn.apply(g)
        check.that(
            gx.requires_grad and gx.grad_fn is not None,
            "PowTensorBackward.apply gx must use differentiable nabla ops on non-zero inputs",
        )
        check.that(
            gy.requires_grad and gy.grad_fn is not None,
            "PowTensorBackward.apply gy must use differentiable nabla ops on non-zero inputs",
        )

        # Non-grad edges return None (and do not evaluate log on negative base!).
        # Catches pow_tensor_ignores_non_grad_edge mutant.
        neg_x = nb.tensor([[-2.0, -3.0, -1.5], [-4.0, -2.5, -0.5]], dtype=dd.float64, requires_grad=True)
        gx_only, gy_none = (neg_x ** y_no).grad_fn.apply(g)
        check.that(
            gx_only is not None and gy_none is None,
            "PowTensorBackward.apply must return None for a non-grad exponent",
        )
        check.finite(np.asarray(gx_only.tolist(), dtype=np.float64), label="gx on negative base with non-grad int exponent")

        gx_none, gy_only = (x_no ** y).grad_fn.apply(g)
        check.that(
            gx_none is None and gy_only is not None and gy_only.requires_grad,
            "PowTensorBackward.apply must return None for a non-grad base",
        )
    finally:
        nb._grad_enabled = prev


@case("broadcast zero-domain tensor pow and negative base with integer exponent match PyTorch")
def zero_and_negative_base_edges(ctx):
    nb = ctx.solution

    # Broadcast [[0.0], [2.0]] ** [0.0, 1.0, 2.0] with non-uniform seed.
    a_v = [[0.0], [2.0]]
    b_v = [0.0, 1.0, 2.0]
    seed_v = [[0.5, -1.0, 2.0], [1.5, 0.25, -0.75]]
    a = nb.tensor(a_v, dtype=dd.float64, requires_grad=True)
    b = nb.tensor(b_v, dtype=dd.float64, requires_grad=True)
    at = torch.tensor(a_v, dtype=torch.float64, requires_grad=True)
    bt = torch.tensor(b_v, dtype=torch.float64, requires_grad=True)
    (a ** b).backward(nb.tensor(seed_v, dtype=dd.float64))
    (at ** bt).backward(torch.tensor(seed_v, dtype=torch.float64))
    _assert_grad_close(a.grad, at.grad, "broadcast x=0 pow a.grad")
    _assert_grad_close(b.grad, bt.grad, "broadcast x=0 pow b.grad")

    # Negative base with non-grad integer tensor exponent: backward must succeed with no NaN.
    neg_v = [-2.0, -3.0, -1.5]
    exp_v = [2.0, 3.0, 4.0]
    u = nb.tensor(neg_v, dtype=dd.float64, requires_grad=True)
    v = nb.tensor(exp_v, dtype=dd.float64, requires_grad=False)
    ut = torch.tensor(neg_v, dtype=torch.float64, requires_grad=True)
    vt = torch.tensor(exp_v, dtype=torch.float64, requires_grad=False)
    (u ** v).backward(nb.ones(3, dtype=dd.float64))
    (ut ** vt).backward(torch.ones(3, dtype=torch.float64))
    _assert_grad_close(u.grad, ut.grad, "negative base ** non-grad int tensor exponent")

    # x == 0 with negative exponent y < 0: PyTorch 2.15 only zeros gy when (x == 0) & (y >= 0),
    # so at x = 0.0, y = -1.0 both x.grad and y.grad are -inf (catches pow_tensor_gy_ignores_y_ge_0).
    x_neg_exp = nb.tensor([0.0], dtype=dd.float64, requires_grad=True)
    y_neg_exp = nb.tensor([-1.0], dtype=dd.float64, requires_grad=True)
    xt_neg_exp = torch.tensor([0.0], dtype=torch.float64, requires_grad=True)
    yt_neg_exp = torch.tensor([-1.0], dtype=torch.float64, requires_grad=True)
    (x_neg_exp ** y_neg_exp).backward(nb.ones(1, dtype=dd.float64))
    (xt_neg_exp ** yt_neg_exp).backward(torch.ones(1, dtype=torch.float64))
    _assert_grad_close(x_neg_exp.grad, xt_neg_exp.grad, "x=0, y=-1 pow x.grad (-inf)")
    _assert_grad_close(y_neg_exp.grad, yt_neg_exp.grad, "x=0, y=-1 pow y.grad (-inf)")


@case("saved tensors (output for exp/sqrt, input for log) and non-grad forward paths")
def saved_tensors_and_non_grad_paths(ctx):
    nb = ctx.solution
    x = nb.tensor([1.0, 2.0, 4.0], dtype=dd.float64, requires_grad=True)

    e = x.exp()
    check.that(
        e.grad_fn.saved_tensors == (e,),
        "ExpBackward must save its output tensor so backward reuses exp(x)",
    )
    s = x.sqrt()
    check.that(
        s.grad_fn.saved_tensors == (s,),
        "SqrtBackward must save its output tensor so backward reuses sqrt(x)",
    )
    lg = x.log()
    check.that(
        lg.grad_fn.saved_tensors == (x,),
        "LogBackward must save its input tensor x",
    )

    p = nb.tensor([1.0, 2.0, 4.0], dtype=dd.float64, requires_grad=False)
    q = nb.tensor([0.5, 1.5, 2.0], dtype=dd.float64, requires_grad=False)
    for name, res in [
        ("pow scalar", p ** 2.5),
        ("pow tensor", p ** q),
        ("sqrt", p.sqrt()),
        ("exp", p.exp()),
        ("log", p.log()),
    ]:
        check.that(
            res.requires_grad is False and res.grad_fn is None,
            f"{name} on requires_grad=False inputs must return requires_grad=False and grad_fn=None",
        )


@case("float32 precision matches PyTorch 2.15 across all five operations")
def float32_accuracy(ctx):
    nb = ctx.solution
    x_v = [[0.6, 1.5, 2.4], [1.1, 2.0, 3.2]]
    y_v = [[1.3, -0.4, 1.8], [0.6, 1.1, -0.7]]
    seed_v = [[0.4, -0.6, 1.1], [-0.3, 0.8, 0.5]]

    def fn(a, b):
        return (a ** 2.5) + (a ** b) + a.sqrt() + (a * 0.25).exp() + (a + 0.5).log()

    x = nb.tensor(x_v, dtype=dd.float32, requires_grad=True)
    y = nb.tensor(y_v, dtype=dd.float32, requires_grad=True)
    xt = torch.tensor(x_v, dtype=torch.float32, requires_grad=True)
    yt = torch.tensor(y_v, dtype=torch.float32, requires_grad=True)

    out = fn(x, y)
    out_t = fn(xt, yt)
    _assert_tensor_close(out, out_t, "float32 forward", rtol=1e-5, atol=1e-6)
    out.backward(nb.tensor(seed_v, dtype=dd.float32))
    out_t.backward(torch.tensor(seed_v, dtype=torch.float32))
    _assert_grad_close(x.grad, xt.grad, "float32 x.grad", rtol=1e-5, atol=1e-6)
    _assert_grad_close(y.grad, yt.grad, "float32 y.grad", rtol=1e-5, atol=1e-6)


@case("seeded random positive tensors match PyTorch 2.15 and pass gradcheck")
def seeded_random_transcendental_property(ctx):
    nb = ctx.solution
    rng = random.Random(ctx.seed)

    def rand_nested(sh, low, high):
        if not sh:
            return rng.uniform(low, high)
        return [rand_nested(sh[1:], low, high) for _ in range(sh[0])]

    pairs = [((2, 3), (1, 3)), ((2, 1, 3), (3,)), ((3, 1), (1, 4))]
    for trial, (sa, sb) in enumerate(pairs):
        a_v = rand_nested(sa, 0.4, 2.5)
        b_v = rand_nested(sb, -1.2, 2.0)

        a = nb.tensor(a_v, dtype=dd.float64, requires_grad=True)
        b = nb.tensor(b_v, dtype=dd.float64, requires_grad=True)
        at = torch.tensor(a_v, dtype=torch.float64, requires_grad=True)
        bt = torch.tensor(b_v, dtype=torch.float64, requires_grad=True)

        def fn(u, v):
            return (u ** v) + (u ** 1.5) + u.sqrt() + (v * 0.4).exp() + u.log()

        out = fn(a, b)
        out_t = fn(at, bt)
        _assert_tensor_close(out, out_t, f"trial {trial} forward")

        seed_v = rand_nested(out.shape, -1.0, 1.0)
        out.backward(nb.tensor(seed_v, dtype=dd.float64))
        out_t.backward(torch.tensor(seed_v, dtype=torch.float64))
        _assert_grad_close(a.grad, at.grad, f"trial {trial} a.grad")
        _assert_grad_close(b.grad, bt.grad, f"trial {trial} b.grad")
        check.that(
            nb.gradcheck(fn, (a, b)) is True,
            f"trial {trial}: gradcheck failed on random transcendental expression",
        )

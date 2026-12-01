"""Tests for nabla-create-graph, a lesson of the chain `nabla`."""

import warnings

import numpy as np
import torch

import dyad as dd
from learnai.judge import case, check


def _assert_close_torch(got, expected_torch, label, *, rtol=1e-9, atol=1e-9):
    """Compare a nabla.Tensor against a torch.Tensor in float64."""
    check.that(got is not None, f"{label}: expected a Tensor, got None")
    check.equal(got.shape, tuple(expected_torch.shape), label=f"{label} shape")
    got_arr = np.asarray(got.tolist(), dtype=np.float64)
    exp_arr = expected_torch.detach().cpu().numpy().astype(np.float64)
    check.allclose(got_arr, exp_arr, rtol=rtol, atol=atol, label=label)


@case("verification table: 3rd derivative, out-of-place backward(create_graph=True), and exact hvp", public=True)
def verification_table(ctx):
    nb = ctx.solution

    # 1. f(x) = sum(x^4) -> 4x^3 -> 12x^2 -> 24x.
    x = nb.tensor([2.0, -1.5], dtype=dd.float64, requires_grad=True)
    y = (x ** 4).sum()
    (g1,) = nb.grad(y, x, create_graph=True)
    check.that(g1.requires_grad is True and g1.grad_fn is not None, "g1 must carry a live graph")
    _assert_close_torch(g1, torch.tensor([32.0, -13.5], dtype=torch.float64), "1st deriv of x^4")
    (g2,) = nb.grad(g1.sum(), x, create_graph=True)
    _assert_close_torch(g2, torch.tensor([48.0, 27.0], dtype=torch.float64), "2nd deriv of x^4")
    (g3,) = nb.grad(g2.sum(), x)
    _assert_close_torch(g3, torch.tensor([48.0, -36.0], dtype=torch.float64), "3rd deriv of x^4")

    # 2. Out-of-place leaf accumulation via two backward(create_graph=True) calls.
    a = nb.tensor([2.0, 3.0], dtype=dd.float64, requires_grad=True)
    (a ** 3).sum().backward(create_graph=True)
    (a ** 2).sum().backward(create_graph=True)
    check.that(
        a.grad is not None and a.grad.requires_grad is True and a.grad.grad_fn is not None,
        "a.grad after backward(create_graph=True) must require grad and carry a grad_fn",
    )
    _assert_close_torch(a.grad, torch.tensor([16.0, 33.0], dtype=torch.float64), "accumulated a.grad")
    (a2,) = nb.grad(a.grad.sum(), a)
    _assert_close_torch(a2, torch.tensor([14.0, 20.0], dtype=torch.float64), "d(a.grad)/da")

    # 3. Exact hvp on q(t) = sum(t^3) + 0.5 * (sum(t^2))^2.
    def q(t):
        return (t ** 3).sum() + 0.5 * ((t * t).sum() ** 2)

    x0 = nb.tensor([1.0, -2.0], dtype=dd.float64, requires_grad=True)
    v0 = nb.tensor([0.5, 1.5], dtype=dd.float64)
    g0, hv0 = nb.hvp(q, x0, v0)
    check.that(g0.requires_grad is False and hv0.requires_grad is False, "hvp outputs must be detached")
    check.that(x0.grad is None, "hvp must not populate caller x.grad")
    _assert_close_torch(g0, torch.tensor([13.0, -8.0], dtype=torch.float64), "hvp grad_x")
    _assert_close_torch(hv0, torch.tensor([-2.0, 17.0], dtype=torch.float64), "hvp H(x) @ v")


@case("Tensor.backward(create_graph=True) defaults retain_graph=True and accumulates differentiably", public=True)
def backward_create_graph_and_retain_default(ctx):
    nb = ctx.solution

    # Default retain_graph=None with create_graph=True must retain the graph.
    x = nb.tensor([2.0, -3.0], dtype=dd.float64, requires_grad=True)
    y = (x ** 3).sum()
    y.backward(create_graph=True)
    check.that(x.grad is not None and x.grad.requires_grad is True, "x.grad must require grad")
    # Calling backward() a second time on y must succeed because retain_graph defaulted to True.
    y.backward()
    _assert_close_torch(
        x.grad,
        torch.tensor([24.0, 54.0], dtype=torch.float64),
        "x.grad after create_graph=True then second backward()",
    )

    # Explicit retain_graph=False with create_graph=True frees the graph after the first call.
    x2 = nb.tensor([2.0, -3.0], dtype=dd.float64, requires_grad=True)
    y2 = (x2 ** 3).sum()
    y2.backward(retain_graph=False, create_graph=True)
    check.raises(
        RuntimeError,
        y2.backward,
        label="second backward after explicit retain_graph=False must raise RuntimeError",
    )

    # Differentiating accumulated a.grad via a.grad.sum().backward() matches PyTorch.
    a = nb.tensor([[1.0, -2.0, 0.5], [1.5, 0.25, -1.0]], dtype=dd.float64, requires_grad=True)
    (a ** 3).sum().backward(create_graph=True)
    (a.exp()).sum().backward(create_graph=True)
    loss2 = (a.grad * nb.tensor([[2.0, 1.0, -1.0], [0.5, 3.0, -2.0]], dtype=dd.float64)).sum()
    a.grad = None
    loss2.backward()

    at = torch.tensor([[1.0, -2.0, 0.5], [1.5, 0.25, -1.0]], dtype=torch.float64, requires_grad=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        (at ** 3).sum().backward(create_graph=True)
        (at.exp()).sum().backward(create_graph=True)
    loss2t = (at.grad * torch.tensor([[2.0, 1.0, -1.0], [0.5, 3.0, -2.0]], dtype=torch.float64)).sum()
    at.grad = None
    loss2t.backward()
    _assert_close_torch(a.grad, at.grad, "double backward through accumulated a.grad")

    # Mutating a passed gradient seed in place after create_graph=False backward must not corrupt x.grad.
    x_seed = nb.tensor([2.0, -3.0], dtype=dd.float64, requires_grad=True)
    g_seed = nb.tensor([4.0, 5.0], dtype=dd.float64)
    x_seed.backward(g_seed)
    g_seed.data.fill_(999.0)
    _assert_close_torch(
        x_seed.grad,
        torch.tensor([4.0, 5.0], dtype=torch.float64),
        "leaf .grad must be cloned from seed when create_graph=False",
    )


@case("hvp matches both finite differences of the gradient and torch.autograd.functional.hvp on vectors and matrices", public=True)
def hvp_vector_matrix_and_fd(ctx):
    nb = ctx.solution

    def f_vec_nb(t):
        return (t.tanh() ** 2).sum() + 0.5 * ((t * t).sum() ** 2) + (t.exp()).sum() * 0.1

    def f_vec_pt(t):
        return (t.tanh() ** 2).sum() + 0.5 * ((t * t).sum() ** 2) + (t.exp()).sum() * 0.1

    x_v = [0.7, -1.1, 0.4]
    v_v = [0.3, 0.8, -0.5]
    x_nb = nb.tensor(x_v, dtype=dd.float64)
    v_nb = nb.tensor(v_v, dtype=dd.float64)
    g_nb, hv_nb = nb.hvp(f_vec_nb, x_nb, v_nb)

    x_pt = torch.tensor(x_v, dtype=torch.float64, requires_grad=True)
    v_pt = torch.tensor(v_v, dtype=torch.float64)
    (g_pt,) = torch.autograd.grad(f_vec_pt(x_pt), x_pt)
    _, hv_pt = torch.autograd.functional.hvp(f_vec_pt, x_pt.detach(), v_pt)
    _assert_close_torch(g_nb, g_pt, "vector hvp grad vs torch")
    _assert_close_torch(hv_nb, hv_pt, "vector hvp vs torch")

    # Central finite difference of gradient: (grad(x + eps*v) - grad(x - eps*v)) / (2*eps).
    eps = 1e-6
    xp = nb.Tensor(x_nb.data + v_nb.data * eps, requires_grad=True)
    xm = nb.Tensor(x_nb.data - v_nb.data * eps, requires_grad=True)
    (gp,) = nb.grad(f_vec_nb(xp), xp)
    (gm,) = nb.grad(f_vec_nb(xm), xm)
    hv_fd = np.asarray(((gp.data - gm.data) / (2.0 * eps)).tolist(), dtype=np.float64)
    check.allclose(
        np.asarray(hv_nb.tolist(), dtype=np.float64),
        hv_fd,
        rtol=1e-6,
        atol=1e-6,
        label="vector hvp vs finite differences of grad",
    )

    # Non-square matrix (2, 3) input.
    m_v = [[0.5, -0.8, 0.3], [1.1, -0.2, 0.6]]
    mv_v = [[-0.4, 0.9, -0.7], [0.2, -0.5, 1.3]]
    weight_v = [[0.4, -0.3], [0.7, 0.5], [-0.2, 0.8]]
    w_nb = nb.tensor(weight_v, dtype=dd.float64)
    w_pt = torch.tensor(weight_v, dtype=torch.float64)

    def f_mat_nb(t):
        h = (t @ w_nb).tanh()
        return (h * h).sum() + (t.logsumexp(dim=-1) ** 2).sum()

    def f_mat_pt(t):
        h = (t @ w_pt).tanh()
        return (h * h).sum() + (t.logsumexp(dim=-1) ** 2).sum()

    gm_nb, hvm_nb = nb.hvp(f_mat_nb, nb.tensor(m_v, dtype=dd.float64), nb.tensor(mv_v, dtype=dd.float64))
    m_pt = torch.tensor(m_v, dtype=torch.float64, requires_grad=True)
    (gm_pt,) = torch.autograd.grad(f_mat_pt(m_pt), m_pt)
    _, hvm_pt = torch.autograd.functional.hvp(f_mat_pt, m_pt.detach(), torch.tensor(mv_v, dtype=torch.float64))
    _assert_close_torch(gm_nb, gm_pt, "matrix (2, 3) hvp grad vs torch")
    _assert_close_torch(hvm_nb, hvm_pt, "matrix (2, 3) hvp vs torch")

    # Shape mismatch must raise RuntimeError.
    check.raises(
        RuntimeError,
        nb.hvp,
        f_vec_nb,
        nb.tensor([1.0, 2.0], dtype=dd.float64),
        nb.tensor([1.0, 2.0, 3.0], dtype=dd.float64),
        label="hvp shape mismatch",
    )

    # Linear / zero-Hessian functions must return zero HVP matching PyTorch (both non-grad and grad coeffs).
    c_const = nb.tensor([2.0, -3.5, 1.5], dtype=dd.float64)
    c_req = nb.tensor([2.0, -3.5, 1.5], dtype=dd.float64, requires_grad=True)
    c_pt = torch.tensor([2.0, -3.5, 1.5], dtype=torch.float64)
    for label, lin_nb in [
        ("linear non-grad coeff", lambda t: (t * c_const).sum()),
        ("linear requires_grad coeff", lambda t: (t * c_req).sum()),
    ]:
        g_lin, hv_lin = nb.hvp(lin_nb, x_nb, v_nb)
        _, hv_lin_pt = torch.autograd.functional.hvp(
            lambda t: (t * c_pt).sum(), x_pt.detach(), v_pt
        )
        check.that(
            g_lin.requires_grad is False and hv_lin.requires_grad is False,
            f"{label}: hvp outputs must be detached",
        )
        _assert_close_torch(g_lin, c_pt, f"{label} grad")
        _assert_close_torch(hv_lin, hv_lin_pt, f"{label} zero HVP")

    # Aliasing v is x (with requires_grad=True), v requiring grad, and pre-existing x.grad untouched.
    x_alias = nb.tensor([1.0, -2.0], dtype=dd.float64, requires_grad=True)
    x_alias.grad = nb.tensor([99.0, -99.0], dtype=dd.float64)
    v_req = nb.tensor([0.5, 1.5], dtype=dd.float64, requires_grad=True)

    def q_nb(t):
        return (t ** 3).sum() + 0.5 * ((t * t).sum() ** 2)

    def q_pt(t):
        return (t ** 3).sum() + 0.5 * ((t * t).sum() ** 2)

    ga_nb, hva_nb = nb.hvp(q_nb, x_alias, x_alias)
    x_alias_pt = torch.tensor([1.0, -2.0], dtype=torch.float64)
    _, hva_pt = torch.autograd.functional.hvp(q_pt, x_alias_pt, x_alias_pt)
    check.that(ga_nb.requires_grad is False and hva_nb.requires_grad is False, "aliased hvp detached")
    _assert_close_torch(hva_nb, hva_pt, "hvp(q, x, x) aliased x and v")

    gr_nb, hvr_nb = nb.hvp(q_nb, x_alias, v_req)
    _, hvr_pt = torch.autograd.functional.hvp(
        q_pt, x_alias_pt, torch.tensor([0.5, 1.5], dtype=torch.float64)
    )
    check.that(gr_nb.requires_grad is False and hvr_nb.requires_grad is False, "v_req hvp detached")
    _assert_close_torch(hvr_nb, hvr_pt, "hvp(q, x, v_requires_grad)")
    check.that(
        v_req.grad is None and v_req._grad_accumulator is None,
        "hvp must detach v as a constant (must not attach v to the backward graph or populate v.grad)",
    )
    _assert_close_torch(
        x_alias.grad,
        torch.tensor([99.0, -99.0], dtype=torch.float64),
        "pre-existing x.grad must remain untouched after hvp",
    )


@case("gradgradcheck accepts differentiable ops and rejects a custom Function with non-differentiable 1st backward", public=True)
def gradgradcheck_accept_and_reject(ctx):
    nb = ctx.solution

    # 1. Valid differentiable single-input ops pass gradgradcheck.
    x = nb.tensor([0.7, -1.1, 0.4], dtype=dd.float64, requires_grad=True)
    for name, fn in [
        ("pow+tanh", lambda t: (t ** 3 + t.tanh() ** 2).sum()),
        ("exp+log", lambda t: ((t * 0.5).exp() + (t * t + 1.0).log()).sum()),
        ("logsumexp", lambda t: (t.logsumexp(dim=-1) ** 2).sum()),
    ]:
        check.that(nb.gradgradcheck(fn, x) is True, f"gradgradcheck must pass on {name}")

    # 2. Custom Function whose 1st backward is numerically right, but detached (breaks 2nd backward!).
    class DetachedSquare(nb.Function):
        @staticmethod
        def forward(fctx, t):
            fctx.save_for_backward(t)
            return nb.Tensor(t.data * t.data)

        @staticmethod
        def backward(fctx, g):
            (t,) = fctx.saved_tensors
            return nb.Tensor(g.data * (t.data * 2.0), requires_grad=False)

    f_broken = lambda t: DetachedSquare.apply(t).sum()
    check.that(
        nb.gradcheck(f_broken, x) is True,
        "sanity: DetachedSquare must pass first-order gradcheck",
    )
    check.that(
        nb.gradgradcheck(f_broken, x, raise_exception=False) is False,
        "gradgradcheck(..., raise_exception=False) must return False on detached custom backward",
    )
    check.raises(
        AssertionError,
        lambda: nb.gradgradcheck(f_broken, x, raise_exception=True),
        label="gradgradcheck(..., raise_exception=True) must raise AssertionError on detached backward",
    )


@case("double backward through broadcast arith, pow, exp, log, matmul, tanh, sigmoid, logsumexp, relu matches PyTorch")
def double_backward_op_suite(ctx):
    nb = ctx.solution
    raw = [[1.0, -0.5, 0.7], [0.3, 1.2, -0.8]]
    bias_v = [[0.2, -0.4, 0.6]]
    w_v = [[0.5, -0.2], [0.3, 0.8], [-0.6, 0.4]]

    ops = [
        ("broadcast_arith", lambda t, b, w: ((t + b) ** 2 * (t - b)).sum(), lambda t, b, w: ((t + b) ** 2 * (t - b)).sum()),
        ("pow_exp_log", lambda t, b, w: ((t * 0.4).exp() + (t * t + 1.0).log() * (t + 2.0) ** 2).sum(), lambda t, b, w: ((t * 0.4).exp() + (t * t + 1.0).log() * (t + 2.0) ** 2).sum()),
        ("matmul", lambda t, b, w: (((t @ w) ** 2).sum() * (t @ w).sum()), lambda t, b, w: (((t @ w) ** 2).sum() * (t @ w).sum())),
        ("tanh", lambda t, b, w: (t.tanh() ** 2).sum(), lambda t, b, w: (t.tanh() ** 2).sum()),
        ("sigmoid", lambda t, b, w: (t.sigmoid() ** 2).sum(), lambda t, b, w: (t.sigmoid() ** 2).sum()),
        ("logsumexp", lambda t, b, w: (t.logsumexp(dim=-1) ** 2).sum(), lambda t, b, w: (t.logsumexp(dim=-1) ** 2).sum()),
        ("relu", lambda t, b, w: (t.relu() ** 2).sum(), lambda t, b, w: (t.relu() ** 2).sum()),
    ]
    for name, fn_nb, fn_pt in ops:
        u = nb.tensor(raw, dtype=dd.float64, requires_grad=True)
        b = nb.tensor(bias_v, dtype=dd.float64, requires_grad=True)
        w = nb.tensor(w_v, dtype=dd.float64, requires_grad=True)
        ut = torch.tensor(raw, dtype=torch.float64, requires_grad=True)
        bt = torch.tensor(bias_v, dtype=torch.float64, requires_grad=True)
        wt = torch.tensor(w_v, dtype=torch.float64, requires_grad=True)

        (g1_nb,) = nb.grad(fn_nb(u, b, w), u, create_graph=True)
        (g2_nb,) = nb.grad(g1_nb.sum(), u)
        (g1_pt,) = torch.autograd.grad(fn_pt(ut, bt, wt), ut, create_graph=True)
        (g2_pt,) = torch.autograd.grad(g1_pt.sum(), ut)
        _assert_close_torch(g2_nb, g2_pt, f"2nd deriv {name}")


@case("gradgradcheck handles multi-input (2+ requires_grad), mixed non-grad, and zero-grad inputs")
def gradgradcheck_multi_and_mixed_inputs(ctx):
    nb = ctx.solution
    x = nb.tensor([1.5, -0.7], dtype=dd.float64, requires_grad=True)
    y = nb.tensor([0.8, 1.2], dtype=dd.float64, requires_grad=True)
    c = nb.tensor([0.4, -0.9], dtype=dd.float64, requires_grad=False)

    # 1. Two requires_grad=True inputs (with cross-terms).
    def f_two(a, b):
        return ((a ** 3) * b + a * (b ** 2) + (a * b).tanh()).sum()

    check.that(nb.gradgradcheck(f_two, (x, y)) is True, "gradgradcheck must pass on 2-input function")

    # 2. Mixed (requires_grad=True, requires_grad=False) inputs.
    def f_mixed(a, const):
        return ((a ** 3) * const + (a + const).tanh() ** 2).sum()

    check.that(nb.gradgradcheck(f_mixed, (x, c)) is True, "gradgradcheck must pass on mixed inputs")

    # 3. No inputs require grad -> returns True immediately.
    check.that(
        nb.gradgradcheck(lambda a: (a ** 2).sum(), nb.tensor([1.0, 2.0], dtype=dd.float64)) is True,
        "gradgradcheck must return True when no input requires grad",
    )

    # 4. Multi-input custom Function where 1st backward is right, but 2nd backward is broken on one input.
    class HalfBrokenMul(nb.Function):
        @staticmethod
        def forward(fctx, a, b):
            fctx.save_for_backward(a, b)
            return nb.Tensor(a.data * b.data)

        @staticmethod
        def backward(fctx, g):
            a, b = fctx.saved_tensors
            # ga is differentiable; gb detaches a so d(gb)/da == 0 instead of g!
            return g * b, nb.Tensor((g.data * a.data), requires_grad=False)

    f_half_broken = lambda a, b: HalfBrokenMul.apply(a, b).sum()
    check.that(nb.gradcheck(f_half_broken, (x, y)) is True, "sanity: HalfBrokenMul passes 1st-order gradcheck")
    check.that(
        nb.gradgradcheck(f_half_broken, (x, y), raise_exception=False) is False,
        "gradgradcheck must reject multi-input custom Function with detached partial",
    )


@case("mixed partial derivatives and 3rd derivative of exp(a * b) match PyTorch 2.15")
def mixed_partials_and_third_derivative(ctx):
    nb = ctx.solution
    a_v = [[0.4, -0.3, 0.2], [0.5, -0.1, 0.6]]
    b_v = [[-0.2, 0.7, -0.5], [0.3, 0.4, -0.8]]

    a = nb.tensor(a_v, dtype=dd.float64, requires_grad=True)
    b = nb.tensor(b_v, dtype=dd.float64, requires_grad=True)
    f = (a * b).exp().sum()
    (df_da,) = nb.grad(f, a, create_graph=True)
    (d2f_dadb,) = nb.grad(df_da.sum(), b, create_graph=True)
    (d3f_dadbd_a,) = nb.grad(d2f_dadb.sum(), a)

    at = torch.tensor(a_v, dtype=torch.float64, requires_grad=True)
    bt = torch.tensor(b_v, dtype=torch.float64, requires_grad=True)
    ft = (at * bt).exp().sum()
    (dft_da,) = torch.autograd.grad(ft, at, create_graph=True)
    (d2ft_dadb,) = torch.autograd.grad(dft_da.sum(), bt, create_graph=True)
    (d3ft_dadbd_a,) = torch.autograd.grad(d2ft_dadb.sum(), at)

    _assert_close_torch(d2f_dadb, d2ft_dadb, "mixed partial d2f/dadb")
    _assert_close_torch(d3f_dadbd_a, d3ft_dadbd_a, "3rd mixed partial d3f/da db da")


@case("seeded random hvp satisfies Hessian symmetry <u, Hv> == <v, Hu> and linearity H(au + bv) == aHu + bHv")
def seeded_random_hvp_properties(ctx):
    nb = ctx.solution
    x_np = ctx.rng.normal(size=(2, 3)).astype(np.float64) * 0.5
    u_np = ctx.rng.normal(size=(2, 3)).astype(np.float64)
    v_np = ctx.rng.normal(size=(2, 3)).astype(np.float64)
    alpha, beta = 1.7, -0.6

    def smooth_nb(t):
        return (t.tanh() ** 2).sum() + 0.25 * ((t * t).sum() ** 2) + (t.exp() * 0.2).sum()

    def smooth_pt(t):
        return (t.tanh() ** 2).sum() + 0.25 * ((t * t).sum() ** 2) + (t.exp() * 0.2).sum()

    x = nb.tensor(x_np.tolist(), dtype=dd.float64)
    u = nb.tensor(u_np.tolist(), dtype=dd.float64)
    v = nb.tensor(v_np.tolist(), dtype=dd.float64)

    _, hu = nb.hvp(smooth_nb, x, u)
    _, hv = nb.hvp(smooth_nb, x, v)
    _, h_lin = nb.hvp(smooth_nb, x, nb.Tensor(u.data * alpha + v.data * beta))

    # Match PyTorch on hv.
    _, hv_pt = torch.autograd.functional.hvp(
        smooth_pt,
        torch.tensor(x_np, dtype=torch.float64),
        torch.tensor(v_np, dtype=torch.float64),
    )
    _assert_close_torch(hv, hv_pt, "random smooth hvp vs torch")

    # Symmetry: <u, Hv> == <v, Hu>.
    u_dot_hv = float(np.sum(u_np * np.asarray(hv.tolist(), dtype=np.float64)))
    v_dot_hu = float(np.sum(v_np * np.asarray(hu.tolist(), dtype=np.float64)))
    check.allclose(
        np.array([u_dot_hv]),
        np.array([v_dot_hu]),
        rtol=1e-9,
        atol=1e-9,
        label="Hessian symmetry <u, Hv> == <v, Hu>",
    )

    # Linearity: H(alpha*u + beta*v) == alpha*Hu + beta*Hv.
    expected_lin = alpha * np.asarray(hu.tolist(), dtype=np.float64) + beta * np.asarray(
        hv.tolist(), dtype=np.float64
    )
    check.allclose(
        np.asarray(h_lin.tolist(), dtype=np.float64),
        expected_lin,
        rtol=1e-9,
        atol=1e-9,
        label="Hessian linearity H(au + bv) == aHu + bHv",
    )

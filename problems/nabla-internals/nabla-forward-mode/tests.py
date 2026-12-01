"""Tests for nabla-forward-mode, a lesson of the chain `nabla`."""

import random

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


@case("verification table: polynomial, matmul, tensor pow edges, forward-over-reverse HVP, and rpow", public=True)
def verification_table(ctx):
    nb = ctx.solution

    # 1. x^2 + 3*x
    x = nb.tensor([2.0, -1.0], dtype=dd.float64)
    v = nb.tensor([1.0, 0.5], dtype=dd.float64)
    p1, t1 = nb.jvp(lambda u: u * u + 3.0 * u, x, v)
    _assert_close_torch(p1, torch.tensor([10.0, -2.0], dtype=torch.float64), "x^2+3x primal")
    _assert_close_torch(t1, torch.tensor([7.0, 0.5], dtype=torch.float64), "x^2+3x tangent")

    # 2. (a @ b).sum()
    a = nb.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=dd.float64, requires_grad=True)
    b = nb.tensor([[0.5, -1.0], [2.0, 0.3]], dtype=dd.float64, requires_grad=True)
    va = nb.tensor([[0.1, -0.2], [0.3, 0.4]], dtype=dd.float64)
    vb = nb.tensor([[-0.5, 0.2], [0.1, -0.3]], dtype=dd.float64)
    p2, t2 = nb.jvp(lambda u, w: (u @ w).sum(), (a, b), (va, vb))
    _assert_close_torch(p2, torch.tensor(11.8, dtype=torch.float64), "matmul primal")
    _assert_close_torch(t2, torch.tensor(-2.14, dtype=torch.float64), "matmul tangent")

    # 3. Constant Tensor exponent on zero and negative base (no NaN)
    x3 = nb.tensor([0.0, -2.0, 3.0], dtype=dd.float64)
    v3 = nb.tensor([1.0, 1.0, 0.5], dtype=dd.float64)
    e3 = nb.tensor([2.0, 3.0, 0.0], dtype=dd.float64)
    p3, t3 = nb.jvp(lambda u: u ** e3, x3, v3)
    _assert_close_torch(p3, torch.tensor([0.0, -8.0, 1.0], dtype=torch.float64), "tensor pow primal")
    _assert_close_torch(t3, torch.tensor([0.0, 12.0, 0.0], dtype=torch.float64), "tensor pow tangent")

    # 4. Forward-over-reverse HVP on q(t) = sum(t^3) + 0.5 * (sum(t^2))^2
    def q(t):
        return (t ** 3).sum() + 0.5 * ((t * t).sum() ** 2)

    x4 = nb.tensor([1.0, -2.0], dtype=dd.float64, requires_grad=True)
    v4 = nb.tensor([0.5, 1.5], dtype=dd.float64)
    p4, t4 = nb.jvp(q, x4, v4)
    _assert_close_torch(p4, torch.tensor(5.5, dtype=torch.float64), "q primal")
    _assert_close_torch(t4, torch.tensor(-5.5, dtype=torch.float64), "q tangent")
    (hv_for,) = nb.grad(t4, x4)
    _assert_close_torch(hv_for, torch.tensor([-2.0, 17.0], dtype=torch.float64), "forward-over-reverse HVP")

    # 5. Scalar rpow: 2.0 ** u
    x5 = nb.tensor([1.0, 3.0], dtype=dd.float64)
    v5 = nb.tensor([0.5, -0.25], dtype=dd.float64)
    p5, t5 = nb.jvp(lambda u: 2.0 ** u, x5, v5)
    p5t, t5t = torch.func.jvp(
        lambda u: 2.0 ** u,
        (torch.tensor([1.0, 3.0], dtype=torch.float64),),
        (torch.tensor([0.5, -0.25], dtype=torch.float64),),
    )
    _assert_close_torch(p5, p5t, "2**u primal")
    _assert_close_torch(t5, t5t, "2**u tangent")


@case("arithmetic, broadcasting, negation, and reflected scalar ops match torch.func.jvp", public=True)
def arithmetic_broadcasting_and_reflected(ctx):
    nb = ctx.solution

    a_vals = [[1.5, -2.0, 3.0], [0.5, 4.0, -1.5]]
    va_vals = [[0.2, -0.3, 0.4], [-0.1, 0.5, 0.6]]
    b_vals = [2.0, -3.0, 1.5]
    vb_vals = [0.7, 0.2, -0.5]
    c_vals = [1.0, 2.0, 3.0]

    a = nb.tensor(a_vals, dtype=dd.float64)
    va = nb.tensor(va_vals, dtype=dd.float64)
    b = nb.tensor(b_vals, dtype=dd.float64)
    vb = nb.tensor(vb_vals, dtype=dd.float64)
    c = nb.tensor(c_vals, dtype=dd.float64)

    at = torch.tensor(a_vals, dtype=torch.float64)
    vat = torch.tensor(va_vals, dtype=torch.float64)
    bt = torch.tensor(b_vals, dtype=torch.float64)
    vbt = torch.tensor(vb_vals, dtype=torch.float64)
    ct = torch.tensor(c_vals, dtype=torch.float64)

    def f_nb(u, w):
        return (2.0 + u) * (3.0 - w) / (u + w + 5.0) - (-u + c) + 4.0 / (w * w + 1.0)

    def f_pt(u, w):
        return (2.0 + u) * (3.0 - w) / (u + w + 5.0) - (-u + ct) + 4.0 / (w * w + 1.0)

    p, t = nb.jvp(f_nb, (a, b), (va, vb))
    pt, tt = torch.func.jvp(f_pt, (at, bt), (vat, vbt))
    _assert_close_torch(p, pt, "broadcast arithmetic primal")
    _assert_close_torch(t, tt, "broadcast arithmetic tangent")


@case("unary nonlinearities (exp, log, sqrt, tanh, sigmoid, relu including x == 0)", public=True)
def unary_nonlinearities(ctx):
    nb = ctx.solution

    pos_vals = [[0.4, 1.2, 2.5], [0.8, 3.1, 0.25]]
    v_vals = [[0.5, -0.3, 0.7], [-0.2, 0.4, 0.9]]
    x = nb.tensor(pos_vals, dtype=dd.float64)
    v = nb.tensor(v_vals, dtype=dd.float64)
    xt = torch.tensor(pos_vals, dtype=torch.float64)
    vt = torch.tensor(v_vals, dtype=torch.float64)

    for name, fn in [
        ("exp", lambda u: u.exp()),
        ("log", lambda u: u.log()),
        ("sqrt", lambda u: u.sqrt()),
        ("tanh", lambda u: u.tanh()),
        ("sigmoid", lambda u: u.sigmoid()),
    ]:
        p, t = nb.jvp(fn, x, v)
        pt, tt = torch.func.jvp(fn, (xt,), (vt,))
        _assert_close_torch(p, pt, f"{name} primal")
        _assert_close_torch(t, tt, f"{name} tangent")

    # ReLU across negative, exact zero, and positive values (tangent at 0 must be 0).
    r_vals = [-2.0, 0.0, 3.5, -0.1, 0.0, 1.2]
    vr_vals = [1.5, 2.0, -0.5, 0.3, -4.0, 0.8]
    pr, tr = nb.jvp(
        lambda u: u.relu(),
        nb.tensor(r_vals, dtype=dd.float64),
        nb.tensor(vr_vals, dtype=dd.float64),
    )
    prt, trt = torch.func.jvp(
        lambda u: u.relu(),
        (torch.tensor(r_vals, dtype=torch.float64),),
        (torch.tensor(vr_vals, dtype=torch.float64),),
    )
    _assert_close_torch(pr, prt, "relu primal")
    _assert_close_torch(tr, trt, "relu tangent (zero at x==0)")


@case("matmul, reductions (sum/mean with dim/keepdim), reshape, and transpose", public=True)
def matmul_reductions_and_shapes(ctx):
    nb = ctx.solution

    # Non-square 2D matmul (2, 3) @ (3, 4) with both dual inputs + constant Tensor weight.
    a_vals = [[1.0, -2.0, 0.5], [3.0, 0.25, -1.5]]
    b_vals = [[0.5, 1.0, -0.5, 2.0], [-1.0, 0.2, 0.8, -0.4], [1.5, -0.3, 0.6, 1.2]]
    va_vals = [[0.1, 0.2, -0.3], [-0.4, 0.5, 0.6]]
    vb_vals = [[-0.2, 0.3, 0.1, -0.5], [0.4, -0.1, 0.2, 0.3], [-0.3, 0.6, -0.2, 0.1]]
    w_vals = [[1.0, -1.0], [0.5, 2.0], [-0.5, 0.5], [1.5, -0.25]]

    a, va = nb.tensor(a_vals, dtype=dd.float64), nb.tensor(va_vals, dtype=dd.float64)
    b, vb = nb.tensor(b_vals, dtype=dd.float64), nb.tensor(vb_vals, dtype=dd.float64)
    w = nb.tensor(w_vals, dtype=dd.float64)
    at, vat = torch.tensor(a_vals, dtype=torch.float64), torch.tensor(va_vals, dtype=torch.float64)
    bt, vbt = torch.tensor(b_vals, dtype=torch.float64), torch.tensor(vb_vals, dtype=torch.float64)
    wt = torch.tensor(w_vals, dtype=torch.float64)

    p, t = nb.jvp(lambda u, z: (u @ z) @ w, (a, b), (va, vb))
    pt, tt = torch.func.jvp(lambda u, z: (u @ z) @ wt, (at, bt), (vat, vbt))
    _assert_close_torch(p, pt, "matmul primal")
    _assert_close_torch(t, tt, "matmul tangent")

    # Reductions and shape ops on (2, 3) tensor.
    for desc, fn in [
        ("sum()", lambda u: u.sum()),
        ("sum(dim=0)", lambda u: u.sum(dim=0)),
        ("sum(dim=1, keepdim=True)", lambda u: u.sum(dim=1, keepdim=True)),
        ("mean()", lambda u: u.mean()),
        ("mean(dim=1)", lambda u: u.mean(dim=1)),
        ("mean(dim=(0, 1), keepdim=True)", lambda u: u.mean(dim=(0, 1), keepdim=True)),
        ("reshape(3, 2)", lambda u: u.reshape(3, 2)),
        ("reshape((3, 2))", lambda u: u.reshape((3, 2))),
        ("transpose(0, 1)", lambda u: u.transpose(0, 1)),
        ("transpose(-2, -1)", lambda u: u.transpose(-2, -1)),
    ]:
        p, t = nb.jvp(fn, a, va)
        pt, tt = torch.func.jvp(fn, (at,), (vat,))
        _assert_close_torch(p, pt, f"{desc} primal")
        _assert_close_torch(t, tt, f"{desc} tangent")


@case("pow handles scalar 0/1/float, constant Tensor with 0 and negative bases, and DualTensor exponent")
def pow_all_variants(ctx):
    nb = ctx.solution

    # Scalar exponents: 0, 1, 2, 3, -1.5.
    x_pos = nb.tensor([1.5, 2.5, 0.5], dtype=dd.float64)
    v_pos = nb.tensor([0.3, -0.4, 0.7], dtype=dd.float64)
    xt_pos = torch.tensor([1.5, 2.5, 0.5], dtype=torch.float64)
    vt_pos = torch.tensor([0.3, -0.4, 0.7], dtype=torch.float64)

    for exp_c in (0, 1, 2, 3, -1.5):
        p, t = nb.jvp(lambda u, c=exp_c: u ** c, x_pos, v_pos)
        pt, tt = torch.func.jvp(lambda u, c=exp_c: u ** c, (xt_pos,), (vt_pos,))
        _assert_close_torch(p, pt, f"scalar pow {exp_c} primal")
        _assert_close_torch(t, tt, f"scalar pow {exp_c} tangent")

    # Scalar exponent 0 and 1 on zero and negative base.
    x_edge = nb.tensor([0.0, -2.0, 3.0], dtype=dd.float64)
    v_edge = nb.tensor([1.0, -0.5, 2.0], dtype=dd.float64)
    xt_edge = torch.tensor([0.0, -2.0, 3.0], dtype=torch.float64)
    vt_edge = torch.tensor([1.0, -0.5, 2.0], dtype=torch.float64)
    for exp_c in (0, 1, 2, 3):
        p, t = nb.jvp(lambda u, c=exp_c: u ** c, x_edge, v_edge)
        pt, tt = torch.func.jvp(lambda u, c=exp_c: u ** c, (xt_edge,), (vt_edge,))
        _assert_close_torch(p, pt, f"edge scalar pow {exp_c} primal")
        _assert_close_torch(t, tt, f"edge scalar pow {exp_c} tangent")

    # Constant Tensor exponent with 0, negative base, and 0 exponent.
    e_const = nb.tensor([0.0, 2.0, 3.0], dtype=dd.float64)
    et_const = torch.tensor([0.0, 2.0, 3.0], dtype=torch.float64)
    p, t = nb.jvp(lambda u: u ** e_const, x_edge, v_edge)
    pt, tt = torch.func.jvp(lambda u: u ** et_const, (xt_edge,), (vt_edge,))
    _assert_close_torch(p, pt, "constant tensor pow edge primal")
    _assert_close_torch(t, tt, "constant tensor pow edge tangent")

    # DualTensor ** DualTensor on positive bases with broadcasting.
    e_dual = nb.tensor([1.2, 2.5, 0.7], dtype=dd.float64)
    ve_dual = nb.tensor([-0.2, 0.5, 0.3], dtype=dd.float64)
    et_dual = torch.tensor([1.2, 2.5, 0.7], dtype=torch.float64)
    vet_dual = torch.tensor([-0.2, 0.5, 0.3], dtype=torch.float64)
    p, t = nb.jvp(lambda u, e: u ** e, (x_pos, e_dual), (v_pos, ve_dual))
    pt, tt = torch.func.jvp(lambda u, e: u ** e, (xt_pos, et_dual), (vt_pos, vet_dual))
    _assert_close_torch(p, pt, "DualTensor ** DualTensor primal")
    _assert_close_torch(t, tt, "DualTensor ** DualTensor tangent")


@case("multi-input and multi-output jvp matches torch.func.jvp and reverse grad dot v")
def multi_input_and_multi_output_jvp(ctx):
    nb = ctx.solution

    x_vals = [0.7, -1.2, 0.4]
    y_vals = [1.5, 0.8, -0.6]
    vx_vals = [0.3, -0.5, 0.2]
    vy_vals = [-0.4, 0.6, 0.1]

    x, y = nb.tensor(x_vals, dtype=dd.float64, requires_grad=True), nb.tensor(y_vals, dtype=dd.float64, requires_grad=True)
    vx, vy = nb.tensor(vx_vals, dtype=dd.float64), nb.tensor(vy_vals, dtype=dd.float64)
    xt, yt = torch.tensor(x_vals, dtype=torch.float64), torch.tensor(y_vals, dtype=torch.float64)
    vxt, vyt = torch.tensor(vx_vals, dtype=torch.float64), torch.tensor(vy_vals, dtype=torch.float64)

    def multi_out(u, w):
        return (u * w + u.tanh(), (u - w).sigmoid().sum())

    (p0, p1), (t0, t1) = nb.jvp(multi_out, (x, y), (vx, vy))
    (p0t, p1t), (t0t, t1t) = torch.func.jvp(multi_out, (xt, yt), (vxt, vyt))
    _assert_close_torch(p0, p0t, "multi-output[0] primal")
    _assert_close_torch(t0, t0t, "multi-output[0] tangent")
    _assert_close_torch(p1, p1t, "multi-output[1] primal")
    _assert_close_torch(t1, t1t, "multi-output[1] tangent")

    # Cross-check scalar output[1] against reverse-mode grad dot v.
    gx, gy = nb.grad(multi_out(x, y)[1], (x, y))
    dot = (gx * vx).sum() + (gy * vy).sum()
    _assert_close_torch(t1, torch.tensor(dot.item(), dtype=torch.float64), "tangent == grad . v")

    # Python list primals and tangents must work just like tuples.
    (lp0, lp1), (lt0, lt1) = nb.jvp(multi_out, [x, y], [vx, vy])
    _assert_close_torch(lp0, p0t, "list multi-output[0] primal")
    _assert_close_torch(lt0, t0t, "list multi-output[0] tangent")
    _assert_close_torch(lp1, p1t, "list multi-output[1] primal")
    _assert_close_torch(lt1, t1t, "list multi-output[1] tangent")


@case("forward-over-reverse HVP matches reverse-over-reverse hvp and PyTorch 2.15 across all ops")
def forward_over_reverse_hvp(ctx):
    nb = ctx.solution

    def f(u):
        a = u.reshape(2, 3)
        b = a.transpose(0, 1)
        m = a @ b
        h = (a.tanh() * 2.0 + (a * 0.3).exp() + a.sigmoid()) / (a * a + 1.0)
        return h.sum() + (m * m).mean() + ((a * a + 0.5).sqrt()).sum() + (a * a + 1.0).log().sum()

    x_vals = [0.6, -0.8, 1.1, -0.3, 0.9, 0.2]
    v_vals = [0.5, -0.4, 0.2, 1.0, 0.3, -0.7]

    x = nb.tensor(x_vals, dtype=dd.float64, requires_grad=True)
    v = nb.tensor(v_vals, dtype=dd.float64)
    _, tangent = nb.jvp(f, x, v)
    check.that(
        tangent.requires_grad is True and tangent.grad_fn is not None,
        "tangent from jvp on requires_grad=True input must carry a live reverse graph",
    )
    (hv_for,) = nb.grad(tangent, x)
    _, hv_ror = nb.hvp(f, x, v)

    xt = torch.tensor(x_vals, dtype=torch.float64, requires_grad=True)
    vt = torch.tensor(v_vals, dtype=torch.float64)
    _, hv_pt = torch.autograd.functional.hvp(f, xt, vt)

    _assert_close_torch(hv_for, hv_pt, "forward-over-reverse HVP vs PyTorch")
    _assert_close_torch(
        hv_for, torch.tensor(hv_ror.tolist(), dtype=torch.float64), "forward-over-reverse vs reverse-over-reverse"
    )

    # Also check forward-over-reverse through relu on non-zero entries.
    xr = nb.tensor([-1.5, 2.0, 0.8], dtype=dd.float64, requires_grad=True)
    vr = nb.tensor([0.5, -1.0, 0.25], dtype=dd.float64)
    _, tang_r = nb.jvp(lambda u: (u * u * u).relu().sum(), xr, vr)
    (hv_r,) = nb.grad(tang_r, xr)
    _assert_close_torch(
        hv_r, torch.tensor([0.0, -12.0, 1.2], dtype=torch.float64), "forward-over-reverse HVP through relu"
    )

    # Also check forward-over-reverse through __neg__, __sub__, and __pow__ with constant Tensor exponent.
    xs_vals = [1.2, -0.7, 1.5]
    vs_vals = [0.4, -0.6, 0.8]
    c_vals = [0.3, -0.5, 0.7]
    exp_vals = [2.5, 3.0, 2.0]
    c_nb = nb.tensor(c_vals, dtype=dd.float64)
    c_pt = torch.tensor(c_vals, dtype=torch.float64)
    exp_nb = nb.tensor(exp_vals, dtype=dd.float64)
    exp_pt = torch.tensor(exp_vals, dtype=torch.float64)

    for label, fn_nb, fn_pt in [
        ("neg", lambda u: (-(u * u * u)).sum(), lambda u: (-(u * u * u)).sum()),
        ("sub", lambda u: ((u * u * u) - c_nb).sum(), lambda u: ((u * u * u) - c_pt).sum()),
        ("pow_const_tensor", lambda u: ((u * u + 1.0) ** exp_nb).sum(), lambda u: ((u * u + 1.0) ** exp_pt).sum()),
    ]:
        xs = nb.tensor(xs_vals, dtype=dd.float64, requires_grad=True)
        vs = nb.tensor(vs_vals, dtype=dd.float64)
        _, t_op = nb.jvp(fn_nb, xs, vs)
        check.that(
            t_op.requires_grad is True and t_op.grad_fn is not None,
            f"tangent for {label} must preserve reverse graph",
        )
        (hv_op,) = nb.grad(t_op, xs)
        xst = torch.tensor(xs_vals, dtype=torch.float64, requires_grad=True)
        vst = torch.tensor(vs_vals, dtype=torch.float64)
        _, hv_op_pt = torch.autograd.functional.hvp(fn_pt, xst, vst)
        _assert_close_torch(hv_op, hv_op_pt, f"forward-over-reverse HVP through {label}")


@case("validation errors for DualTensor construction and jvp arguments")
def validation_errors(ctx):
    nb = ctx.solution

    t2 = nb.tensor([1.0, 2.0], dtype=dd.float64)
    t3 = nb.tensor([1.0, 2.0, 3.0], dtype=dd.float64)

    check.raises(TypeError, nb.DualTensor, [1.0, 2.0], t2, label="DualTensor non-Tensor primal")
    check.raises(TypeError, nb.DualTensor, t2, [1.0, 2.0], label="DualTensor non-Tensor tangent")
    check.raises(RuntimeError, nb.DualTensor, t2, t3, label="DualTensor shape mismatch")

    check.raises(
        ValueError,
        nb.jvp,
        lambda *args: args[0],
        (t2, t2),
        (t2,),
        label="jvp mismatched tuple lengths",
    )
    check.raises(
        TypeError,
        nb.jvp,
        lambda u: nb.tensor([1.0], dtype=dd.float64),
        t2,
        t2,
        label="jvp func returning plain Tensor",
    )
    check.raises(
        TypeError,
        nb.jvp,
        lambda u: 42,
        t2,
        t2,
        label="jvp func returning int",
    )
    check.raises(
        TypeError,
        nb.jvp,
        lambda u: (u, 42),
        t2,
        t2,
        label="jvp func returning tuple containing non-DualTensor",
    )


@case("seeded random compositions match torch.func.jvp and reverse grad dot v")
def random_compositions_vs_torch(ctx):
    nb = ctx.solution
    rng = random.Random(ctx.seed)

    for trial in range(5):
        x_vals = [[rng.uniform(-1.2, 1.2) for _ in range(3)] for _ in range(2)]
        v_vals = [[rng.uniform(-1.0, 1.0) for _ in range(3)] for _ in range(2)]
        y_vals = [[rng.uniform(0.5, 2.0) for _ in range(3)] for _ in range(2)]
        vy_vals = [[rng.uniform(-1.0, 1.0) for _ in range(3)] for _ in range(2)]

        def comp(u, w):
            return ((u.tanh() * w + (u * 0.25).exp()) / (w * w + 1.0) + w.log() * u.sigmoid()).mean()

        x = nb.tensor(x_vals, dtype=dd.float64, requires_grad=True)
        y = nb.tensor(y_vals, dtype=dd.float64, requires_grad=True)
        vx = nb.tensor(v_vals, dtype=dd.float64)
        vy = nb.tensor(vy_vals, dtype=dd.float64)
        p, t = nb.jvp(comp, (x, y), (vx, vy))

        xt = torch.tensor(x_vals, dtype=torch.float64)
        yt = torch.tensor(y_vals, dtype=torch.float64)
        vxt = torch.tensor(v_vals, dtype=torch.float64)
        vyt = torch.tensor(vy_vals, dtype=torch.float64)
        pt, tt = torch.func.jvp(comp, (xt, yt), (vxt, vyt))

        _assert_close_torch(p, pt, f"trial {trial} primal")
        _assert_close_torch(t, tt, f"trial {trial} tangent")

        gx, gy = nb.grad(comp(x, y), (x, y))
        expected_dot = (gx * vx).sum() + (gy * vy).sum()
        _assert_close_torch(
            t, torch.tensor(expected_dot.item(), dtype=torch.float64), f"trial {trial} tangent == grad . v"
        )

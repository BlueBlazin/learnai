"""Tests for nabla-nonlinear-losses, a lesson of the chain `nabla`."""

import random

import numpy as np
import torch
import torch.nn.functional as F

import dyad as dd
from learnai.judge import case, check


def _assert_tensor_close(got, expected_torch, label, *, rtol=1e-9, atol=1e-9):
    """Compare a nabla.Tensor against a torch.Tensor on shape and values."""
    check.that(got is not None, f"{label}: expected Tensor, got None")
    check.equal(got.shape, tuple(expected_torch.shape), label=f"{label} shape")
    got_arr = np.asarray(got.tolist(), dtype=np.float64)
    exp_arr = expected_torch.detach().cpu().numpy().astype(np.float64)
    check.finite(got_arr, label=label)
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
    check.finite(got_arr, label=label)
    check.allclose(got_arr, exp_arr, rtol=rtol, atol=atol, label=label)


def _rand_nested(rng, shape, lo=-1.8, hi=1.8):
    if not shape:
        return round(rng.uniform(lo, hi), 4)
    return [_rand_nested(rng, shape[1:], lo, hi) for _ in range(shape[0])]


@case("worked example: activations, extreme sigmoid, logsumexp, log_softmax, and cross_entropy", public=True)
def worked_example(ctx):
    nb = ctx.solution

    # 1. tanh on [-1.0, 0.0, 2.0] (catches tanh_uses_x_instead_of_y)
    raw = [-1.0, 0.0, 2.0]
    x1 = nb.tensor(raw, dtype=dd.float64, requires_grad=True)
    x1t = torch.tensor(raw, dtype=torch.float64, requires_grad=True)
    yt = nb.tanh(x1)
    ytt = torch.tanh(x1t)
    check.that(isinstance(yt.grad_fn, nb.TanhBackward), "tanh must attach TanhBackward")
    _assert_tensor_close(yt, ytt, "worked tanh forward")
    yt.sum().backward()
    ytt.sum().backward()
    _assert_grad_close(x1.grad, x1t.grad, "worked tanh grad")

    # 2. sigmoid on [-1.0, 0.0, 2.0] (catches sigmoid_uses_tanh_deriv)
    x2 = nb.tensor(raw, dtype=dd.float64, requires_grad=True)
    x2t = torch.tensor(raw, dtype=torch.float64, requires_grad=True)
    ys = nb.sigmoid(x2)
    yst = torch.sigmoid(x2t)
    check.that(isinstance(ys.grad_fn, nb.SigmoidBackward), "sigmoid must attach SigmoidBackward")
    _assert_tensor_close(ys, yst, "worked sigmoid forward")
    ys.sum().backward()
    yst.sum().backward()
    _assert_grad_close(x2.grad, x2t.grad, "worked sigmoid grad")

    # 3. extreme sigmoid on [-1000.0, 0.0, 1000.0] (catches sigmoid_naive_overflow)
    ext = [-1000.0, 0.0, 1000.0]
    xe = nb.tensor(ext, dtype=dd.float64, requires_grad=True)
    xet = torch.tensor(ext, dtype=torch.float64, requires_grad=True)
    yse = nb.sigmoid(xe)
    yset = torch.sigmoid(xet)
    _assert_tensor_close(yse, yset, "worked extreme sigmoid forward")
    yse.sum().backward()
    yset.sum().backward()
    _assert_grad_close(xe.grad, xet.grad, "worked extreme sigmoid grad")

    # 4. extreme logsumexp with non-unit seed [1.0, 2.0] (catches logsumexp_forgets_expand)
    big_raw = [[1000.0, 999.0, 1001.0], [-1000.0, -999.0, -1001.0]]
    xl = nb.tensor(big_raw, dtype=dd.float64, requires_grad=True)
    xlt = torch.tensor(big_raw, dtype=torch.float64, requires_grad=True)
    lse = nb.logsumexp(xl, dim=1)
    lset = torch.logsumexp(xlt, dim=1)
    check.that(isinstance(lse.grad_fn, nb.LogSumExpBackward), "logsumexp must attach LogSumExpBackward")
    _assert_tensor_close(lse, lset, "worked extreme logsumexp forward")
    lse.backward(nb.tensor([1.0, 2.0], dtype=dd.float64))
    lset.backward(torch.tensor([1.0, 2.0], dtype=torch.float64))
    _assert_grad_close(xl.grad, xlt.grad, "worked extreme logsumexp grad")

    # 5. extreme log_softmax with seed [0, 0, -1] (catches log_softmax_drops_second_term)
    xm = nb.tensor([big_raw[0]], dtype=dd.float64, requires_grad=True)
    xmt = torch.tensor([big_raw[0]], dtype=torch.float64, requires_grad=True)
    lsm = nb.log_softmax(xm, dim=1)
    lsmt = F.log_softmax(xmt, dim=1)
    check.that(isinstance(lsm.grad_fn, nb.LogSoftmaxBackward), "log_softmax must attach LogSoftmaxBackward")
    _assert_tensor_close(lsm, lsmt, "worked extreme log_softmax forward")
    lsm.backward(nb.tensor([[0.0, 0.0, -1.0]], dtype=dd.float64))
    lsmt.backward(torch.tensor([[0.0, 0.0, -1.0]], dtype=torch.float64))
    _assert_grad_close(xm.grad, xmt.grad, "worked extreme log_softmax grad")

    # 6. extreme cross_entropy with non-unit upstream seed 2.0
    # (catches cross_entropy_forgets_mean_div and cross_entropy_ignores_upstream_grad)
    xc = nb.tensor(big_raw, dtype=dd.float64, requires_grad=True)
    xct = torch.tensor(big_raw, dtype=torch.float64, requires_grad=True)
    tgt = nb.tensor([2, 1], dtype=dd.int64)
    tgtt = torch.tensor([2, 1], dtype=torch.long)
    loss = nb.cross_entropy(xc, tgt)
    losst = F.cross_entropy(xct, tgtt)
    check.that(isinstance(loss.grad_fn, nb.CrossEntropyBackward), "cross_entropy must attach CrossEntropyBackward")
    _assert_tensor_close(loss, losst, "worked extreme cross_entropy forward")
    loss.backward(nb.tensor(2.0, dtype=dd.float64))
    losst.backward(torch.tensor(2.0, dtype=torch.float64))
    _assert_grad_close(xc.grad, xct.grad, "worked extreme cross_entropy grad")


@case("logsumexp (int, negative, tuple dims; keepdim False/True) and log_softmax/softmax across axes", public=True)
def logsumexp_and_log_softmax_axes(ctx):
    nb = ctx.solution
    rng = random.Random(130)
    raw = _rand_nested(rng, (2, 3, 4))

    for dim in (0, 1, -1, (0, 2)):
        for keepdim in (False, True):
            x = nb.tensor(raw, dtype=dd.float64, requires_grad=True)
            xt = torch.tensor(raw, dtype=torch.float64, requires_grad=True)
            y = x.logsumexp(dim=dim, keepdim=keepdim)
            yt = xt.logsumexp(dim=dim, keepdim=keepdim)
            _assert_tensor_close(y, yt, f"logsumexp(dim={dim}, keepdim={keepdim}) forward")
            seed = _rand_nested(rng, y.shape)
            y.backward(nb.tensor(seed, dtype=dd.float64))
            yt.backward(torch.tensor(seed, dtype=torch.float64))
            _assert_grad_close(x.grad, xt.grad, f"logsumexp(dim={dim}, keepdim={keepdim}) grad")

    for dim in (0, 1, -1):
        x = nb.tensor(raw, dtype=dd.float64, requires_grad=True)
        xt = torch.tensor(raw, dtype=torch.float64, requires_grad=True)
        y = x.log_softmax(dim=dim)
        yt = xt.log_softmax(dim=dim)
        _assert_tensor_close(y, yt, f"log_softmax(dim={dim}) forward")
        seed = _rand_nested(rng, y.shape)
        y.backward(nb.tensor(seed, dtype=dd.float64))
        yt.backward(torch.tensor(seed, dtype=torch.float64))
        _assert_grad_close(x.grad, xt.grad, f"log_softmax(dim={dim}) grad")

    # 0-D log_softmax (dim=0 and dim=-1) matching PyTorch 2.15
    for dim in (0, -1):
        x0 = nb.tensor(2.5, dtype=dd.float64, requires_grad=True)
        x0t = torch.tensor(2.5, dtype=torch.float64, requires_grad=True)
        y0 = nb.log_softmax(x0, dim=dim)
        y0t = F.log_softmax(x0t, dim=dim)
        _assert_tensor_close(y0, y0t, f"0-D log_softmax(dim={dim}) forward")
        y0.backward(nb.tensor(1.5, dtype=dd.float64))
        y0t.backward(torch.tensor(1.5, dtype=torch.float64))
        _assert_grad_close(x0.grad, x0t.grad, f"0-D log_softmax(dim={dim}) grad")

    # Given softmax wrapper and gradcheck
    xg = nb.tensor(_rand_nested(rng, (2, 3)), dtype=dd.float64, requires_grad=True)
    xgt = torch.tensor(xg.tolist(), dtype=torch.float64, requires_grad=True)
    sm = nb.softmax(xg, dim=-1)
    smt = F.softmax(xgt, dim=-1)
    _assert_tensor_close(sm, smt, "softmax forward")
    seed_sm = _rand_nested(rng, (2, 3))
    sm.backward(nb.tensor(seed_sm, dtype=dd.float64))
    smt.backward(torch.tensor(seed_sm, dtype=torch.float64))
    _assert_grad_close(xg.grad, xgt.grad, "softmax grad")
    check.that(nb.gradcheck(lambda t: nb.logsumexp(t, dim=1), xg) is True, "gradcheck failed on logsumexp")
    check.that(nb.gradcheck(lambda t: nb.log_softmax(t, dim=1), xg) is True, "gradcheck failed on log_softmax")
    check.that(nb.gradcheck(lambda t: nb.softmax(t, dim=1), xg) is True, "gradcheck failed on softmax")


@case("cross_entropy on 1-D, 2-D, and 3-D logits, scaled upstream grad, dd.Tensor targets, and validation", public=True)
def cross_entropy_shapes_and_validation(ctx):
    nb = ctx.solution
    rng = random.Random(260)

    # 1-D (V,) with 0-d target, 2-D (B, V) with dd.Tensor targets, 3-D (B, T, V) with (B, T) targets.
    configs = [
        ("1D (5,)", (5,), 3, False),
        ("2D (3, 5) dd.Tensor target", (3, 5), [1, 4, 0], True),
        ("3D (2, 3, 5)", (2, 3, 5), [[0, 4, 2], [3, 1, 0]], False),
    ]
    for label, shape, tgt_raw, raw_dd in configs:
        raw = _rand_nested(rng, shape)
        z = nb.tensor(raw, dtype=dd.float64, requires_grad=True)
        zt = torch.tensor(raw, dtype=torch.float64, requires_grad=True)
        tgt = dd.tensor(tgt_raw, dtype=dd.int64) if raw_dd else nb.tensor(tgt_raw, dtype=dd.int64)
        tgtt = torch.tensor(tgt_raw, dtype=torch.long)

        loss = nb.cross_entropy(z, tgt)
        V = shape[-1]
        losst = F.cross_entropy(zt.reshape(-1, V), tgtt.reshape(-1))
        _assert_tensor_close(loss, losst, f"cross_entropy {label} forward")
        (loss * 2.5).backward()
        (losst * 2.5).backward()
        _assert_grad_close(z.grad, zt.grad, f"cross_entropy {label} scaled grad")
        check.that(
            nb.gradcheck(lambda t, tg=tgt: nb.cross_entropy(t, tg), z) is True,
            f"gradcheck failed on cross_entropy {label}",
        )

    # Validation errors
    check.raises(ValueError, nb.cross_entropy, nb.tensor(1.0), nb.tensor(0, dtype=dd.int64), label="0-d logits")
    check.raises(
        ValueError,
        nb.cross_entropy,
        nb.zeros((2, 0), dtype=dd.float64),
        nb.tensor([0, 0], dtype=dd.int64),
        label="empty vocab axis",
    )
    check.raises(
        ValueError,
        nb.cross_entropy,
        nb.zeros((2, 3), dtype=dd.float64),
        nb.tensor([0.0, 1.0], dtype=dd.float64),
        label="float targets",
    )
    check.raises(
        ValueError,
        nb.cross_entropy,
        nb.zeros((2, 3), dtype=dd.float64),
        nb.tensor([0, 1, 2], dtype=dd.int64),
        label="mismatched target shape",
    )
    check.raises(
        ValueError,
        nb.cross_entropy,
        nb.zeros((0, 3), dtype=dd.float64),
        nb.zeros((0,), dtype=dd.int64),
        label="empty targets",
    )


@case("all five backward nodes remain differentiable under _grad_enabled=True", public=True)
def backward_nodes_differentiable(ctx):
    nb = ctx.solution
    x = nb.tensor([[0.4, -0.8, 1.3], [-1.1, 0.6, 0.2]], dtype=dd.float64, requires_grad=True)
    tgt = nb.tensor([2, 0], dtype=dd.int64)

    y_tanh = nb.tanh(x)
    y_sig = nb.sigmoid(x)
    y_lse = nb.logsumexp(x, dim=1, keepdim=False)
    y_lsm = nb.log_softmax(x, dim=1)
    y_ce = nb.cross_entropy(x, tgt)

    prev = nb._grad_enabled
    nb._grad_enabled = True
    try:
        g23 = nb.ones((2, 3), dtype=dd.float64, requires_grad=True)
        g2 = nb.ones((2,), dtype=dd.float64, requires_grad=True)
        g0 = nb.tensor(1.5, dtype=dd.float64, requires_grad=True)
        g23_no = nb.ones((2, 3), dtype=dd.float64, requires_grad=False)
        g2_no = nb.ones((2,), dtype=dd.float64, requires_grad=False)
        g0_no = nb.tensor(1.5, dtype=dd.float64, requires_grad=False)

        # Catches tanh_raw_data_math, cross_entropy_raw_data_math, and detached saved_tensors
        for name, node, g_req, g_no in [
            ("TanhBackward", y_tanh.grad_fn, g23, g23_no),
            ("SigmoidBackward", y_sig.grad_fn, g23, g23_no),
            ("LogSumExpBackward", y_lse.grad_fn, g2, g2_no),
            ("LogSoftmaxBackward", y_lsm.grad_fn, g23, g23_no),
            ("CrossEntropyBackward", y_ce.grad_fn, g0, g0_no),
        ]:
            (out_g,) = node.apply(g_req)
            check.equal(out_g.shape, x.shape, label=f"{name}.apply shape")
            check.that(
                out_g.requires_grad and out_g.grad_fn is not None,
                f"{name}.apply must use differentiable nabla ops so output requires_grad=True when _grad_enabled=True",
            )
            (out_g_no,) = node.apply(g_no)
            check.equal(out_g_no.shape, x.shape, label=f"{name}.apply(g_no) shape")
            check.that(
                out_g_no.requires_grad and out_g_no.grad_fn is not None,
                f"{name}.apply must not detach saved tensors: output must stay differentiable even when grad.requires_grad=False",
            )
    finally:
        nb._grad_enabled = prev


@case("non-grad inputs and _grad_enabled=False produce non-differentiable outputs")
def non_grad_inputs_and_grad_disabled(ctx):
    nb = ctx.solution
    x_ng = nb.tensor([[0.5, -0.5, 1.0], [-0.2, 0.8, -1.2]], dtype=dd.float64, requires_grad=False)
    tgt = nb.tensor([1, 2], dtype=dd.int64)

    for name, out in [
        ("tanh", nb.tanh(x_ng)),
        ("sigmoid", nb.sigmoid(x_ng)),
        ("logsumexp", nb.logsumexp(x_ng, dim=1)),
        ("log_softmax", nb.log_softmax(x_ng, dim=1)),
        ("softmax", nb.softmax(x_ng, dim=1)),
        ("cross_entropy", nb.cross_entropy(x_ng, tgt)),
    ]:
        check.that(
            out.requires_grad is False and out.grad_fn is None,
            f"{name} on non-grad input must return requires_grad=False and grad_fn=None",
        )

    x_g = nb.tensor([[0.5, -0.5, 1.0], [-0.2, 0.8, -1.2]], dtype=dd.float64, requires_grad=True)
    prev = nb._grad_enabled
    nb._grad_enabled = False
    try:
        for name, out in [
            ("tanh", nb.tanh(x_g)),
            ("sigmoid", nb.sigmoid(x_g)),
            ("logsumexp", nb.logsumexp(x_g, dim=1)),
            ("log_softmax", nb.log_softmax(x_g, dim=1)),
            ("cross_entropy", nb.cross_entropy(x_g, tgt)),
        ]:
            check.that(
                out.requires_grad is False and out.grad_fn is None,
                f"{name} with _grad_enabled=False must return requires_grad=False and grad_fn=None",
            )
    finally:
        nb._grad_enabled = prev


@case("extreme logit separation (1000 vs 0) and float32 accuracy match PyTorch 2.15")
def extreme_stability_and_float32(ctx):
    nb = ctx.solution

    # Sharp logit separation: softmax underflows small entries to 0.0, so log(softmax(x)) fails,
    # whereas fused log_softmax and cross_entropy remain exact and finite.
    sharp = [[1000.0, 0.0, 0.0], [-1000.0, 0.0, 1000.0]]
    xs = nb.tensor(sharp, dtype=dd.float64, requires_grad=True)
    xst = torch.tensor(sharp, dtype=torch.float64, requires_grad=True)
    lsm = nb.log_softmax(xs, dim=1)
    lsmt = F.log_softmax(xst, dim=1)
    _assert_tensor_close(lsm, lsmt, "sharp log_softmax forward")
    lsm.backward(nb.tensor([[0.2, -0.5, 0.3], [-1.0, 0.5, 0.5]], dtype=dd.float64))
    lsmt.backward(torch.tensor([[0.2, -0.5, 0.3], [-1.0, 0.5, 0.5]], dtype=torch.float64))
    _assert_grad_close(xs.grad, xst.grad, "sharp log_softmax grad")

    xc = nb.tensor(sharp, dtype=dd.float64, requires_grad=True)
    xct = torch.tensor(sharp, dtype=torch.float64, requires_grad=True)
    tgt = nb.tensor([1, 0], dtype=dd.int64)
    tgtt = torch.tensor([1, 0], dtype=torch.long)
    loss = nb.cross_entropy(xc, tgt)
    losst = F.cross_entropy(xct, tgtt)
    _assert_tensor_close(loss, losst, "sharp cross_entropy forward")
    loss.backward()
    losst.backward()
    _assert_grad_close(xc.grad, xct.grad, "sharp cross_entropy grad")

    # Float32 precision check across all five ops.
    rng = random.Random(390)
    raw32 = _rand_nested(rng, (2, 3, 4))
    f32 = nb.tensor(raw32, dtype=dd.float32, requires_grad=True)
    f32t = torch.tensor(raw32, dtype=torch.float32, requires_grad=True)
    tgt32 = nb.tensor([[0, 2, 3], [1, 0, 2]], dtype=dd.int64)
    tgt32t = torch.tensor([[0, 2, 3], [1, 0, 2]], dtype=torch.long)

    out = (
        f32.tanh().sum()
        + f32.sigmoid().sum()
        + f32.logsumexp(dim=-1).sum()
        + (f32.log_softmax(dim=-1) * 0.5).sum()
        + nb.cross_entropy(f32, tgt32)
    )
    out_t = (
        f32t.tanh().sum()
        + f32t.sigmoid().sum()
        + f32t.logsumexp(dim=-1).sum()
        + (f32t.log_softmax(dim=-1) * 0.5).sum()
        + F.cross_entropy(f32t.reshape(-1, 4), tgt32t.reshape(-1))
    )
    _assert_tensor_close(out, out_t, "float32 combined forward", rtol=1e-5, atol=1e-6)
    out.backward()
    out_t.backward()
    _assert_grad_close(f32.grad, f32t.grad, "float32 combined grad", rtol=1e-5, atol=1e-6)


@case("seeded random compositions pass PyTorch 2.15 float64 and gradcheck")
def seeded_random_nonlinear_property(ctx):
    nb = ctx.solution
    rng = random.Random(ctx.seed)
    raw = _rand_nested(rng, (2, 3, 4))
    tgt_raw = [[rng.randrange(4) for _ in range(3)] for _ in range(2)]
    x = nb.tensor(raw, dtype=dd.float64, requires_grad=True)
    xt = torch.tensor(raw, dtype=torch.float64, requires_grad=True)
    tgt = nb.tensor(tgt_raw, dtype=dd.int64)
    tgtt = torch.tensor(tgt_raw, dtype=torch.long)

    def fn_n(u):
        h = u.tanh() + u.sigmoid()
        return h.logsumexp(dim=1).sum() * 0.3 + (h.log_softmax(dim=-1) * 0.2).sum() + nb.cross_entropy(h, tgt)

    def fn_t(u):
        h = u.tanh() + u.sigmoid()
        return (
            h.logsumexp(dim=1).sum() * 0.3
            + (h.log_softmax(dim=-1) * 0.2).sum()
            + F.cross_entropy(h.reshape(-1, 4), tgtt.reshape(-1))
        )

    out = fn_n(x)
    out_t = fn_t(xt)
    _assert_tensor_close(out, out_t, "random composition forward")
    out.backward()
    out_t.backward()
    _assert_grad_close(x.grad, xt.grad, "random composition grad")
    check.that(nb.gradcheck(fn_n, x) is True, "gradcheck failed on random nonlinear composition")

"""Differential and finite-difference tests for backprop against central differences and PyTorch.

One test class per lesson of chain ``backprop``, in lesson order. Each class declares
``lesson = "<lesson-id>"`` and uses only what the library defines up to that lesson so
``check_prefix.py`` can verify the prefix property for every cut of the chain.
"""

import warnings

import backprop as bp
import numpy as np
import pytest
import torch
import torch.nn.functional as F

RTOL = 1e-10
ATOL = 1e-10
GRAD_TOL = 1e-7


def _torch_f64(arr, requires_grad=False):
    return torch.tensor(np.asarray(arr, dtype=np.float64), dtype=torch.float64, requires_grad=requires_grad)


def _rand_rnn_params(rng, vocab, D, H):
    return {
        "E": rng.normal(0.0, 0.3, size=(vocab, D)),
        "W": rng.normal(0.0, 0.3, size=(D, H)),
        "U": rng.normal(0.0, 0.3, size=(H, H)),
        "b": rng.normal(0.0, 0.2, size=(H,)),
        "V": rng.normal(0.0, 0.3, size=(H, vocab)),
        "c": rng.normal(0.0, 0.2, size=(vocab,)),
    }


def _torch_rnn_forward(tokens_np, h0_t, params_t):
    _B, T = tokens_np.shape
    tokens_t = torch.tensor(tokens_np, dtype=torch.long)
    h = h0_t
    logits_steps = []
    for step in range(T):
        x = params_t["E"][tokens_t[:, step]]
        h = torch.tanh(x @ params_t["W"] + h @ params_t["U"] + params_t["b"])
        logits_steps.append(h @ params_t["V"] + params_t["c"])
    return torch.stack(logits_steps, dim=1), h


def _orthogonal_matrix(rng, n):
    q, _ = np.linalg.qr(rng.normal(size=(n, n)))
    return q.astype(np.float64)


# =====================================================================================
# Lesson 10: gradient-checker
# =====================================================================================


class TestGradientChecker:
    lesson = "gradient-checker"

    @pytest.mark.parametrize("shape", [(), (5,), (2, 3), (2, 3, 4)])
    def test_numeric_grad_matches_analytic_and_torch(self, shape):
        rng = np.random.default_rng(100 + len(shape))
        x = rng.normal(size=shape)
        x_orig = x.copy()
        w = rng.normal(size=shape)

        def f_np(z):
            return float(np.sum(np.sin(z) * w + 0.3 * z**3))

        num = bp.numeric_grad(f_np, x, h=1e-5)
        analytic = np.cos(x) * w + 0.9 * x**2
        assert num.dtype == np.float64
        assert num.shape == x.shape
        np.testing.assert_array_equal(x, x_orig)

        xt = _torch_f64(x, requires_grad=True)
        wt = _torch_f64(w)
        loss = (torch.sin(xt) * wt + 0.3 * xt**3).sum()
        loss.backward()

        assert bp.rel_error(analytic, num) < 1e-8
        assert bp.rel_error(xt.grad.numpy(), num) < 1e-8
        np.testing.assert_allclose(num, xt.grad.numpy(), rtol=1e-8, atol=1e-9)

    def test_numeric_grad_empty_and_errors(self):
        empty = np.zeros((0, 3), dtype=np.float64)
        g = bp.numeric_grad(lambda z: 0.0, empty)
        assert g.shape == (0, 3)
        assert g.dtype == np.float64

        with pytest.raises(ValueError):
            bp.numeric_grad(lambda z: float(np.sum(z)), np.ones(2), h=0.0)
        with pytest.raises(ValueError):
            bp.numeric_grad(lambda z: float(np.sum(z)), np.ones(2), h=-1e-5)

    def test_rel_error_properties_and_errors(self):
        a = np.array([1.0, -2.0, 0.0], dtype=np.float64)
        assert bp.rel_error(a, a) == 0.0
        assert bp.rel_error(np.zeros((2, 3)), np.zeros((2, 3))) == 0.0
        assert bp.rel_error(np.zeros((0, 2)), np.zeros((0, 2))) == 0.0

        b = np.array([1.25, -2.0, 0.0], dtype=np.float64)
        np.testing.assert_allclose(bp.rel_error(a, b), 0.25 / 2.0, rtol=1e-12)

        with pytest.raises(ValueError):
            bp.rel_error(np.ones((2, 3)), np.ones((3, 2)))
        with pytest.raises(ValueError):
            bp.rel_error(a, a, eps=0.0)

    def test_check_grad_accepts_good_and_rejects_bugs(self):
        rng = np.random.default_rng(11)
        x = rng.normal(size=(3, 4))
        A = rng.normal(size=(4, 4))

        def f(z):
            return float(np.sum((z @ A) ** 2))

        good = 2.0 * (x @ A) @ A.T
        ok, err = bp.check_grad(f, x, good, h=1e-5, tol=1e-6)
        assert ok is True
        assert err < 1e-8

        # Planted bugs: wrong sign, missing factor of 2, one corrupted entry, NaN
        for bad in [-good, good * 0.5, good + np.eye(3, 4) * 1e-3, np.full_like(good, np.nan)]:
            ok_bad, _ = bp.check_grad(f, x, bad, h=1e-5, tol=1e-6)
            assert ok_bad is False


# =====================================================================================
# Lesson 20: affine-tanh-backward
# =====================================================================================


class TestAffineTanhBackward:
    lesson = "affine-tanh-backward"

    @pytest.mark.parametrize(
        "B,D,H", [(1, 3, 5), (4, 7, 3), (3, 1, 4), (2, 5, 1)]
    )
    def test_affine_forward_backward(self, B, D, H):
        rng = np.random.default_rng(200 + B * 17 + D * 7 + H)
        x = rng.normal(size=(B, D))
        W = rng.normal(size=(D, H))
        b = rng.normal(size=(H,))
        dout = rng.normal(size=(B, H))

        out, cache = bp.affine_forward(x, W, b)
        dx, dW, db = bp.affine_backward(dout, cache)
        assert out.dtype == np.float64 and out.shape == (B, H)
        assert dx.shape == x.shape and dW.shape == W.shape and db.shape == b.shape

        # Numeric grad check
        assert bp.check_grad(lambda z: float(np.sum(bp.affine_forward(z, W, b)[0] * dout)), x, dx, tol=GRAD_TOL)[0]
        assert bp.check_grad(lambda z: float(np.sum(bp.affine_forward(x, z, b)[0] * dout)), W, dW, tol=GRAD_TOL)[0]
        assert bp.check_grad(lambda z: float(np.sum(bp.affine_forward(x, W, z)[0] * dout)), b, db, tol=GRAD_TOL)[0]

        # PyTorch float64 oracle
        xt = _torch_f64(x, True)
        Wt = _torch_f64(W, True)
        bt = _torch_f64(b, True)
        out_t = xt @ Wt + bt
        (out_t * _torch_f64(dout)).sum().backward()
        np.testing.assert_allclose(out, out_t.detach().numpy(), rtol=RTOL, atol=ATOL)
        np.testing.assert_allclose(dx, xt.grad.numpy(), rtol=RTOL, atol=ATOL)
        np.testing.assert_allclose(dW, Wt.grad.numpy(), rtol=RTOL, atol=ATOL)
        np.testing.assert_allclose(db, bt.grad.numpy(), rtol=RTOL, atol=ATOL)

    @pytest.mark.parametrize("shape", [(), (5,), (3, 4), (2, 3, 5)])
    def test_tanh_forward_backward(self, shape):
        rng = np.random.default_rng(220 + len(shape))
        x = rng.normal(scale=0.8, size=shape)
        dout = rng.normal(size=shape)

        out, cache = bp.tanh_forward(x)
        dx = bp.tanh_backward(dout, cache)

        ok, err = bp.check_grad(lambda z: float(np.sum(bp.tanh_forward(z)[0] * dout)), x, dx, tol=GRAD_TOL)
        assert ok, f"tanh grad check failed: {err}"

        xt = _torch_f64(x, True)
        out_t = torch.tanh(xt)
        (out_t * _torch_f64(dout)).sum().backward()
        np.testing.assert_allclose(out, out_t.detach().numpy(), rtol=RTOL, atol=ATOL)
        np.testing.assert_allclose(dx, xt.grad.numpy(), rtol=RTOL, atol=ATOL)

    def test_tanh_saturated_matches_torch(self):
        x = np.array([-10.0, -5.0, 0.0, 5.0, 10.0], dtype=np.float64)
        dout = np.array([1.5, -0.7, 2.0, 0.3, -1.2], dtype=np.float64)
        out, cache = bp.tanh_forward(x)
        dx = bp.tanh_backward(dout, cache)
        xt = _torch_f64(x, True)
        out_t = torch.tanh(xt)
        (out_t * _torch_f64(dout)).sum().backward()
        np.testing.assert_allclose(out, out_t.detach().numpy(), rtol=RTOL, atol=ATOL)
        np.testing.assert_allclose(dx, xt.grad.numpy(), rtol=RTOL, atol=ATOL)

    @pytest.mark.parametrize("B,D,H", [(1, 4, 6), (5, 3, 7)])
    def test_affine_tanh_forward_backward(self, B, D, H):
        rng = np.random.default_rng(240 + B * 10 + H)
        x = rng.normal(scale=0.5, size=(B, D))
        W = rng.normal(scale=0.5, size=(D, H))
        b = rng.normal(scale=0.3, size=(H,))
        dh = rng.normal(size=(B, H))

        h, cache = bp.affine_tanh_forward(x, W, b)
        dx, dW, db = bp.affine_tanh_backward(dh, cache)

        assert bp.check_grad(lambda z: float(np.sum(bp.affine_tanh_forward(z, W, b)[0] * dh)), x, dx, tol=GRAD_TOL)[0]
        assert bp.check_grad(lambda z: float(np.sum(bp.affine_tanh_forward(x, z, b)[0] * dh)), W, dW, tol=GRAD_TOL)[0]
        assert bp.check_grad(lambda z: float(np.sum(bp.affine_tanh_forward(x, W, z)[0] * dh)), b, db, tol=GRAD_TOL)[0]

        xt = _torch_f64(x, True)
        Wt = _torch_f64(W, True)
        bt = _torch_f64(b, True)
        ht = torch.tanh(xt @ Wt + bt)
        (ht * _torch_f64(dh)).sum().backward()
        np.testing.assert_allclose(h, ht.detach().numpy(), rtol=RTOL, atol=ATOL)
        np.testing.assert_allclose(dx, xt.grad.numpy(), rtol=RTOL, atol=ATOL)
        np.testing.assert_allclose(dW, Wt.grad.numpy(), rtol=RTOL, atol=ATOL)
        np.testing.assert_allclose(db, bt.grad.numpy(), rtol=RTOL, atol=ATOL)

    def test_affine_tanh_shape_errors(self):
        with pytest.raises(ValueError):
            bp.affine_forward(np.ones((2, 3)), np.ones((4, 5)), np.ones((5,)))
        with pytest.raises(ValueError):
            bp.affine_forward(np.ones((2, 3)), np.ones((3, 5)), np.ones((4,)))
        _, cache = bp.affine_forward(np.ones((2, 3)), np.ones((3, 5)), np.ones((5,)))
        with pytest.raises(ValueError):
            bp.affine_backward(np.ones((2, 4)), cache)
        _, tcache = bp.tanh_forward(np.ones((2, 3)))
        with pytest.raises(ValueError):
            bp.tanh_backward(np.ones((3, 2)), tcache)


# =====================================================================================
# Lesson 30: softmax-xent-backward
# =====================================================================================


class TestSoftmaxXentBackward:
    lesson = "softmax-xent-backward"

    @pytest.mark.parametrize("shape", [(5,), (3, 7), (2, 4, 6)])
    def test_softmax_and_log_softmax(self, shape):
        rng = np.random.default_rng(300 + len(shape))
        logits = rng.normal(scale=3.0, size=shape)

        p = bp.softmax(logits)
        lp = bp.log_softmax(logits)
        zt = _torch_f64(logits)

        np.testing.assert_allclose(p, torch.softmax(zt, dim=-1).numpy(), rtol=RTOL, atol=ATOL)
        np.testing.assert_allclose(lp, torch.log_softmax(zt, dim=-1).numpy(), rtol=RTOL, atol=ATOL)
        np.testing.assert_allclose(p.sum(axis=-1), np.ones(shape[:-1]), rtol=RTOL, atol=ATOL)
        # Shift invariance
        np.testing.assert_allclose(bp.softmax(logits + 1000.0), p, rtol=RTOL, atol=ATOL)
        np.testing.assert_allclose(bp.log_softmax(logits - 1000.0), lp, rtol=RTOL, atol=ATOL)

    @pytest.mark.parametrize("shape", [(6,), (1, 5), (4, 7), (2, 3, 5)])
    def test_softmax_cross_entropy_forward_backward(self, shape):
        rng = np.random.default_rng(320 + len(shape) * 13 + shape[0])
        logits = rng.normal(scale=2.0, size=shape)
        vocab = shape[-1]
        targets = rng.integers(0, vocab, size=shape[:-1], dtype=np.int64)

        loss, cache = bp.softmax_cross_entropy_forward(logits, targets)
        dlogits = bp.softmax_cross_entropy_backward(cache)
        assert isinstance(loss, float)
        assert dlogits.shape == logits.shape and dlogits.dtype == np.float64

        ok, err = bp.check_grad(
            lambda z: bp.softmax_cross_entropy_forward(z, targets)[0], logits, dlogits, tol=GRAD_TOL
        )
        assert ok, f"softmax_xent grad check failed: {err}"

        # Non-unit dloss
        dlogits_scaled = bp.softmax_cross_entropy_backward(cache, dloss=2.5)
        np.testing.assert_allclose(dlogits_scaled, 2.5 * dlogits, rtol=RTOL, atol=ATOL)

        # PyTorch float64 oracle
        zt = _torch_f64(logits, True)
        tt = torch.tensor(targets, dtype=torch.long)
        loss_t = F.cross_entropy(zt.reshape(-1, vocab), tt.reshape(-1), reduction="mean")
        loss_t.backward()
        np.testing.assert_allclose(loss, loss_t.item(), rtol=RTOL, atol=ATOL)
        np.testing.assert_allclose(dlogits, zt.grad.numpy(), rtol=RTOL, atol=ATOL)

    def test_extreme_logits_stability(self):
        logits = np.array(
            [[1000.0, 999.0, -1000.0], [-1000.0, -999.5, -1000.5]], dtype=np.float64
        )
        targets = np.array([2, 0], dtype=np.int64)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            loss, cache = bp.softmax_cross_entropy_forward(logits, targets)
            dlogits = bp.softmax_cross_entropy_backward(cache)

        assert np.isfinite(loss)
        assert np.all(np.isfinite(dlogits))

        zt = _torch_f64(logits, True)
        tt = torch.tensor(targets, dtype=torch.long)
        loss_t = F.cross_entropy(zt, tt, reduction="mean")
        loss_t.backward()
        np.testing.assert_allclose(loss, loss_t.item(), rtol=RTOL, atol=ATOL)
        np.testing.assert_allclose(dlogits, zt.grad.numpy(), rtol=RTOL, atol=ATOL)

    def test_softmax_xent_errors(self):
        with pytest.raises(ValueError):
            bp.softmax(np.array(1.0))
        with pytest.raises(ValueError):
            bp.log_softmax(np.zeros((2, 0)))
        with pytest.raises(ValueError):
            bp.softmax_cross_entropy_forward(np.ones((2, 4)), np.array([0, 4]))
        with pytest.raises(ValueError):
            bp.softmax_cross_entropy_forward(np.ones((2, 4)), np.array([-1, 0]))
        with pytest.raises(ValueError):
            bp.softmax_cross_entropy_forward(np.ones((2, 4)), np.array([0.0, 1.0]))
        with pytest.raises(ValueError):
            bp.softmax_cross_entropy_forward(np.ones((2, 4)), np.array([0, 1, 2]))


# =====================================================================================
# Lesson 40: rnn-step-backward
# =====================================================================================


class TestRnnStepBackward:
    lesson = "rnn-step-backward"

    def test_embedding_forward_backward_repeated_and_unused_ids(self):
        rng = np.random.default_rng(401)
        E = rng.normal(size=(7, 5))
        # Token 2 repeated three times; tokens 1, 3, 5, 6 unused.
        tokens = np.array([[2, 4, 2], [0, 2, 4]], dtype=np.int64)
        dx = rng.normal(size=(2, 3, 5))

        out, cache = bp.embedding_forward(tokens, E)
        dE = bp.embedding_backward(dx, cache)
        assert out.shape == (2, 3, 5) and dE.shape == E.shape

        # Unused rows must be identically zero
        for unused in (1, 3, 5, 6):
            np.testing.assert_array_equal(dE[unused], np.zeros(5))

        ok, err = bp.check_grad(
            lambda z: float(np.sum(bp.embedding_forward(tokens, z)[0] * dx)), E, dE, tol=GRAD_TOL
        )
        assert ok, f"embedding grad check failed: {err}"

        Et = _torch_f64(E, True)
        tt = torch.tensor(tokens, dtype=torch.long)
        out_t = Et[tt]
        (out_t * _torch_f64(dx)).sum().backward()
        np.testing.assert_allclose(out, out_t.detach().numpy(), rtol=RTOL, atol=ATOL)
        np.testing.assert_allclose(dE, Et.grad.numpy(), rtol=RTOL, atol=ATOL)

    @pytest.mark.parametrize(
        "tokens_list,vocab,D,H",
        [
            ([3], 8, 5, 7),  # B=1
            ([2, 2, 5, 2], 8, 5, 7),  # B=4 with repeated token 2
            ([0, 0], 4, 6, 3),  # all identical tokens, D > H
        ],
    )
    def test_rnn_step_forward_backward(self, tokens_list, vocab, D, H):
        rng = np.random.default_rng(420 + len(tokens_list) * 19 + D * 3 + H)
        B = len(tokens_list)
        tokens_t = np.array(tokens_list, dtype=np.int64)
        h_prev = rng.normal(scale=0.5, size=(B, H))
        E = rng.normal(scale=0.5, size=(vocab, D))
        W = rng.normal(scale=0.4, size=(D, H))
        U = rng.normal(scale=0.4, size=(H, H))
        b = rng.normal(scale=0.3, size=(H,))
        dh_next = rng.normal(size=(B, H))

        h_next, cache = bp.rnn_step_forward(tokens_t, h_prev, E, W, U, b)
        dh_prev, dE, dW, dU, db = bp.rnn_step_backward(dh_next, cache)
        assert h_next.shape == (B, H) and h_next.dtype == np.float64

        # Numeric grad check on all 5 differentiable inputs
        assert bp.check_grad(lambda z: float(np.sum(bp.rnn_step_forward(tokens_t, z, E, W, U, b)[0] * dh_next)), h_prev, dh_prev, tol=GRAD_TOL)[0]
        assert bp.check_grad(lambda z: float(np.sum(bp.rnn_step_forward(tokens_t, h_prev, z, W, U, b)[0] * dh_next)), E, dE, tol=GRAD_TOL)[0]
        assert bp.check_grad(lambda z: float(np.sum(bp.rnn_step_forward(tokens_t, h_prev, E, z, U, b)[0] * dh_next)), W, dW, tol=GRAD_TOL)[0]
        assert bp.check_grad(lambda z: float(np.sum(bp.rnn_step_forward(tokens_t, h_prev, E, W, z, b)[0] * dh_next)), U, dU, tol=GRAD_TOL)[0]
        assert bp.check_grad(lambda z: float(np.sum(bp.rnn_step_forward(tokens_t, h_prev, E, W, U, z)[0] * dh_next)), b, db, tol=GRAD_TOL)[0]

        # PyTorch float64 oracle
        h_t = _torch_f64(h_prev, True)
        E_t = _torch_f64(E, True)
        W_t = _torch_f64(W, True)
        U_t = _torch_f64(U, True)
        b_t = _torch_f64(b, True)
        out_t = torch.tanh(E_t[torch.tensor(tokens_t, dtype=torch.long)] @ W_t + h_t @ U_t + b_t)
        (out_t * _torch_f64(dh_next)).sum().backward()

        np.testing.assert_allclose(h_next, out_t.detach().numpy(), rtol=RTOL, atol=ATOL)
        np.testing.assert_allclose(dh_prev, h_t.grad.numpy(), rtol=RTOL, atol=ATOL)
        np.testing.assert_allclose(dE, E_t.grad.numpy(), rtol=RTOL, atol=ATOL)
        np.testing.assert_allclose(dW, W_t.grad.numpy(), rtol=RTOL, atol=ATOL)
        np.testing.assert_allclose(dU, U_t.grad.numpy(), rtol=RTOL, atol=ATOL)
        np.testing.assert_allclose(db, b_t.grad.numpy(), rtol=RTOL, atol=ATOL)

    def test_rnn_step_errors(self):
        with pytest.raises(ValueError):
            bp.embedding_forward(np.array([0, 5]), np.ones((5, 3)))
        with pytest.raises(ValueError):
            bp.rnn_step_forward(
                np.array([[0, 1]]),
                np.ones((2, 4)),
                np.ones((5, 3)),
                np.ones((3, 4)),
                np.ones((4, 4)),
                np.ones((4,)),
            )


# =====================================================================================
# Lesson 50: bptt
# =====================================================================================


class TestBptt:
    lesson = "bptt"

    @pytest.mark.parametrize(
        "B,T,vocab,D,H,with_dh_last",
        [
            (1, 1, 7, 4, 5, False),
            (1, 5, 7, 4, 5, False),
            (3, 1, 9, 5, 6, True),
            (3, 6, 9, 5, 7, False),
            (2, 4, 6, 5, 4, True),
        ],
    )
    def test_rnn_forward_and_backward(self, B, T, vocab, D, H, with_dh_last):
        rng = np.random.default_rng(500 + B * 31 + T * 17 + H + int(with_dh_last))
        params = _rand_rnn_params(rng, vocab, D, H)
        tokens = rng.integers(0, vocab, size=(B, T), dtype=np.int64)
        # Force repeated token ids across batch and time
        tokens[0, 0] = 1
        if T > 1:
            tokens[0, -1] = 1
        if B > 1:
            tokens[1, 0] = 1
        h0 = rng.normal(size=(B, H))
        dlogits = rng.normal(size=(B, T, vocab))
        dh_last = rng.normal(size=(B, H)) if with_dh_last else None

        logits, h_last, cache = bp.rnn_forward(tokens, h0, params)
        grads, dh0 = bp.rnn_backward(dlogits, cache, dh_last=dh_last)
        assert logits.shape == (B, T, vocab)
        assert h_last.shape == (B, H)
        assert dh0.shape == (B, H)

        def scalar_obj(p_dict, h_init):
            lg, hl, _ = bp.rnn_forward(tokens, h_init, p_dict)
            val = float(np.sum(lg * dlogits))
            if dh_last is not None:
                val += float(np.sum(hl * dh_last))
            return val

        # Central finite differences for h0 and all 6 parameters
        ok_h0, err_h0 = bp.check_grad(lambda z: scalar_obj(params, z), h0, dh0, tol=GRAD_TOL)
        assert ok_h0, f"dh0 grad check failed: {err_h0}"
        for name in params:
            def f_param(z, k=name):
                p2 = dict(params)
                p2[k] = z
                return scalar_obj(p2, h0)

            ok, err = bp.check_grad(f_param, params[name], grads[name], tol=GRAD_TOL)
            assert ok, f"grad check failed for {name}: {err}"

        # PyTorch float64 oracle
        params_t = {k: _torch_f64(v, True) for k, v in params.items()}
        h0_t = _torch_f64(h0, True)
        logits_t, h_last_t = _torch_rnn_forward(tokens, h0_t, params_t)
        obj_t = (logits_t * _torch_f64(dlogits)).sum()
        if dh_last is not None:
            obj_t = obj_t + (h_last_t * _torch_f64(dh_last)).sum()
        obj_t.backward()

        np.testing.assert_allclose(logits, logits_t.detach().numpy(), rtol=RTOL, atol=ATOL)
        np.testing.assert_allclose(h_last, h_last_t.detach().numpy(), rtol=RTOL, atol=ATOL)
        np.testing.assert_allclose(dh0, h0_t.grad.numpy(), rtol=RTOL, atol=ATOL)
        for name in params:
            np.testing.assert_allclose(grads[name], params_t[name].grad.numpy(), rtol=RTOL, atol=ATOL)

    @pytest.mark.parametrize("B,T", [(1, 1), (1, 6), (3, 5)])
    def test_rnn_loss_and_grads(self, B, T):
        rng = np.random.default_rng(550 + B * 11 + T)
        vocab, D, H = 10, 4, 6
        params = _rand_rnn_params(rng, vocab, D, H)
        tokens = rng.integers(0, vocab, size=(B, T), dtype=np.int64)
        targets = rng.integers(0, vocab, size=(B, T), dtype=np.int64)
        h0 = rng.normal(size=(B, H))

        loss, grads, h_last = bp.rnn_loss_and_grads(tokens, targets, h0, params)
        assert isinstance(loss, float)
        assert h_last.shape == (B, H)

        for name in params:
            def f_param(z, k=name):
                p2 = dict(params)
                p2[k] = z
                return bp.rnn_loss_and_grads(tokens, targets, h0, p2)[0]

            ok, err = bp.check_grad(f_param, params[name], grads[name], tol=GRAD_TOL)
            assert ok, f"rnn_loss_and_grads check failed for {name}: {err}"

        params_t = {k: _torch_f64(v, True) for k, v in params.items()}
        h0_t = _torch_f64(h0)
        logits_t, h_last_t = _torch_rnn_forward(tokens, h0_t, params_t)
        loss_t = F.cross_entropy(
            logits_t.reshape(-1, vocab),
            torch.tensor(targets, dtype=torch.long).reshape(-1),
            reduction="mean",
        )
        loss_t.backward()

        np.testing.assert_allclose(loss, loss_t.item(), rtol=RTOL, atol=ATOL)
        np.testing.assert_allclose(h_last, h_last_t.detach().numpy(), rtol=RTOL, atol=ATOL)
        for name in params:
            np.testing.assert_allclose(grads[name], params_t[name].grad.numpy(), rtol=RTOL, atol=ATOL)


# =====================================================================================
# Lesson 60: gradient-norms-and-clipping
# =====================================================================================


class TestGradientNormsAndClipping:
    lesson = "gradient-norms-and-clipping"

    def test_global_grad_norm(self):
        assert bp.global_grad_norm({}) == 0.0
        grads = {"a": np.array([3.0, 0.0]), "b": np.array([[0.0, 4.0]])}
        np.testing.assert_allclose(bp.global_grad_norm(grads), 5.0, rtol=1e-12)

        # Overflow safety for very large exploding gradients
        huge = {"a": np.array([3e200]), "b": np.array([4e200])}
        np.testing.assert_allclose(bp.global_grad_norm(huge), 5e200, rtol=1e-12)

    @pytest.mark.parametrize(
        "scale,max_norm",
        [
            (0.0, 1.0),  # zero gradients
            (0.2, 5.0),  # strictly below max_norm
            (1.0, 1.0),  # equal to max_norm (PyTorch eps behavior)
            (10.0, 1.0),  # above max_norm
            (5.0, 0.0),  # max_norm == 0
        ],
    )
    def test_clip_grad_norm_matches_pytorch(self, scale, max_norm):
        rng = np.random.default_rng(600 + int(scale * 10) + int(max_norm * 7))
        raw = {
            "W": rng.normal(size=(3, 5)),
            "U": rng.normal(size=(5, 5)),
            "b": rng.normal(size=(5,)),
        }
        # Normalize raw so global norm equals `scale`
        base_norm = bp.global_grad_norm(raw)
        grads = {k: v * (scale / base_norm) for k, v in raw.items()}
        grads_copy = {k: v.copy() for k, v in grads.items()}

        clipped, total_norm = bp.clip_grad_norm(grads, max_norm)

        # Does not mutate caller's grads
        for k, grad in grads.items():
            np.testing.assert_array_equal(grad, grads_copy[k])

        # Exact match with torch.nn.utils.clip_grad_norm_ in float64
        torch_params = []
        for k, grad in grads.items():
            p = torch.zeros_like(_torch_f64(grad), requires_grad=True)
            p.grad = _torch_f64(grad).clone()
            torch_params.append((k, p))
        torch_total = torch.nn.utils.clip_grad_norm_([p for _, p in torch_params], max_norm)

        np.testing.assert_allclose(total_norm, torch_total.item(), rtol=1e-12, atol=1e-12)
        for k, p in torch_params:
            np.testing.assert_allclose(clipped[k], p.grad.numpy(), rtol=1e-12, atol=1e-12)

    def test_clip_grad_norm_preserves_direction_and_errors(self):
        grads = {"a": np.array([6.0, 0.0]), "b": np.array([0.0, 8.0])}
        clipped, total_norm = bp.clip_grad_norm(grads, max_norm=2.0)
        np.testing.assert_allclose(total_norm, 10.0, rtol=1e-12)
        # Global ratio between arrays is preserved (unlike per-array clipping)
        ratio_before = np.linalg.norm(grads["a"]) / np.linalg.norm(grads["b"])
        ratio_after = np.linalg.norm(clipped["a"]) / np.linalg.norm(clipped["b"])
        np.testing.assert_allclose(ratio_after, ratio_before, rtol=1e-12)

        with pytest.raises(ValueError):
            bp.clip_grad_norm(grads, max_norm=-1.0)

    def test_rnn_state_grad_norms_matches_torch_and_shows_vanishing_exploding(self):
        rng = np.random.default_rng(620)
        B, T, vocab, D, H = 2, 6, 8, 4, 5
        tokens = rng.integers(0, vocab, size=(B, T), dtype=np.int64)
        h0 = rng.normal(size=(B, H))
        E = rng.normal(size=(vocab, D))
        W = rng.normal(size=(D, H))
        U = rng.normal(size=(H, H))
        b = rng.normal(size=(H,))
        dh_last = rng.normal(size=(B, H))

        norms = bp.rnn_state_grad_norms(tokens, h0, E, W, U, b, dh_last)
        assert norms.shape == (T + 1,) and norms.dtype == np.float64

        # Verify every intermediate state norm against PyTorch retain_grad
        E_t, W_t, U_t, b_t = _torch_f64(E), _torch_f64(W), _torch_f64(U), _torch_f64(b)
        h = _torch_f64(h0, requires_grad=True)
        states = [h]
        for step in range(T):
            x = E_t[torch.tensor(tokens[:, step], dtype=torch.long)]
            h = torch.tanh(x @ W_t + h @ U_t + b_t)
            h.retain_grad()
            states.append(h)
        (states[-1] * _torch_f64(dh_last)).sum().backward()
        expected = np.array([torch.linalg.vector_norm(s.grad).item() for s in reversed(states)])
        np.testing.assert_allclose(norms, expected, rtol=RTOL, atol=ATOL)

        # Vanishing vs exploding over 50 steps with orthogonal Q scaled by 0.5, 1.0, 3.0
        H_big, D_big, vocab_big, T_big = 32, 8, 12, 50
        Q = _orthogonal_matrix(rng, H_big)
        E_b = rng.normal(0.0, 0.3, size=(vocab_big, D_big))
        W_b = rng.normal(0.0, 0.3, size=(D_big, H_big))
        b_b = np.zeros(H_big, dtype=np.float64)
        toks_b = rng.integers(0, vocab_big, size=(1, T_big), dtype=np.int64)
        h0_b = np.zeros((1, H_big), dtype=np.float64)
        dh_b = rng.normal(size=(1, H_big))
        dh_b /= np.linalg.norm(dh_b)

        n_small = bp.rnn_state_grad_norms(toks_b, h0_b, E_b, W_b, 0.5 * Q, b_b, dh_b)
        n_unit = bp.rnn_state_grad_norms(toks_b, h0_b, E_b, W_b, 1.0 * Q, b_b, dh_b)
        n_large = bp.rnn_state_grad_norms(toks_b, h0_b, E_b, W_b, 3.0 * Q, b_b, dh_b)

        np.testing.assert_allclose(n_small[0], 1.0, rtol=1e-12)
        assert n_small[-1] < 1e-12
        assert n_unit[-1] < 1e-2
        assert n_large[-1] > 100.0


# =====================================================================================
# Lesson 70: rnn-memorize
# =====================================================================================


class TestRnnMemorize:
    lesson = "rnn-memorize"

    def test_adam_matches_pytorch_over_multiple_steps(self):
        rng = np.random.default_rng(701)
        init = {
            "W": rng.normal(size=(4, 5)),
            "b": rng.normal(size=(5,)),
        }
        np_params = {k: v.copy() for k, v in init.items()}
        torch_params = {k: _torch_f64(v, requires_grad=True) for k, v in init.items()}

        lr, betas, eps = 3e-3, (0.85, 0.99), 1e-8
        opt_np = bp.Adam(np_params, lr=lr, betas=betas, eps=eps)
        opt_torch = torch.optim.Adam(list(torch_params.values()), lr=lr, betas=betas, eps=eps)

        for step in range(1, 11):
            grads = {k: rng.normal(scale=0.5, size=v.shape) for k, v in init.items()}
            opt_np.step(grads)
            assert opt_np.t == step

            for k, p in torch_params.items():
                p.grad = _torch_f64(grads[k])
            opt_torch.step()

            for k in init:
                np.testing.assert_allclose(
                    np_params[k], torch_params[k].detach().numpy(), rtol=1e-12, atol=1e-12
                )

    def test_adam_validation_errors(self):
        p = {"W": np.ones((2, 2), dtype=np.float64)}
        with pytest.raises(ValueError):
            bp.Adam(p, lr=-1e-3)
        with pytest.raises(ValueError):
            bp.Adam(p, betas=(1.0, 0.999))
        with pytest.raises(ValueError):
            bp.Adam(p, eps=0.0)
        opt = bp.Adam(p)
        with pytest.raises(ValueError):
            opt.step({"W": np.ones((2, 3), dtype=np.float64)})

    def test_train_rnn_matches_pytorch_step_for_step(self):
        rng = np.random.default_rng(710)
        vocab, D, H = 8, 6, 10
        params = bp.init_rnn_params(vocab, D, H, rng)
        params_orig = {k: v.copy() for k, v in params.items()}
        seq = [0, 2, 5, 1, 2, 7, 3, 2, 4, 6]
        tokens = np.array([seq[:-1]], dtype=np.int64)
        targets = np.array([seq[1:]], dtype=np.int64)

        trained, losses = bp.train_rnn(
            params, tokens, targets, steps=5, lr=1e-2, max_grad_norm=2.0
        )
        # Caller params untouched
        for k in params:
            np.testing.assert_array_equal(params[k], params_orig[k])

        # Replicate in PyTorch float64
        pt_params = {k: _torch_f64(v, requires_grad=True) for k, v in params.items()}
        pt_opt = torch.optim.Adam(list(pt_params.values()), lr=1e-2)
        pt_losses = []
        for _ in range(5):
            pt_opt.zero_grad()
            h0_t = torch.zeros((1, H), dtype=torch.float64)
            logits_t, _ = _torch_rnn_forward(tokens, h0_t, pt_params)
            loss_t = F.cross_entropy(
                logits_t.reshape(-1, vocab),
                torch.tensor(targets, dtype=torch.long).reshape(-1),
                reduction="mean",
            )
            pt_losses.append(loss_t.item())
            loss_t.backward()
            torch.nn.utils.clip_grad_norm_(list(pt_params.values()), 2.0)
            pt_opt.step()

        np.testing.assert_allclose(losses, pt_losses, rtol=RTOL, atol=ATOL)
        for k in params:
            np.testing.assert_allclose(
                trained[k], pt_params[k].detach().numpy(), rtol=RTOL, atol=ATOL
            )

    def test_rnn_memorizes_shifted_sequence_and_regenerates_greedily(self):
        rng = np.random.default_rng(777)
        # Sequence of length 16 with repeated tokens (requires recurrent memory, not bigrams)
        seq = [0, 1, 2, 3, 1, 4, 2, 5, 1, 6, 2, 7, 1, 3, 5, 0]
        vocab, D, H = 8, 12, 24
        params = bp.init_rnn_params(vocab, D, H, rng)
        tokens = np.array([seq[:-1]], dtype=np.int64)
        targets = np.array([seq[1:]], dtype=np.int64)

        trained, losses = bp.train_rnn(
            params, tokens, targets, steps=120, lr=2e-2, max_grad_norm=5.0
        )
        assert len(losses) == 120
        assert losses[0] > 1.5  # near ln(8) ~ 2.08
        assert losses[-1] < 0.05

        generated = bp.greedy_generate(trained, start_token=seq[0], length=len(seq))
        assert generated == seq
        assert bp.greedy_generate(trained, start_token=seq[0], length=1) == [seq[0]]

        # steps=0 returns untouched copy and empty loss list
        untouched, empty_losses = bp.train_rnn(params, tokens, targets, steps=0)
        assert empty_losses == []
        for k in params:
            np.testing.assert_array_equal(untouched[k], params[k])


# =====================================================================================
# Lesson 80: lstm-step-backward
# =====================================================================================


class TestLstmStepBackward:
    lesson = "lstm-step-backward"

    def test_sigmoid_accuracy_and_stability(self):
        x = np.array([-1000.0, -50.0, -1.0, 0.0, 1.0, 50.0, 1000.0], dtype=np.float64)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            got = bp.sigmoid(x)
        expected = torch.sigmoid(_torch_f64(x)).numpy()
        np.testing.assert_allclose(got, expected, rtol=1e-12, atol=1e-12)
        assert bp.sigmoid(0.0).shape == ()

    @pytest.mark.parametrize("B,D,H", [(1, 4, 6), (4, 5, 7), (2, 7, 3)])
    def test_lstm_step_forward_backward_matches_numeric_and_torch(self, B, D, H):
        rng = np.random.default_rng(800 + B * 23 + D * 5 + H)
        x = rng.normal(scale=0.5, size=(B, D))
        h_prev = rng.normal(scale=0.5, size=(B, H))
        c_prev = rng.normal(scale=0.5, size=(B, H))
        W_x = rng.normal(scale=0.35, size=(D, 4 * H))
        W_h = rng.normal(scale=0.35, size=(H, 4 * H))
        b = rng.normal(scale=0.3, size=(4 * H,))
        dh_next = rng.normal(size=(B, H))
        dc_next = rng.normal(size=(B, H))

        h_next, c_next, cache = bp.lstm_step_forward(x, h_prev, c_prev, W_x, W_h, b)
        dx, dh_prev, dc_prev, dW_x, dW_h, db = bp.lstm_step_backward(dh_next, dc_next, cache)
        assert h_next.shape == (B, H) and c_next.shape == (B, H)

        def scalar_obj(x_, h_, c_, Wx_, Wh_, b_):
            hn, cn, _ = bp.lstm_step_forward(x_, h_, c_, Wx_, Wh_, b_)
            return float(np.sum(hn * dh_next) + np.sum(cn * dc_next))

        # Finite-difference checks on all 6 gradients
        assert bp.check_grad(lambda z: scalar_obj(z, h_prev, c_prev, W_x, W_h, b), x, dx, tol=GRAD_TOL)[0]
        assert bp.check_grad(lambda z: scalar_obj(x, z, c_prev, W_x, W_h, b), h_prev, dh_prev, tol=GRAD_TOL)[0]
        assert bp.check_grad(lambda z: scalar_obj(x, h_prev, z, W_x, W_h, b), c_prev, dc_prev, tol=GRAD_TOL)[0]
        assert bp.check_grad(lambda z: scalar_obj(x, h_prev, c_prev, z, W_h, b), W_x, dW_x, tol=GRAD_TOL)[0]
        assert bp.check_grad(lambda z: scalar_obj(x, h_prev, c_prev, W_x, z, b), W_h, dW_h, tol=GRAD_TOL)[0]
        assert bp.check_grad(lambda z: scalar_obj(x, h_prev, c_prev, W_x, W_h, z), b, db, tol=GRAD_TOL)[0]

        # Exact match with torch.nn.LSTMCell in float64
        cell = torch.nn.LSTMCell(D, H, bias=True, dtype=torch.float64)
        with torch.no_grad():
            cell.weight_ih.copy_(_torch_f64(W_x.T))
            cell.weight_hh.copy_(_torch_f64(W_h.T))
            cell.bias_ih.copy_(_torch_f64(b))
            cell.bias_hh.zero_()

        xt = _torch_f64(x, True)
        ht = _torch_f64(h_prev, True)
        ct = _torch_f64(c_prev, True)
        hn_t, cn_t = cell(xt, (ht, ct))
        ((hn_t * _torch_f64(dh_next)).sum() + (cn_t * _torch_f64(dc_next)).sum()).backward()

        np.testing.assert_allclose(h_next, hn_t.detach().numpy(), rtol=RTOL, atol=ATOL)
        np.testing.assert_allclose(c_next, cn_t.detach().numpy(), rtol=RTOL, atol=ATOL)
        np.testing.assert_allclose(dx, xt.grad.numpy(), rtol=RTOL, atol=ATOL)
        np.testing.assert_allclose(dh_prev, ht.grad.numpy(), rtol=RTOL, atol=ATOL)
        np.testing.assert_allclose(dc_prev, ct.grad.numpy(), rtol=RTOL, atol=ATOL)
        np.testing.assert_allclose(dW_x, cell.weight_ih.grad.numpy().T, rtol=RTOL, atol=ATOL)
        np.testing.assert_allclose(dW_h, cell.weight_hh.grad.numpy().T, rtol=RTOL, atol=ATOL)
        np.testing.assert_allclose(db, cell.bias_ih.grad.numpy(), rtol=RTOL, atol=ATOL)

    def test_lstm_state_grad_norms_matches_torch_and_preserves_cell_path(self):
        rng = np.random.default_rng(830)
        B, T, D, H = 2, 6, 4, 5
        xs = rng.normal(size=(B, T, D))
        h0 = rng.normal(size=(B, H))
        c0 = rng.normal(size=(B, H))
        W_x = rng.normal(size=(D, 4 * H))
        W_h = rng.normal(size=(H, 4 * H))
        b = rng.normal(size=(4 * H,))
        dh_last = rng.normal(size=(B, H))
        dc_last = rng.normal(size=(B, H))

        h_norms, c_norms = bp.lstm_state_grad_norms(xs, h0, c0, W_x, W_h, b, dh_last, dc_last)
        assert h_norms.shape == (T + 1,) and c_norms.shape == (T + 1,)

        cell = torch.nn.LSTMCell(D, H, bias=True, dtype=torch.float64)
        with torch.no_grad():
            cell.weight_ih.copy_(_torch_f64(W_x.T))
            cell.weight_hh.copy_(_torch_f64(W_h.T))
            cell.bias_ih.copy_(_torch_f64(b))
            cell.bias_hh.zero_()

        h = _torch_f64(h0, True)
        c = _torch_f64(c0, True)
        hs, cs = [h], [c]
        xs_t = _torch_f64(xs)
        for step in range(T):
            h, c = cell(xs_t[:, step], (h, c))
            h_edge = h.clone()
            h_edge.retain_grad()
            c_edge = c.clone()
            c_edge.retain_grad()
            hs.append(h_edge)
            cs.append(c_edge)
            h, c = h_edge, c_edge
        ((hs[-1] * _torch_f64(dh_last)).sum() + (cs[-1] * _torch_f64(dc_last)).sum()).backward()
        exp_h = np.array([torch.linalg.vector_norm(s.grad).item() for s in reversed(hs)])
        exp_c = np.array([torch.linalg.vector_norm(s.grad).item() for s in reversed(cs)])
        np.testing.assert_allclose(h_norms, exp_h, rtol=RTOL, atol=ATOL)
        np.testing.assert_allclose(c_norms, exp_c, rtol=RTOL, atol=ATOL)

        # Cell highway preservation over 50 steps when forget-gate bias is positive
        H_big, D_big, T_big = 32, 8, 50
        xs_b = rng.normal(0.0, 0.2, size=(1, T_big, D_big))
        h0_b = np.zeros((1, H_big), dtype=np.float64)
        c0_b = np.zeros((1, H_big), dtype=np.float64)
        Wx_b = rng.normal(0.0, 0.1, size=(D_big, 4 * H_big))
        Wh_b = rng.normal(0.0, 0.1, size=(H_big, 4 * H_big))
        b_b = np.zeros(4 * H_big, dtype=np.float64)
        b_b[H_big : 2 * H_big] = 5.0  # forget gate bias -> f ~ 0.993
        dh_b = np.zeros((1, H_big), dtype=np.float64)
        dc_b = rng.normal(size=(1, H_big))
        dc_b /= np.linalg.norm(dc_b)

        _, c_norms_50 = bp.lstm_state_grad_norms(xs_b, h0_b, c0_b, Wx_b, Wh_b, b_b, dh_b, dc_b)
        np.testing.assert_allclose(c_norms_50[0], 1.0, rtol=1e-12)
        assert c_norms_50[-1] > 0.5

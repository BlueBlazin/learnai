"""Tests for lstm-step-backward, the final lesson of chain `backprop`.

Compares `sigmoid`, `lstm_step_forward`, `lstm_step_backward`, and
`lstm_state_grad_norms` against central finite differences (`numeric_grad`) and
`torch.nn.LSTMCell` + `torch.autograd` in float64, verifying numerical stability,
cache opacity/reuse, and the 50-step additive cell-highway experiment.

Which case is written for which mutant:
    wrong_gate_order          worked_example, lstm_step_matches_numeric_and_torch
    naive_sigmoid_overflow    sigmoid_accuracy_and_stability
    drops_dh_to_dc            worked_example, lstm_step_matches_numeric_and_torch
    drops_dc_next             worked_example, lstm_step_matches_numeric_and_torch
    dc_prev_uses_dc_next      worked_example, lstm_step_matches_numeric_and_torch
    missing_tanh_deriv_in_dc  worked_example, lstm_step_matches_numeric_and_torch
    sigmoid_deriv_on_g_gate   worked_example, lstm_step_matches_numeric_and_torch
    swapped_weight_grads      worked_example, lstm_step_matches_numeric_and_torch
    reversed_norms_order      lstm_state_grad_norms_vs_torch_and_cell_highway
    wrong_norms_length        lstm_state_grad_norms_vs_torch_and_cell_highway
    missing_shape_check       validation_errors
    uses_autograd             forbidden_source guard on every case
"""

import warnings

import numpy as np
import torch

from learnai.judge import case, check

SIG_RTOL = 1e-12
SIG_ATOL = 1e-12
LSTM_RTOL = 1e-10
LSTM_ATOL = 1e-10
GRAD_TOL = 1e-7


def _torch_f64(arr, requires_grad=False):
    return torch.tensor(
        np.asarray(arr, dtype=np.float64), dtype=torch.float64, requires_grad=requires_grad
    )


def _check_f64(arr, shape, label):
    check.that(
        isinstance(arr, np.ndarray) and arr.dtype == np.float64,
        f"{label}: expected float64 ndarray, got {type(arr).__name__} "
        f"(dtype={getattr(arr, 'dtype', None)})",
    )
    check.shape(arr, shape, label=label)


def _make_torch_lstm_cell(W_x, W_h, b):
    D, four_H = W_x.shape
    H = four_H // 4
    cell = torch.nn.LSTMCell(D, H, bias=True, dtype=torch.float64)
    with torch.no_grad():
        cell.weight_ih.copy_(_torch_f64(W_x.T))
        cell.weight_hh.copy_(_torch_f64(W_h.T))
        cell.bias_ih.copy_(_torch_f64(b))
        cell.bias_hh.zero_()
    return cell


def _torch_lstm_step(x, h_prev, c_prev, W_x, W_h, b, dh_next, dc_next):
    cell = _make_torch_lstm_cell(W_x, W_h, b)
    xt = _torch_f64(x, requires_grad=True)
    ht = _torch_f64(h_prev, requires_grad=True)
    ct = _torch_f64(c_prev, requires_grad=True)
    hn_t, cn_t = cell(xt, (ht, ct))
    ((hn_t * _torch_f64(dh_next)).sum() + (cn_t * _torch_f64(dc_next)).sum()).backward()
    return (
        hn_t.detach().numpy(),
        cn_t.detach().numpy(),
        xt.grad.numpy(),
        ht.grad.numpy(),
        ct.grad.numpy(),
        cell.weight_ih.grad.numpy().T,
        cell.weight_hh.grad.numpy().T,
        cell.bias_ih.grad.numpy(),
    )


def _torch_lstm_state_norms(xs, h0, c0, W_x, W_h, b, dh_last, dc_last):
    T = xs.shape[1]
    cell = _make_torch_lstm_cell(W_x, W_h, b)
    h = _torch_f64(h0, requires_grad=True)
    c = _torch_f64(c0, requires_grad=True)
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
    exp_h = np.array([torch.linalg.vector_norm(s.grad).item() for s in reversed(hs)], dtype=np.float64)
    exp_c = np.array([torch.linalg.vector_norm(s.grad).item() for s in reversed(cs)], dtype=np.float64)
    return exp_h, exp_c


@case("worked example: one LSTM step forward and backward vs numeric_grad and PyTorch", public=True)
def worked_example(ctx):
    bp = ctx.solution
    x = np.array([[0.5, -1.0]], dtype=np.float64)
    h_prev = np.array([[0.2, -0.4]], dtype=np.float64)
    c_prev = np.array([[0.6, -0.8]], dtype=np.float64)
    W_x = np.array(
        [
            [0.4, -0.2, 0.5, 0.1, -0.3, 0.6, 0.2, -0.5],
            [-0.1, 0.3, -0.4, 0.2, 0.5, -0.2, -0.3, 0.4],
        ],
        dtype=np.float64,
    )
    W_h = np.array(
        [
            [0.2, 0.1, -0.3, 0.4, 0.2, -0.1, 0.5, -0.2],
            [-0.5, 0.3, 0.2, -0.1, -0.4, 0.2, -0.2, 0.3],
        ],
        dtype=np.float64,
    )
    b = np.array([0.0, 0.1, 1.0, 1.0, 0.0, -0.1, 0.2, -0.2], dtype=np.float64)
    dh_next = np.array([[1.0, -0.5]], dtype=np.float64)
    dc_next = np.array([[0.3, 0.7]], dtype=np.float64)

    h_next, c_next, cache = bp.lstm_step_forward(x, h_prev, c_prev, W_x, W_h, b)
    dx, dh_prev, dc_prev, dW_x, dW_h, db = bp.lstm_step_backward(dh_next, dc_next, cache)

    expected = _torch_lstm_step(x, h_prev, c_prev, W_x, W_h, b, dh_next, dc_next)
    names = ["h_next", "c_next", "dx", "dh_prev", "dc_prev", "dW_x", "dW_h", "db"]
    got = [h_next, c_next, dx, dh_prev, dc_prev, dW_x, dW_h, db]
    for name, g_arr, e_arr in zip(names, got, expected, strict=True):
        _check_f64(g_arr, e_arr.shape, f"worked {name}")
        check.allclose(g_arr, e_arr, rtol=LSTM_RTOL, atol=LSTM_ATOL, label=f"worked {name}")

    def scalar_obj(x_, h_, c_, Wx_, Wh_, b_):
        hn, cn, _ = bp.lstm_step_forward(x_, h_, c_, Wx_, Wh_, b_)
        return float(np.sum(hn * dh_next) + np.sum(cn * dc_next))

    for name, arr, grad, fn in [
        ("dx", x, dx, lambda z: scalar_obj(z, h_prev, c_prev, W_x, W_h, b)),
        ("dh_prev", h_prev, dh_prev, lambda z: scalar_obj(x, z, c_prev, W_x, W_h, b)),
        ("dc_prev", c_prev, dc_prev, lambda z: scalar_obj(x, h_prev, z, W_x, W_h, b)),
        ("dW_x", W_x, dW_x, lambda z: scalar_obj(x, h_prev, c_prev, z, W_h, b)),
        ("dW_h", W_h, dW_h, lambda z: scalar_obj(x, h_prev, c_prev, W_x, z, b)),
        ("db", b, db, lambda z: scalar_obj(x, h_prev, c_prev, W_x, W_h, z)),
    ]:
        ok, err = bp.check_grad(fn, arr, grad, tol=GRAD_TOL)
        check.that(ok, f"worked numeric_grad check failed for {name}: rel_error={err:.3e}")


@case("sigmoid matches torch.sigmoid without overflow warnings at +-1000", public=True)
def sigmoid_accuracy_and_stability(ctx):
    bp = ctx.solution
    x = np.array([-1000.0, -50.0, -1.0, 0.0, 1.0, 50.0, 1000.0], dtype=np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = bp.sigmoid(x)
    _check_f64(got, x.shape, "sigmoid extreme")
    check.finite(got, label="sigmoid extreme")
    expected = torch.sigmoid(_torch_f64(x)).numpy()
    check.allclose(got, expected, rtol=SIG_RTOL, atol=SIG_ATOL, label="sigmoid extreme vs torch")

    # Scalar 0-d input
    s0 = bp.sigmoid(0.0)
    _check_f64(s0, (), "sigmoid scalar 0.0")
    check.allclose(s0, np.array(0.5), rtol=SIG_RTOL, atol=SIG_ATOL, label="sigmoid(0.0)")

    # float32 and Python list inputs
    x32 = np.array([-10.0, 0.0, 10.0], dtype=np.float32)
    g32 = bp.sigmoid(x32)
    _check_f64(g32, (3,), "sigmoid float32")
    check.allclose(
        g32, torch.sigmoid(_torch_f64(x32)).numpy(), rtol=SIG_RTOL, atol=SIG_ATOL, label="sigmoid float32"
    )
    g_list = bp.sigmoid([[-2.0, 3.0]])
    _check_f64(g_list, (1, 2), "sigmoid list")
    check.allclose(
        g_list,
        torch.sigmoid(_torch_f64([[-2.0, 3.0]])).numpy(),
        rtol=SIG_RTOL,
        atol=SIG_ATOL,
        label="sigmoid list",
    )


def _check_lstm_step_numeric(bp, x, h_prev, c_prev, W_x, W_h, b, dh_next, dc_next, grads, tag):
    dx, dh_prev, dc_prev, dW_x, dW_h, db = grads

    def scalar_obj(x_, h_, c_, Wx_, Wh_, b_):
        hn, cn, _ = bp.lstm_step_forward(x_, h_, c_, Wx_, Wh_, b_)
        return float(np.sum(hn * dh_next) + np.sum(cn * dc_next))

    for name, arr, grad, fn in [
        ("dx", x, dx, lambda z: scalar_obj(z, h_prev, c_prev, W_x, W_h, b)),
        ("dh_prev", h_prev, dh_prev, lambda z: scalar_obj(x, z, c_prev, W_x, W_h, b)),
        ("dc_prev", c_prev, dc_prev, lambda z: scalar_obj(x, h_prev, z, W_x, W_h, b)),
        ("dW_x", W_x, dW_x, lambda z: scalar_obj(x, h_prev, c_prev, z, W_h, b)),
        ("dW_h", W_h, dW_h, lambda z: scalar_obj(x, h_prev, c_prev, W_x, z, b)),
        ("db", b, db, lambda z: scalar_obj(x, h_prev, c_prev, W_x, W_h, z)),
    ]:
        ok, err = bp.check_grad(fn, arr, grad, tol=GRAD_TOL)
        check.that(ok, f"{tag} numeric_grad failed for {name}: rel_error={err:.3e}")


@case("lstm_step_forward and backward match numeric_grad and PyTorch across shapes and cache reuse", public=True)
def lstm_step_matches_numeric_and_torch(ctx):
    bp = ctx.solution
    rng = ctx.rng
    for B, D, H in [(1, 4, 6), (4, 5, 7), (2, 7, 3)]:
        x = rng.normal(scale=0.5, size=(B, D))
        h_prev = rng.normal(scale=0.5, size=(B, H))
        c_prev = rng.normal(scale=0.5, size=(B, H))
        W_x = rng.normal(scale=0.35, size=(D, 4 * H))
        W_h = rng.normal(scale=0.35, size=(H, 4 * H))
        b = rng.normal(scale=0.3, size=(4 * H,))
        dh_next = rng.normal(size=(B, H))
        dc_next = rng.normal(size=(B, H))

        h_next, c_next, cache = bp.lstm_step_forward(x, h_prev, c_prev, W_x, W_h, b)
        bwd_first = bp.lstm_step_backward(dh_next, dc_next, cache)
        dx, dh_prev, dc_prev, dW_x, dW_h, db = bwd_first

        exp = _torch_lstm_step(x, h_prev, c_prev, W_x, W_h, b, dh_next, dc_next)
        names = ["h_next", "c_next", "dx", "dh_prev", "dc_prev", "dW_x", "dW_h", "db"]
        got = [h_next, c_next, dx, dh_prev, dc_prev, dW_x, dW_h, db]
        for name, g_arr, e_arr in zip(names, got, exp, strict=True):
            _check_f64(g_arr, e_arr.shape, f"({B},{D},{H}) {name}")
            check.allclose(
                g_arr, e_arr, rtol=LSTM_RTOL, atol=LSTM_ATOL, label=f"({B},{D},{H}) {name} vs torch"
            )

        _check_lstm_step_numeric(
            bp, x, h_prev, c_prev, W_x, W_h, b, dh_next, dc_next, bwd_first, f"({B},{D},{H})"
        )

        # Boundary checks: dc_next = 0 (isolates dh_next -> dc_total) and dh_next = 0 (isolates dc_next)
        saved_first = [arr.copy() for arr in (dx, dh_prev, dc_prev, dW_x, dW_h, db)]
        for tag, dh_in, dc_in in [
            ("dc_next=0", dh_next, np.zeros_like(dc_next)),
            ("dh_next=0", np.zeros_like(dh_next), dc_next),
        ]:
            g_bwd = bp.lstm_step_backward(dh_in, dc_in, cache)
            e_bwd = _torch_lstm_step(x, h_prev, c_prev, W_x, W_h, b, dh_in, dc_in)[2:]
            for name, g_arr, e_arr in zip(names[2:], g_bwd, e_bwd, strict=True):
                check.allclose(
                    g_arr,
                    e_arr,
                    rtol=LSTM_RTOL,
                    atol=LSTM_ATOL,
                    label=f"({B},{D},{H}) {tag} {name}",
                )

        # Cache reuse: re-running with original (dh_next, dc_next) reproduces exact saved copies
        repeat = bp.lstm_step_backward(dh_next, dc_next, cache)
        for name, r_arr, s_arr in zip(names[2:], repeat, saved_first, strict=True):
            check.allclose(
                r_arr,
                s_arr,
                rtol=0.0,
                atol=0.0,
                label=f"cache reuse ({B},{D},{H}) {name} changed on repeat backward call",
            )


@case("lstm_state_grad_norms matches PyTorch and preserves cell gradient over 50 steps", public=True)
def lstm_state_grad_norms_vs_torch_and_cell_highway(ctx):
    bp = ctx.solution
    rng = ctx.rng
    for B, T, D, H in [(2, 6, 4, 5), (1, 1, 3, 4)]:
        xs = rng.normal(size=(B, T, D))
        h0 = rng.normal(size=(B, H))
        c0 = rng.normal(size=(B, H))
        W_x = rng.normal(size=(D, 4 * H))
        W_h = rng.normal(size=(H, 4 * H))
        b = rng.normal(size=(4 * H,))
        dh_last = rng.normal(size=(B, H))
        dc_last = rng.normal(size=(B, H))

        h_norms, c_norms = bp.lstm_state_grad_norms(xs, h0, c0, W_x, W_h, b, dh_last, dc_last)
        _check_f64(h_norms, (T + 1,), f"h_norms ({B},{T},{D},{H})")
        _check_f64(c_norms, (T + 1,), f"c_norms ({B},{T},{D},{H})")
        exp_h, exp_c = _torch_lstm_state_norms(xs, h0, c0, W_x, W_h, b, dh_last, dc_last)
        check.allclose(
            h_norms, exp_h, rtol=LSTM_RTOL, atol=LSTM_ATOL, label=f"h_norms ({B},{T}) vs torch"
        )
        check.allclose(
            c_norms, exp_c, rtol=LSTM_RTOL, atol=LSTM_ATOL, label=f"c_norms ({B},{T}) vs torch"
        )

    # 50-step cell-highway experiment: b_f = +5.0 keeps cell gradient alive vs b_f = -5.0 vanishing
    H_big, D_big, T_big = 32, 8, 50
    xs_b = rng.normal(0.0, 0.2, size=(1, T_big, D_big))
    h0_b = np.zeros((1, H_big), dtype=np.float64)
    c0_b = np.zeros((1, H_big), dtype=np.float64)
    Wx_b = rng.normal(0.0, 0.05, size=(D_big, 4 * H_big))
    Wh_b = rng.normal(0.0, 0.05, size=(H_big, 4 * H_big))
    dh_b = np.zeros((1, H_big), dtype=np.float64)
    dc_b = rng.normal(size=(1, H_big))
    dc_b /= np.linalg.norm(dc_b)

    b_open = np.zeros(4 * H_big, dtype=np.float64)
    b_open[H_big : 2 * H_big] = 5.0
    h_open, c_open = bp.lstm_state_grad_norms(xs_b, h0_b, c0_b, Wx_b, Wh_b, b_open, dh_b, dc_b)
    check.allclose(np.array(h_open[0]), np.array(0.0), rtol=0.0, atol=1e-12, label="h_open[0] == 0")
    check.allclose(
        np.array(c_open[0]), np.array(1.0), rtol=SIG_RTOL, atol=SIG_ATOL, label="c_open[0] == 1"
    )
    check.that(
        c_open[-1] > 0.5,
        f"with forget bias b_f=5.0, c_norms[50] should stay above 0.5, got {c_open[-1]:.3e}",
    )

    b_closed = np.zeros(4 * H_big, dtype=np.float64)
    b_closed[H_big : 2 * H_big] = -5.0
    _, c_closed = bp.lstm_state_grad_norms(xs_b, h0_b, c0_b, Wx_b, Wh_b, b_closed, dh_b, dc_b)
    check.allclose(
        np.array(c_closed[0]), np.array(1.0), rtol=SIG_RTOL, atol=SIG_ATOL, label="c_closed[0] == 1"
    )
    check.that(
        c_closed[-1] < 1e-12,
        f"with forget bias b_f=-5.0, c_norms[50] should vanish below 1e-12, got {c_closed[-1]:.3e}",
    )


@case("ValueError on invalid ndims or incompatible shapes", public=True)
def validation_errors(ctx):
    bp = ctx.solution
    B, D, H = 2, 3, 4
    x = np.ones((B, D), dtype=np.float64)
    h = np.ones((B, H), dtype=np.float64)
    c = np.ones((B, H), dtype=np.float64)
    Wx = np.ones((D, 4 * H), dtype=np.float64)
    Wh = np.ones((H, 4 * H), dtype=np.float64)
    b = np.ones((4 * H,), dtype=np.float64)

    # lstm_step_forward rank and shape errors
    check.raises(
        ValueError, bp.lstm_step_forward, np.ones((D,)), h, c, Wx, Wh, b, label="1-D x"
    )
    check.raises(
        ValueError, bp.lstm_step_forward, x, np.ones((H,)), c, Wx, Wh, b, label="1-D h_prev"
    )
    check.raises(
        ValueError, bp.lstm_step_forward, x, h, np.ones((H,)), Wx, Wh, b, label="1-D c_prev"
    )
    check.raises(
        ValueError, bp.lstm_step_forward, x, h, c, Wx, Wh, np.ones((1, 4 * H)), label="2-D b"
    )
    check.raises(
        ValueError, bp.lstm_step_forward, x, np.ones((B + 1, H)), c, Wx, Wh, b, label="h batch"
    )
    check.raises(
        ValueError, bp.lstm_step_forward, x, np.ones((1, H)), c, Wx, Wh, b, label="broadcastable h_prev (1, H)"
    )
    check.raises(
        ValueError, bp.lstm_step_forward, x, h, np.ones((1, H)), Wx, Wh, b, label="broadcastable c_prev (1, H)"
    )
    check.raises(
        ValueError, bp.lstm_step_forward, x, h, np.ones((B, H + 1)), Wx, Wh, b, label="c hidden"
    )
    check.raises(
        ValueError, bp.lstm_step_forward, x, h, c, np.ones((D + 1, 4 * H)), Wh, b, label="W_x D"
    )
    check.raises(
        ValueError, bp.lstm_step_forward, x, h, c, np.ones((D, 3 * H)), Wh, b, label="W_x 4H"
    )
    check.raises(
        ValueError, bp.lstm_step_forward, x, h, c, Wx, np.ones((H, 3 * H)), b, label="W_h 4H"
    )
    check.raises(
        ValueError, bp.lstm_step_forward, x, h, c, Wx, Wh, np.ones((3 * H,)), label="b length"
    )
    check.raises(
        ValueError, bp.lstm_step_forward, x, h, c, Wx, Wh, np.ones((1,)), label="broadcastable b (1,)"
    )

    # lstm_step_backward shape errors
    _, _, cache = bp.lstm_step_forward(x, h, c, Wx, Wh, b)
    check.raises(
        ValueError, bp.lstm_step_backward, np.ones((B, H + 1)), c, cache, label="dh_next shape"
    )
    check.raises(
        ValueError, bp.lstm_step_backward, np.ones((1, H)), c, cache, label="broadcastable dh_next (1, H)"
    )
    check.raises(
        ValueError, bp.lstm_step_backward, h, np.ones((1, H)), cache, label="dc_next shape"
    )

    # lstm_state_grad_norms errors
    xs = np.ones((B, 5, D), dtype=np.float64)
    check.raises(
        ValueError, bp.lstm_state_grad_norms, x, h, c, Wx, Wh, b, h, c, label="2-D xs"
    )
    check.raises(
        ValueError,
        bp.lstm_state_grad_norms,
        np.ones((0, 5, D)),
        np.ones((0, H)),
        np.ones((0, H)),
        Wx,
        Wh,
        b,
        np.ones((0, H)),
        np.ones((0, H)),
        label="empty B=0 xs",
    )
    check.raises(
        ValueError,
        bp.lstm_state_grad_norms,
        np.ones((B, 0, D)),
        h,
        c,
        Wx,
        Wh,
        b,
        h,
        c,
        label="empty T=0 xs",
    )
    check.raises(
        ValueError,
        bp.lstm_state_grad_norms,
        xs,
        h,
        c,
        Wx,
        Wh,
        b,
        np.ones((B, H + 1)),
        c,
        label="dh_last shape",
    )
    check.raises(
        ValueError,
        bp.lstm_state_grad_norms,
        xs,
        h,
        c,
        Wx,
        Wh,
        b,
        h,
        np.ones((1, H)),
        label="dc_last shape",
    )


@case("float32 arrays and Python-list inputs promote cleanly to float64")
def dtypes_and_arraylike_inputs(ctx):
    bp = ctx.solution
    rng = ctx.rng
    B, D, H = 2, 3, 4
    x = rng.normal(scale=0.5, size=(B, D)).astype(np.float32)
    h = rng.normal(scale=0.5, size=(B, H)).astype(np.float32)
    c = rng.normal(scale=0.5, size=(B, H)).astype(np.float32)
    Wx = rng.normal(scale=0.4, size=(D, 4 * H)).astype(np.float32)
    Wh = rng.normal(scale=0.4, size=(H, 4 * H)).astype(np.float32)
    b = rng.normal(scale=0.3, size=(4 * H,)).astype(np.float32)
    dh = rng.normal(size=(B, H)).astype(np.float32)
    dc = rng.normal(size=(B, H)).astype(np.float32)

    exp = _torch_lstm_step(x, h, c, Wx, Wh, b, dh, dc)
    names = ["h_next", "c_next", "dx", "dh_prev", "dc_prev", "dW_x", "dW_h", "db"]
    for tag, inputs in [
        ("float32", (x, h, c, Wx, Wh, b, dh, dc)),
        ("Python lists", tuple(a.tolist() for a in (x, h, c, Wx, Wh, b, dh, dc))),
    ]:
        hn, cn, cache = bp.lstm_step_forward(*inputs[:6])
        bwd = bp.lstm_step_backward(inputs[6], inputs[7], cache)
        for name, g_arr, e_arr in zip(names, [hn, cn, *bwd], exp, strict=True):
            _check_f64(g_arr, e_arr.shape, f"{tag} {name}")
            check.allclose(g_arr, e_arr, rtol=LSTM_RTOL, atol=LSTM_ATOL, label=f"{tag} {name}")


@case("random non-square LSTM steps and unrolled state norms match PyTorch")
def random_lstm_step_and_norms_property(ctx):
    bp = ctx.solution
    shape_pool = [(2, 4, 3, 5), (3, 5, 4, 6), (1, 6, 5, 3)]

    def prop(rng):
        B, T, D, H = shape_pool[int(rng.integers(0, len(shape_pool)))]
        xs = rng.normal(scale=0.5, size=(B, T, D))
        h0 = rng.normal(scale=0.5, size=(B, H))
        c0 = rng.normal(scale=0.5, size=(B, H))
        Wx = rng.normal(scale=0.3, size=(D, 4 * H))
        Wh = rng.normal(scale=0.3, size=(H, 4 * H))
        b = rng.normal(scale=0.3, size=(4 * H,))
        dh_last = rng.normal(size=(B, H))
        dc_last = rng.normal(size=(B, H))

        hn, cn, cache = bp.lstm_step_forward(xs[:, 0], h0, c0, Wx, Wh, b)
        bwd = bp.lstm_step_backward(dh_last, dc_last, cache)
        exp_step = _torch_lstm_step(xs[:, 0], h0, c0, Wx, Wh, b, dh_last, dc_last)
        for idx, (g_arr, e_arr) in enumerate(zip([hn, cn, *bwd], exp_step, strict=True)):
            check.allclose(
                g_arr, e_arr, rtol=LSTM_RTOL, atol=LSTM_ATOL, label=f"random step out[{idx}]"
            )

        h_norms, c_norms = bp.lstm_state_grad_norms(xs, h0, c0, Wx, Wh, b, dh_last, dc_last)
        exp_h, exp_c = _torch_lstm_state_norms(xs, h0, c0, Wx, Wh, b, dh_last, dc_last)
        check.allclose(h_norms, exp_h, rtol=LSTM_RTOL, atol=LSTM_ATOL, label="random h_norms")
        check.allclose(c_norms, exp_c, rtol=LSTM_RTOL, atol=LSTM_ATOL, label="random c_norms")

    check.forall(prop, trials=6)

"""Tests for nabla-gated-cells, the final milestone of the chain `nabla`."""

import math
import random

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

import dyad as dd
from learnai.judge import case, check
from learnai.kit import dyadcheck as dc


def _assert_close_torch(got, expected_torch, label, *, rtol=1e-9, atol=1e-9):
    """Compare a nabla.Tensor against a torch.Tensor."""
    check.that(got is not None, f"{label}: expected a Tensor, got None")
    check.equal(got.shape, tuple(expected_torch.shape), label=f"{label} shape")
    got_arr = np.asarray(got.tolist(), dtype=np.float64)
    exp_arr = expected_torch.detach().cpu().numpy().astype(np.float64)
    check.allclose(got_arr, exp_arr, rtol=rtol, atol=atol, label=label)


def _copy_cell_to_torch(cell_nb, cell_pt, bias=True, dtype=torch.float64):
    with torch.no_grad():
        cell_pt.weight_ih.copy_(torch.tensor(cell_nb.weight_ih.tolist(), dtype=dtype))
        cell_pt.weight_hh.copy_(torch.tensor(cell_nb.weight_hh.tolist(), dtype=dtype))
        if bias:
            cell_pt.bias_ih.copy_(torch.tensor(cell_nb.bias_ih.tolist(), dtype=dtype))
            cell_pt.bias_hh.copy_(torch.tensor(cell_nb.bias_hh.tolist(), dtype=dtype))


@case("GRUCell forward and backward parity vs PyTorch (bias=True/False, hx=None and provided)", public=True)
def gru_cell_parity(ctx):
    nb = ctx.solution
    D, H = 3, 4

    x_raw = [[0.5, -0.3, 0.8], [-0.2, 0.7, -0.4]]
    h_raw = [[0.1, -0.2, 0.3, -0.1], [0.4, 0.0, -0.5, 0.2]]

    for bias in (True, False):
        gru_nb = nb.GRUCell(D, H, bias=bias, generator=random.Random(21), dtype=dd.float64)
        gru_same = nb.GRUCell(D, H, bias=bias, generator=random.Random(21), dtype=dd.float64)
        gru_diff = nb.GRUCell(D, H, bias=bias, generator=random.Random(22), dtype=dd.float64)
        gru_pt = nn.GRUCell(D, H, bias=bias, dtype=torch.float64)
        check.equal(gru_nb.input_size, D, label="GRUCell.input_size")
        check.equal(gru_nb.hidden_size, H, label="GRUCell.hidden_size")
        check.equal(gru_nb.weight_ih.shape, (3 * H, D), label="GRUCell.weight_ih shape")
        check.equal(gru_nb.weight_hh.shape, (3 * H, H), label="GRUCell.weight_hh shape")
        bound = 1.0 / math.sqrt(H)
        w_vals = [v for row in gru_nb.weight_ih.tolist() for v in row] + [
            v for row in gru_nb.weight_hh.tolist() for v in row
        ]
        check.that(all(-bound <= v <= bound for v in w_vals), "GRUCell weights within [-1/sqrt(H), 1/sqrt(H)]")
        check.that(max(abs(v) for v in w_vals) > 0.1, "GRUCell weights must span [-1/sqrt(H), 1/sqrt(H)]")
        _assert_close_torch(
            gru_nb.weight_ih,
            torch.tensor(gru_same.weight_ih.tolist(), dtype=torch.float64),
            f"GRUCell(bias={bias}) generator determinism",
        )
        check.that(
            gru_nb.weight_ih.tolist() != gru_diff.weight_ih.tolist(),
            f"GRUCell(bias={bias}) weights must vary across generator seeds",
        )
        if bias:
            check.equal(gru_nb.bias_ih.shape, (3 * H,), label="GRUCell.bias_ih shape")
            check.equal(gru_nb.bias_hh.shape, (3 * H,), label="GRUCell.bias_hh shape")
            b_vals = gru_nb.bias_ih.tolist() + gru_nb.bias_hh.tolist()
            check.that(all(-bound <= v <= bound for v in b_vals), "GRUCell biases within [-1/sqrt(H), 1/sqrt(H)]")
        else:
            check.that(gru_nb.bias_ih is None and gru_nb.bias_hh is None, "GRUCell(bias=False) biases must be None")
        _copy_cell_to_torch(gru_nb, gru_pt, bias=bias)

        # Provided hx.
        x_nb = nb.tensor(x_raw, dtype=dd.float64, requires_grad=True)
        h_nb = nb.tensor(h_raw, dtype=dd.float64, requires_grad=True)
        x_pt = torch.tensor(x_raw, dtype=torch.float64, requires_grad=True)
        h_pt = torch.tensor(h_raw, dtype=torch.float64, requires_grad=True)
        out_nb = gru_nb(x_nb, h_nb)
        out_pt = gru_pt(x_pt, h_pt)
        _assert_close_torch(out_nb, out_pt, f"GRUCell(bias={bias}) forward")
        (out_nb ** 2).sum().backward()
        (out_pt ** 2).sum().backward()
        _assert_close_torch(x_nb.grad, x_pt.grad, f"GRUCell(bias={bias}) dx")
        _assert_close_torch(h_nb.grad, h_pt.grad, f"GRUCell(bias={bias}) dh")
        _assert_close_torch(gru_nb.weight_ih.grad, gru_pt.weight_ih.grad, f"GRUCell(bias={bias}) dW_ih")
        _assert_close_torch(gru_nb.weight_hh.grad, gru_pt.weight_hh.grad, f"GRUCell(bias={bias}) dW_hh")
        if bias:
            _assert_close_torch(gru_nb.bias_ih.grad, gru_pt.bias_ih.grad, f"GRUCell(bias={bias}) db_ih")
            _assert_close_torch(gru_nb.bias_hh.grad, gru_pt.bias_hh.grad, f"GRUCell(bias={bias}) db_hh")

        # Default hx=None.
        gru_nb.zero_grad()
        gru_pt.zero_grad()
        x0_nb = nb.tensor(x_raw, dtype=dd.float64, requires_grad=True)
        x0_pt = torch.tensor(x_raw, dtype=torch.float64, requires_grad=True)
        o0_nb = gru_nb(x0_nb)
        o0_pt = gru_pt(x0_pt)
        _assert_close_torch(o0_nb, o0_pt, f"GRUCell(bias={bias}, hx=None) forward")
        (o0_nb ** 2).sum().backward()
        (o0_pt ** 2).sum().backward()
        _assert_close_torch(x0_nb.grad, x0_pt.grad, f"GRUCell(bias={bias}, hx=None) dx")


@case("LSTMCell forward and backward parity vs PyTorch (bias=True/False, hx=None and provided)", public=True)
def lstm_cell_parity(ctx):
    nb = ctx.solution
    D, H = 3, 4

    x_raw = [[0.5, -0.3, 0.8], [-0.2, 0.7, -0.4]]
    h_raw = [[0.1, -0.2, 0.3, -0.1], [0.4, 0.0, -0.5, 0.2]]
    c_raw = [[-0.3, 0.2, 0.1, 0.5], [-0.1, 0.4, -0.2, 0.3]]

    for bias in (True, False):
        lstm_nb = nb.LSTMCell(D, H, bias=bias, generator=random.Random(29), dtype=dd.float64)
        lstm_same = nb.LSTMCell(D, H, bias=bias, generator=random.Random(29), dtype=dd.float64)
        lstm_diff = nb.LSTMCell(D, H, bias=bias, generator=random.Random(30), dtype=dd.float64)
        lstm_pt = nn.LSTMCell(D, H, bias=bias, dtype=torch.float64)
        check.equal(lstm_nb.input_size, D, label="LSTMCell.input_size")
        check.equal(lstm_nb.hidden_size, H, label="LSTMCell.hidden_size")
        check.equal(lstm_nb.weight_ih.shape, (4 * H, D), label="LSTMCell.weight_ih shape")
        check.equal(lstm_nb.weight_hh.shape, (4 * H, H), label="LSTMCell.weight_hh shape")
        bound = 1.0 / math.sqrt(H)
        w_vals = [v for row in lstm_nb.weight_ih.tolist() for v in row] + [
            v for row in lstm_nb.weight_hh.tolist() for v in row
        ]
        check.that(all(-bound <= v <= bound for v in w_vals), "LSTMCell weights within [-1/sqrt(H), 1/sqrt(H)]")
        check.that(max(abs(v) for v in w_vals) > 0.1, "LSTMCell weights must span [-1/sqrt(H), 1/sqrt(H)]")
        _assert_close_torch(
            lstm_nb.weight_ih,
            torch.tensor(lstm_same.weight_ih.tolist(), dtype=torch.float64),
            f"LSTMCell(bias={bias}) generator determinism",
        )
        check.that(
            lstm_nb.weight_ih.tolist() != lstm_diff.weight_ih.tolist(),
            f"LSTMCell(bias={bias}) weights must vary across generator seeds",
        )
        if bias:
            check.equal(lstm_nb.bias_ih.shape, (4 * H,), label="LSTMCell.bias_ih shape")
            check.equal(lstm_nb.bias_hh.shape, (4 * H,), label="LSTMCell.bias_hh shape")
            b_vals = lstm_nb.bias_ih.tolist() + lstm_nb.bias_hh.tolist()
            check.that(all(-bound <= v <= bound for v in b_vals), "LSTMCell biases within [-1/sqrt(H), 1/sqrt(H)]")
        else:
            check.that(lstm_nb.bias_ih is None and lstm_nb.bias_hh is None, "LSTMCell(bias=False) biases must be None")
        _copy_cell_to_torch(lstm_nb, lstm_pt, bias=bias)

        x_nb = nb.tensor(x_raw, dtype=dd.float64, requires_grad=True)
        h_nb = nb.tensor(h_raw, dtype=dd.float64, requires_grad=True)
        c_nb = nb.tensor(c_raw, dtype=dd.float64, requires_grad=True)
        x_pt = torch.tensor(x_raw, dtype=torch.float64, requires_grad=True)
        h_pt = torch.tensor(h_raw, dtype=torch.float64, requires_grad=True)
        c_pt = torch.tensor(c_raw, dtype=torch.float64, requires_grad=True)

        hn_nb, cn_nb = lstm_nb(x_nb, (h_nb, c_nb))
        hn_pt, cn_pt = lstm_pt(x_pt, (h_pt, c_pt))
        _assert_close_torch(hn_nb, hn_pt, f"LSTMCell(bias={bias}) h_next")
        _assert_close_torch(cn_nb, cn_pt, f"LSTMCell(bias={bias}) c_next")

        ((hn_nb ** 2).sum() + (cn_nb * 0.5).sum()).backward()
        ((hn_pt ** 2).sum() + (cn_pt * 0.5).sum()).backward()
        _assert_close_torch(x_nb.grad, x_pt.grad, f"LSTMCell(bias={bias}) dx")
        _assert_close_torch(h_nb.grad, h_pt.grad, f"LSTMCell(bias={bias}) dh")
        _assert_close_torch(c_nb.grad, c_pt.grad, f"LSTMCell(bias={bias}) dc")
        _assert_close_torch(lstm_nb.weight_ih.grad, lstm_pt.weight_ih.grad, f"LSTMCell(bias={bias}) dW_ih")
        _assert_close_torch(lstm_nb.weight_hh.grad, lstm_pt.weight_hh.grad, f"LSTMCell(bias={bias}) dW_hh")
        if bias:
            _assert_close_torch(lstm_nb.bias_ih.grad, lstm_pt.bias_ih.grad, f"LSTMCell(bias={bias}) db_ih")
            _assert_close_torch(lstm_nb.bias_hh.grad, lstm_pt.bias_hh.grad, f"LSTMCell(bias={bias}) db_hh")

        # Default hx=None (forward + backward).
        lstm_nb.zero_grad()
        lstm_pt.zero_grad()
        x0_nb = nb.tensor(x_raw, dtype=dd.float64, requires_grad=True)
        x0_pt = torch.tensor(x_raw, dtype=torch.float64, requires_grad=True)
        hn0_nb, cn0_nb = lstm_nb(x0_nb)
        hn0_pt, cn0_pt = lstm_pt(x0_pt)
        _assert_close_torch(hn0_nb, hn0_pt, f"LSTMCell(bias={bias}, hx=None) h_next")
        _assert_close_torch(cn0_nb, cn0_pt, f"LSTMCell(bias={bias}, hx=None) c_next")
        ((hn0_nb ** 2).sum() + (cn0_nb * 0.5).sum()).backward()
        ((hn0_pt ** 2).sum() + (cn0_pt * 0.5).sum()).backward()
        _assert_close_torch(x0_nb.grad, x0_pt.grad, f"LSTMCell(bias={bias}, hx=None) dx")
        _assert_close_torch(lstm_nb.weight_ih.grad, lstm_pt.weight_ih.grad, f"LSTMCell(bias={bias}, hx=None) dW_ih")
        _assert_close_torch(lstm_nb.weight_hh.grad, lstm_pt.weight_hh.grad, f"LSTMCell(bias={bias}, hx=None) dW_hh")
        if bias:
            _assert_close_torch(lstm_nb.bias_ih.grad, lstm_pt.bias_ih.grad, f"LSTMCell(bias={bias}, hx=None) db_ih")
            _assert_close_torch(lstm_nb.bias_hh.grad, lstm_pt.bias_hh.grad, f"LSTMCell(bias={bias}, hx=None) db_hh")


@case("train_gated_lm validates cell_type and drives loss down for both GRU and LSTM", public=True)
def train_gated_lm_gru_and_lstm(ctx):
    nb = ctx.solution

    tokens = nb.tensor([[0, 1, 2, 3]], dtype=dd.int64)
    targets = nb.tensor([[1, 2, 3, 0]], dtype=dd.int64)
    check.raises(
        ValueError,
        lambda: nb.train_gated_lm("rnn", 4, 4, 6, tokens, targets, steps=1),
        label="invalid cell_type raises ValueError",
    )

    # steps=0 returns modules and empty losses.
    (e0, c0, h0), l0 = nb.train_gated_lm("gru", 4, 3, 5, tokens, targets, steps=0, generator=random.Random(1))
    check.that(isinstance(e0, nb.Embedding) and isinstance(c0, nb.GRUCell) and isinstance(h0, nb.Linear), "modules tuple types")
    check.equal(l0, [], label="steps=0 returns empty losses")

    # 20 steps of GRU and LSTM training drive loss below 0.05.
    (_, c_g, _), gru_losses = nb.train_gated_lm(
        "gru", 4, 4, 6, tokens, targets, steps=20, lr=0.08, generator=random.Random(5)
    )
    check.that(isinstance(c_g, nb.GRUCell), "gru cell_type must build GRUCell")
    check.equal(len(gru_losses), 20, label="gru losses length")
    check.that(
        gru_losses[-1] < gru_losses[0] * 0.1,
        f"GRU loss must drop sharply: {gru_losses[0]:.4f} -> {gru_losses[-1]:.4f}",
    )

    (_, c_l, _), lstm_losses = nb.train_gated_lm(
        "lstm", 4, 4, 6, tokens, targets, steps=20, lr=0.08, generator=random.Random(5)
    )
    check.that(isinstance(c_l, nb.LSTMCell), "lstm cell_type must build LSTMCell")
    check.equal(len(lstm_losses), 20, label="lstm losses length")
    check.that(
        lstm_losses[-1] < lstm_losses[0] * 0.1,
        f"LSTM loss must drop sharply: {lstm_losses[0]:.4f} -> {lstm_losses[-1]:.4f}",
    )


@case("gradcheck in float64 passes on GRUCell and LSTMCell with zero manual backward code", public=False)
def gated_cells_gradcheck(ctx):
    nb = ctx.solution
    rng = random.Random(ctx.seed)

    D, H = 2, 3
    x_raw = [[rng.uniform(-0.6, 0.6) for _ in range(D)] for _ in range(2)]
    h_raw = [[rng.uniform(-0.6, 0.6) for _ in range(H)] for _ in range(2)]
    c_raw = [[rng.uniform(-0.6, 0.6) for _ in range(H)] for _ in range(2)]

    gru = nb.GRUCell(D, H, generator=random.Random(3), dtype=dd.float64)
    xg = nb.tensor(x_raw, dtype=dd.float64, requires_grad=True)
    hg = nb.tensor(h_raw, dtype=dd.float64, requires_grad=True)
    check.that(
        nb.gradcheck(lambda a, b: (gru(a, b) ** 2).sum(), (xg, hg), eps=1e-6, rtol=1e-4, atol=1e-6),
        "GRUCell gradcheck failed on (x, hx)",
    )

    lstm = nb.LSTMCell(D, H, generator=random.Random(4), dtype=dd.float64)
    xl = nb.tensor(x_raw, dtype=dd.float64, requires_grad=True)
    hl = nb.tensor(h_raw, dtype=dd.float64, requires_grad=True)
    cl = nb.tensor(c_raw, dtype=dd.float64, requires_grad=True)

    def lstm_obj(a, b, c):
        hn, cn = lstm(a, (b, c))
        return (hn ** 2).sum() + (cn * 0.7).sum()

    check.that(
        nb.gradcheck(lstm_obj, (xl, hl, cl), eps=1e-6, rtol=1e-4, atol=1e-6),
        "LSTMCell gradcheck failed on (x, h, c)",
    )


@case("train_gated_lm matches PyTorch step-for-step for GRU and LSTM (including clipping and zero_grad)", public=False)
def train_gated_lm_step_for_step_parity(ctx):
    nb = ctx.solution
    V, D, H = 5, 3, 4
    tok_raw = [[0, 1, 2, 1, 3], [2, 4, 0, 3, 1]]
    tgt_raw = [[1, 2, 1, 3, 4], [4, 0, 3, 1, 2]]
    tokens_nb = dd.tensor(tok_raw, dtype=dd.int64)
    targets_nb = dd.tensor(tgt_raw, dtype=dd.int64)
    tokens_pt = torch.tensor(tok_raw, dtype=torch.long)
    targets_pt = torch.tensor(tgt_raw, dtype=torch.long)

    for cell_type in ("gru", "lstm"):
        # Capture initial weights via steps=0 with the same seed, then mirror in PyTorch.
        (e_init, c_init, h_init), _ = nb.train_gated_lm(
            cell_type, V, D, H, tokens_nb, targets_nb, steps=0, generator=random.Random(41)
        )
        emb_pt = nn.Embedding(V, D, dtype=torch.float64)
        cell_pt = nn.GRUCell(D, H, dtype=torch.float64) if cell_type == "gru" else nn.LSTMCell(D, H, dtype=torch.float64)
        head_pt = nn.Linear(H, V, dtype=torch.float64)
        with torch.no_grad():
            emb_pt.weight.copy_(torch.tensor(e_init.weight.tolist(), dtype=torch.float64))
            _copy_cell_to_torch(c_init, cell_pt, bias=True)
            head_pt.weight.copy_(torch.tensor(h_init.weight.tolist(), dtype=torch.float64))
            head_pt.bias.copy_(torch.tensor(h_init.bias.tolist(), dtype=torch.float64))

        _, losses_nb = nb.train_gated_lm(
            cell_type, V, D, H, tokens_nb, targets_nb, steps=4, lr=0.05, max_grad_norm=0.5, generator=random.Random(41)
        )

        pt_params = list(emb_pt.parameters()) + list(cell_pt.parameters()) + list(head_pt.parameters())
        opt_pt = torch.optim.Adam(pt_params, lr=0.05)
        losses_pt = []
        for _ in range(4):
            opt_pt.zero_grad()
            B, T = tokens_pt.shape
            state = (
                torch.zeros((B, H), dtype=torch.float64)
                if cell_type == "gru"
                else (torch.zeros((B, H), dtype=torch.float64), torch.zeros((B, H), dtype=torch.float64))
            )
            outs = []
            for t in range(T):
                state = cell_pt(emb_pt(tokens_pt[:, t]), state)
                h = state if cell_type == "gru" else state[0]
                outs.append(head_pt(h))
            loss_pt = F.cross_entropy(torch.stack(outs, dim=1).reshape(-1, V), targets_pt.reshape(-1))
            losses_pt.append(loss_pt.item())
            loss_pt.backward()
            torch.nn.utils.clip_grad_norm_(pt_params, max_norm=0.5)
            opt_pt.step()

        for step_idx, (ln, lp) in enumerate(zip(losses_nb, losses_pt)):
            check.that(
                math.isclose(ln, lp, rel_tol=1e-9, abs_tol=1e-9),
                f"train_gated_lm({cell_type}) step {step_idx} loss: expected {lp:.9f}, got {ln:.9f}",
            )

        # max_grad_norm=None disables clipping cleanly (must not crash) and differs from tight clipping.
        _, losses_noclip = nb.train_gated_lm(
            cell_type, V, D, H, tokens_nb, targets_nb, steps=3, lr=0.05, max_grad_norm=None, generator=random.Random(41)
        )
        check.equal(len(losses_noclip), 3, label=f"train_gated_lm({cell_type}, max_grad_norm=None) steps")
        check.that(
            math.isclose(losses_noclip[0], losses_nb[0], rel_tol=1e-9, abs_tol=1e-9),
            f"train_gated_lm({cell_type}, max_grad_norm=None) step 0 matches initial loss",
        )

        # max_grad_norm=0.0 clips all gradients to zero (must not be skipped as falsy), keeping loss constant.
        _, losses_zero = nb.train_gated_lm(
            cell_type, V, D, H, tokens_nb, targets_nb, steps=3, lr=0.05, max_grad_norm=0.0, generator=random.Random(41)
        )
        check.equal(len(losses_zero), 3, label=f"train_gated_lm({cell_type}, max_grad_norm=0.0) steps")
        for step_idx in range(1, 3):
            check.that(
                math.isclose(losses_zero[step_idx], losses_zero[0], rel_tol=1e-12, abs_tol=1e-12),
                f"train_gated_lm({cell_type}, max_grad_norm=0.0) step {step_idx} must not change loss "
                f"({losses_zero[0]:.9f} vs {losses_zero[step_idx]:.9f})",
            )


@case("GRUCell and LSTMCell float32 parity and opaque device execution", public=False)
def gated_cells_float32_and_opaque_device(ctx):
    nb = ctx.solution
    rng = random.Random(ctx.seed + 9)
    B, D, H = 2, 3, 4

    # Float32 forward + backward parity vs PyTorch (rtol=1e-5, atol=1e-6).
    x_raw = [[rng.uniform(-0.8, 0.8) for _ in range(D)] for _ in range(B)]
    h_raw = [[rng.uniform(-0.8, 0.8) for _ in range(H)] for _ in range(B)]
    c_raw = [[rng.uniform(-0.8, 0.8) for _ in range(H)] for _ in range(B)]

    gru_nb = nb.GRUCell(D, H, generator=random.Random(10), dtype=dd.float32)
    gru_pt = nn.GRUCell(D, H, dtype=torch.float32)
    _copy_cell_to_torch(gru_nb, gru_pt, bias=True, dtype=torch.float32)
    xg_nb = nb.tensor(x_raw, dtype=dd.float32, requires_grad=True)
    hg_nb = nb.tensor(h_raw, dtype=dd.float32, requires_grad=True)
    xg_pt = torch.tensor(x_raw, dtype=torch.float32, requires_grad=True)
    hg_pt = torch.tensor(h_raw, dtype=torch.float32, requires_grad=True)
    y_nb = gru_nb(xg_nb, hg_nb)
    y_pt = gru_pt(xg_pt, hg_pt)
    _assert_close_torch(y_nb, y_pt, "GRUCell float32 forward", rtol=1e-5, atol=1e-6)
    (y_nb ** 2).sum().backward()
    (y_pt ** 2).sum().backward()
    _assert_close_torch(xg_nb.grad, xg_pt.grad, "GRUCell float32 dx", rtol=1e-5, atol=1e-6)
    _assert_close_torch(hg_nb.grad, hg_pt.grad, "GRUCell float32 dh", rtol=1e-5, atol=1e-6)
    _assert_close_torch(gru_nb.weight_ih.grad, gru_pt.weight_ih.grad, "GRUCell float32 dW_ih", rtol=1e-5, atol=1e-6)
    _assert_close_torch(gru_nb.weight_hh.grad, gru_pt.weight_hh.grad, "GRUCell float32 dW_hh", rtol=1e-5, atol=1e-6)
    _assert_close_torch(gru_nb.bias_ih.grad, gru_pt.bias_ih.grad, "GRUCell float32 db_ih", rtol=1e-5, atol=1e-6)
    _assert_close_torch(gru_nb.bias_hh.grad, gru_pt.bias_hh.grad, "GRUCell float32 db_hh", rtol=1e-5, atol=1e-6)

    lstm_nb = nb.LSTMCell(D, H, generator=random.Random(12), dtype=dd.float32)
    lstm_pt = nn.LSTMCell(D, H, dtype=torch.float32)
    _copy_cell_to_torch(lstm_nb, lstm_pt, bias=True, dtype=torch.float32)
    xl_nb = nb.tensor(x_raw, dtype=dd.float32, requires_grad=True)
    hl_nb = nb.tensor(h_raw, dtype=dd.float32, requires_grad=True)
    cl_nb = nb.tensor(c_raw, dtype=dd.float32, requires_grad=True)
    xl_pt = torch.tensor(x_raw, dtype=torch.float32, requires_grad=True)
    hl_pt = torch.tensor(h_raw, dtype=torch.float32, requires_grad=True)
    cl_pt = torch.tensor(c_raw, dtype=torch.float32, requires_grad=True)
    hn_nb, cn_nb = lstm_nb(xl_nb, (hl_nb, cl_nb))
    hn_pt, cn_pt = lstm_pt(xl_pt, (hl_pt, cl_pt))
    _assert_close_torch(hn_nb, hn_pt, "LSTMCell float32 h_next", rtol=1e-5, atol=1e-6)
    _assert_close_torch(cn_nb, cn_pt, "LSTMCell float32 c_next", rtol=1e-5, atol=1e-6)
    ((hn_nb ** 2).sum() + (cn_nb * 0.5).sum()).backward()
    ((hn_pt ** 2).sum() + (cn_pt * 0.5).sum()).backward()
    _assert_close_torch(xl_nb.grad, xl_pt.grad, "LSTMCell float32 dx", rtol=1e-5, atol=1e-6)
    _assert_close_torch(hl_nb.grad, hl_pt.grad, "LSTMCell float32 dh", rtol=1e-5, atol=1e-6)
    _assert_close_torch(cl_nb.grad, cl_pt.grad, "LSTMCell float32 dc", rtol=1e-5, atol=1e-6)
    _assert_close_torch(lstm_nb.weight_ih.grad, lstm_pt.weight_ih.grad, "LSTMCell float32 dW_ih", rtol=1e-5, atol=1e-6)
    _assert_close_torch(lstm_nb.weight_hh.grad, lstm_pt.weight_hh.grad, "LSTMCell float32 dW_hh", rtol=1e-5, atol=1e-6)
    _assert_close_torch(lstm_nb.bias_ih.grad, lstm_pt.bias_ih.grad, "LSTMCell float32 db_ih", rtol=1e-5, atol=1e-6)
    _assert_close_torch(lstm_nb.bias_hh.grad, lstm_pt.bias_hh.grad, "LSTMCell float32 db_hh", rtol=1e-5, atol=1e-6)

    # Opaque device end-to-end training for both cells.
    dev = dc.opaque_device(dd)
    tok_d = dd.tensor([[0, 1, 2]], dtype=dd.int64, device=dev)
    tgt_d = dd.tensor([[1, 2, 0]], dtype=dd.int64, device=dev)
    for cell_type in ("gru", "lstm"):
        (emb, cell, head), losses = nb.train_gated_lm(
            cell_type, 3, 3, 4, tok_d, tgt_d, steps=3, lr=0.05, generator=random.Random(2), dtype=dd.float32, device=dev
        )
        check.equal(len(losses), 3, label=f"opaque {cell_type} steps")
        for p in emb.parameters() + cell.parameters() + head.parameters():
            check.that(p.device is dev and p.dtype is dd.float32, f"opaque {cell_type} param device/dtype preserved")

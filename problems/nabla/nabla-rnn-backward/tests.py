"""Tests for nabla-rnn-backward, the milestone lesson of the chain `nabla`."""

import math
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


def _torch_rnn_forward(tokens_pt, h0_pt, params_pt):
    E = params_pt["E"]
    W = params_pt["W"]
    U = params_pt["U"]
    b = params_pt["b"]
    V = params_pt["V"]
    c = params_pt["c"]
    h = h0_pt
    steps = []
    for t in range(tokens_pt.shape[1]):
        x = E[tokens_pt[:, t]]
        h = torch.tanh(x @ W + h @ U + b)
        steps.append(h @ V + c)
    return torch.stack(steps, dim=1), h


def _clone_params_to_torch(params_nb, dtype=torch.float64):
    return {
        k: torch.tensor(v.tolist(), dtype=dtype, requires_grad=True)
        for k, v in params_nb.items()
    }


@case("worked verification: forward, backward on all 6 params + h0, and 25-step SGD training", public=True)
def worked_example(ctx):
    nb = ctx.solution
    # Distinct axis sizes: B=2, T=3, D=4, V=5, H=6
    B, D, V, H = 2, 4, 5, 6
    tokens_list = [[0, 1, 2], [2, 0, 4]]
    targets_list = [[1, 2, 3], [0, 4, 1]]

    params_nb = nb.init_rnn_params(V, D, H, random.Random(7), dtype=dd.float64)
    params_pt = _clone_params_to_torch(params_nb)
    tokens_nb = nb.tensor(tokens_list, dtype=dd.int64)
    targets_nb = nb.tensor(targets_list, dtype=dd.int64)
    tokens_pt = torch.tensor(tokens_list, dtype=torch.long)
    targets_pt = torch.tensor(targets_list, dtype=torch.long)
    h0_nb = nb.zeros((B, H), dtype=dd.float64, requires_grad=True)
    h0_pt = torch.zeros((B, H), dtype=torch.float64, requires_grad=True)

    # 1. rnn_forward matches PyTorch (catches forgets_tanh, drops_recurrent_term, stacks_wrong_dim)
    logits_nb, h_last_nb = nb.rnn_forward(tokens_nb, h0_nb, params_nb)
    logits_pt, h_last_pt = _torch_rnn_forward(tokens_pt, h0_pt, params_pt)
    _assert_tensor_close(logits_nb, logits_pt, "worked rnn_forward logits")
    _assert_tensor_close(h_last_nb, h_last_pt, "worked rnn_forward h_last")

    # 2. rnn_loss + loss.backward() matches PyTorch on all 6 params and h0 (catches wrong_loss_sign)
    loss_nb, h_last2_nb = nb.rnn_loss(tokens_nb, targets_nb, h0_nb, params_nb)
    loss_pt = F.cross_entropy(logits_pt.reshape(-1, V), targets_pt.reshape(-1))
    _assert_tensor_close(loss_nb, loss_pt, "worked rnn_loss")
    _assert_tensor_close(h_last2_nb, h_last_pt, "worked rnn_loss h_last")
    loss_nb.backward()
    loss_pt.backward()
    _assert_grad_close(h0_nb.grad, h0_pt.grad, "worked h0.grad")
    for k in ("E", "W", "U", "b", "V", "c"):
        _assert_grad_close(params_nb[k].grad, params_pt[k].grad, f"worked {k}.grad")

    # 3. 25-step SGD training drops loss cleanly (catches steps_positive_lr, rebinds_param_non_leaf)
    train_params = nb.init_rnn_params(V, D, H, random.Random(11), dtype=dd.float64)
    orig_ids = {k: id(p) for k, p in train_params.items()}
    losses = nb.train_rnn_sgd(train_params, tokens_nb, targets_nb, steps=25, lr=0.4)
    check.equal(len(losses), 25, label="len(losses)")
    check.that(
        losses[-1] < 0.30 and losses[-1] < losses[0] * 0.25,
        f"expected SGD to drive loss below 0.30 (got {losses[0]:.4f} -> {losses[-1]:.4f})",
    )
    for k, p in train_params.items():
        check.that(
            id(p) == orig_ids[k] and p.is_leaf and p.requires_grad and p.grad_fn is None,
            f"parameter {k} must stay the same leaf Tensor with requires_grad=True after train_rnn_sgd",
        )


@case("B=1 T=1 edge case, repeated token IDs, and raw dd.Tensor token/target inputs", public=True)
def single_step_and_repeated_tokens(ctx):
    nb = ctx.solution

    # 1. B=1, T=1 with distinct D=3, H=4, V=5 and raw dd.Tensor inputs.
    params1 = nb.init_rnn_params(5, 3, 4, random.Random(13), dtype=dd.float64)
    params1_pt = _clone_params_to_torch(params1)
    tok1_dd = dd.tensor([[3]], dtype=dd.int64)
    tgt1_dd = dd.tensor([[1]], dtype=dd.int64)
    tok1_pt = torch.tensor([[3]], dtype=torch.long)
    tgt1_pt = torch.tensor([[1]], dtype=torch.long)
    h0_1 = nb.tensor([[0.2, -0.3, 0.5, -0.1]], dtype=dd.float64, requires_grad=True)
    h0_1_pt = torch.tensor([[0.2, -0.3, 0.5, -0.1]], dtype=torch.float64, requires_grad=True)

    loss1, h_last1 = nb.rnn_loss(tok1_dd, tgt1_dd, h0_1, params1)
    logits1_pt, h_last1_pt = _torch_rnn_forward(tok1_pt, h0_1_pt, params1_pt)
    loss1_pt = F.cross_entropy(logits1_pt.reshape(-1, 5), tgt1_pt.reshape(-1))
    _assert_tensor_close(loss1, loss1_pt, "B=1 T=1 loss")
    _assert_tensor_close(h_last1, h_last1_pt, "B=1 T=1 h_last")
    loss1.backward()
    loss1_pt.backward()
    _assert_grad_close(h0_1.grad, h0_1_pt.grad, "B=1 T=1 h0.grad")
    for k in ("E", "W", "U", "b", "V", "c"):
        _assert_grad_close(params1[k].grad, params1_pt[k].grad, f"B=1 T=1 {k}.grad")

    # 2. Repeated token IDs across both batch and time (B=2, T=4, D=3, H=5, V=6).
    params2 = nb.init_rnn_params(6, 3, 5, random.Random(17), dtype=dd.float64)
    params2_pt = _clone_params_to_torch(params2)
    tok2_list = [[1, 1, 2, 1], [0, 2, 2, 0]]
    tgt2_list = [[1, 2, 1, 3], [2, 2, 0, 4]]
    tok2 = nb.tensor(tok2_list, dtype=dd.int64)
    tgt2 = nb.tensor(tgt2_list, dtype=dd.int64)
    tok2_pt = torch.tensor(tok2_list, dtype=torch.long)
    tgt2_pt = torch.tensor(tgt2_list, dtype=torch.long)
    h0_2 = nb.zeros((2, 5), dtype=dd.float64, requires_grad=True)
    h0_2_pt = torch.zeros((2, 5), dtype=torch.float64, requires_grad=True)

    loss2, _ = nb.rnn_loss(tok2, tgt2, h0_2, params2)
    logits2_pt, _ = _torch_rnn_forward(tok2_pt, h0_2_pt, params2_pt)
    loss2_pt = F.cross_entropy(logits2_pt.reshape(-1, 6), tgt2_pt.reshape(-1))
    _assert_tensor_close(loss2, loss2_pt, "repeated-token loss")
    loss2.backward()
    loss2_pt.backward()
    _assert_grad_close(h0_2.grad, h0_2_pt.grad, "repeated-token h0.grad")
    for k in ("E", "W", "U", "b", "V", "c"):
        _assert_grad_close(params2[k].grad, params2_pt[k].grad, f"repeated-token {k}.grad")


@case("gradcheck passes on all 6 RNN parameters (E, W, U, b, V, c) and h0 in float64", public=True)
def gradcheck_all_params_and_h0(ctx):
    nb = ctx.solution
    # Distinct compact sizes: B=1, T=2, D=3, H=4, V=5
    params = nb.init_rnn_params(5, 3, 4, random.Random(5), dtype=dd.float64)
    tokens = nb.tensor([[0, 3]], dtype=dd.int64)
    targets = nb.tensor([[2, 4]], dtype=dd.int64)
    h0 = nb.tensor([[0.15, -0.25, 0.35, -0.1]], dtype=dd.float64, requires_grad=True)

    def fn(E, W, U, b, V, c, h_init):
        loss, _ = nb.rnn_loss(
            tokens,
            targets,
            h_init,
            {"E": E, "W": W, "U": U, "b": b, "V": V, "c": c},
        )
        return loss

    ok = nb.gradcheck(
        fn,
        (params["E"], params["W"], params["U"], params["b"], params["V"], params["c"], h0),
    )
    check.that(ok is True, "gradcheck failed on rnn_loss with respect to (E, W, U, b, V, c, h0)")


@case("train_rnn_sgd matches PyTorch step for step over 3 steps, handles steps=0, and rejects steps<0", public=True)
def sgd_matches_pytorch_step_for_step(ctx):
    nb = ctx.solution
    B, D, V, H = 2, 4, 5, 6
    tokens_list = [[0, 2, 1], [3, 1, 4]]
    targets_list = [[2, 1, 4], [1, 4, 0]]
    tokens_nb = nb.tensor(tokens_list, dtype=dd.int64)
    targets_nb = nb.tensor(targets_list, dtype=dd.int64)
    tokens_pt = torch.tensor(tokens_list, dtype=torch.long)
    targets_pt = torch.tensor(targets_list, dtype=torch.long)

    # Reject steps < 0
    p_err = nb.init_rnn_params(V, D, H, random.Random(21), dtype=dd.float64)
    check.raises(
        ValueError,
        lambda: nb.train_rnn_sgd(p_err, tokens_nb, targets_nb, steps=-1, lr=0.1),
        label="train_rnn_sgd(steps=-1)",
    )

    # steps == 0 returns [] and leaves params untouched
    before = {k: v.tolist() for k, v in p_err.items()}
    empty = nb.train_rnn_sgd(p_err, tokens_nb, targets_nb, steps=0, lr=0.1)
    check.equal(empty, [], label="steps=0 losses")
    for k, old_vals in before.items():
        check.equal(p_err[k].tolist(), old_vals, label=f"steps=0 param {k} unchanged")

    # Exact 3-step match against PyTorch SGD using raw dd.Tensor tokens/targets (catches forgets_zero_grad,
    # records_post_update_loss, steps_positive_lr, rebinds_param_non_leaf, crashes_on_dd_tokens, not_inplace).
    tokens_dd = dd.tensor(tokens_list, dtype=dd.int64)
    targets_dd = dd.tensor(targets_list, dtype=dd.int64)
    params_nb = nb.init_rnn_params(V, D, H, random.Random(23), dtype=dd.float64)
    params_pt = _clone_params_to_torch(params_nb)
    orig_data_ids = {k: id(p.data) for k, p in params_nb.items()}
    orig_versions = {k: p.data._version for k, p in params_nb.items()}
    lr = 0.3
    losses_nb = nb.train_rnn_sgd(params_nb, tokens_dd, targets_dd, steps=3, lr=lr)

    losses_pt = []
    for _ in range(3):
        for p in params_pt.values():
            p.grad = None
        h0_pt = torch.zeros((B, H), dtype=torch.float64)
        logits_pt, _ = _torch_rnn_forward(tokens_pt, h0_pt, params_pt)
        loss_pt = F.cross_entropy(logits_pt.reshape(-1, V), targets_pt.reshape(-1))
        losses_pt.append(loss_pt.item())
        loss_pt.backward()
        with torch.no_grad():
            for p in params_pt.values():
                p.sub_(p.grad * lr)

    check.equal(len(losses_nb), 3, label="3-step loss count")
    for i, (got_l, exp_l) in enumerate(zip(losses_nb, losses_pt)):
        check.that(
            math.isclose(got_l, exp_l, rel_tol=1e-9, abs_tol=1e-9),
            f"step {i} pre-update loss mismatch: got {got_l}, expected {exp_l}",
        )
    for k in ("E", "W", "U", "b", "V", "c"):
        _assert_tensor_close(params_nb[k], params_pt[k], f"post-3-step param {k}")
        check.that(
            params_nb[k].is_leaf and params_nb[k].requires_grad and params_nb[k].grad_fn is None,
            f"param {k} must remain a leaf Tensor with requires_grad=True",
        )
        check.that(
            id(params_nb[k].data) == orig_data_ids[k] and params_nb[k].data._version > orig_versions[k],
            f"param {k}.data must be updated in place (same object with incremented _version)",
        )

    # Verify default lr=0.1 when lr is omitted.
    params_def = nb.init_rnn_params(V, D, H, random.Random(29), dtype=dd.float64)
    params_def_pt = _clone_params_to_torch(params_def)
    nb.train_rnn_sgd(params_def, tokens_nb, targets_nb, steps=1)
    h0_def = torch.zeros((B, H), dtype=torch.float64)
    logits_def, _ = _torch_rnn_forward(tokens_pt, h0_def, params_def_pt)
    F.cross_entropy(logits_def.reshape(-1, V), targets_pt.reshape(-1)).backward()
    with torch.no_grad():
        for p in params_def_pt.values():
            p.sub_(p.grad * 0.1)
    for k in ("E", "W", "U", "b", "V", "c"):
        _assert_tensor_close(params_def[k], params_def_pt[k], f"default lr=0.1 post-1-step param {k}")


@case("train_rnn_sgd memorizes a shifted sequence with repeated tokens and different successors")
def overfits_shifted_sequence(ctx):
    nb = ctx.solution
    # Token 1 appears twice with different successors (1->2 and 1->4), requiring hidden-state memory!
    seq = [0, 1, 2, 3, 1, 4, 2]
    tokens = nb.tensor([seq[:-1]], dtype=dd.int64)
    targets = nb.tensor([seq[1:]], dtype=dd.int64)
    params = nb.init_rnn_params(5, 4, 7, random.Random(19), dtype=dd.float64)

    losses = nb.train_rnn_sgd(params, tokens, targets, steps=30, lr=0.5)
    check.equal(len(losses), 30, label="overfit loss length")
    check.that(
        losses[-1] < 0.25 and losses[-1] < losses[0] * 0.2,
        f"expected loss to drop sharply on shifted sequence (got {losses[0]:.4f} -> {losses[-1]:.4f})",
    )
    h0 = nb.zeros((1, 7), dtype=dd.float64)
    logits, _ = nb.rnn_forward(tokens, h0, params)
    preds = [max(range(5), key=lambda c: row[c]) for row in logits.tolist()[0]]
    check.equal(preds, seq[1:], label="memorized greedy next-token predictions")


@case("float32 precision and seeded random RNN dimensions match PyTorch 2.15")
def float32_and_seeded_random_property(ctx):
    nb = ctx.solution
    rng = random.Random(ctx.seed)
    B, T, D, V, H = 2, 3, 4, 6, 5
    tokens_list = [[rng.randrange(V) for _ in range(T)] for _ in range(B)]
    targets_list = [[rng.randrange(V) for _ in range(T)] for _ in range(B)]

    for dt_dd, dt_pt, rtol, atol, tag in [
        (dd.float32, torch.float32, 1e-5, 1e-6, "float32"),
        (dd.float64, torch.float64, 1e-9, 1e-9, "float64"),
    ]:
        params_nb = nb.init_rnn_params(V, D, H, random.Random(ctx.seed + 1), dtype=dt_dd)
        params_pt = _clone_params_to_torch(params_nb, dtype=dt_pt)
        tokens_nb = nb.tensor(tokens_list, dtype=dd.int64)
        targets_nb = nb.tensor(targets_list, dtype=dd.int64)
        tokens_pt = torch.tensor(tokens_list, dtype=torch.long)
        targets_pt = torch.tensor(targets_list, dtype=torch.long)
        h0_list = [[round(rng.uniform(-0.4, 0.4), 4) for _ in range(H)] for _ in range(B)]
        h0_nb = nb.tensor(h0_list, dtype=dt_dd, requires_grad=True)
        h0_pt = torch.tensor(h0_list, dtype=dt_pt, requires_grad=True)

        loss_nb, h_last_nb = nb.rnn_loss(tokens_nb, targets_nb, h0_nb, params_nb)
        logits_pt, h_last_pt = _torch_rnn_forward(tokens_pt, h0_pt, params_pt)
        loss_pt = F.cross_entropy(logits_pt.reshape(-1, V), targets_pt.reshape(-1))
        _assert_tensor_close(loss_nb, loss_pt, f"{tag} random loss", rtol=rtol, atol=atol)
        _assert_tensor_close(h_last_nb, h_last_pt, f"{tag} random h_last", rtol=rtol, atol=atol)
        loss_nb.backward()
        loss_pt.backward()
        _assert_grad_close(h0_nb.grad, h0_pt.grad, f"{tag} random h0.grad", rtol=rtol, atol=atol)
        for k in ("E", "W", "U", "b", "V", "c"):
            _assert_grad_close(params_nb[k].grad, params_pt[k].grad, f"{tag} random {k}.grad", rtol=rtol, atol=atol)

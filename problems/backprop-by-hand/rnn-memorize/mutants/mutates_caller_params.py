# BUG: train_rnn updates the caller's params arrays in place instead of copying them first.
# ruff: noqa: F821
import numpy as np


def train_rnn(
    params,
    tokens,
    targets,
    *,
    steps,
    lr=1e-2,
    max_grad_norm=5.0,
    betas=(0.9, 0.999),
    eps=1e-8,
):
    if steps < 0:
        raise ValueError(f"steps must be non-negative, got {steps}")
    trained = dict(params)
    t_arr = np.asarray(tokens)
    if t_arr.ndim != 2 or t_arr.shape[0] == 0 or t_arr.shape[1] == 0:
        raise ValueError(f"tokens must be non-empty 2-D (B, T), got {t_arr.shape}")
    B = t_arr.shape[0]
    H = trained["U"].shape[0]
    optimizer = Adam(trained, lr=lr, betas=betas, eps=eps)
    losses = []
    for _ in range(steps):
        h0 = np.zeros((B, H), dtype=np.float64)
        loss, grads, _ = rnn_loss_and_grads(tokens, targets, h0, trained)
        losses.append(loss)
        if max_grad_norm is not None:
            grads, _ = clip_grad_norm(grads, max_grad_norm)
        optimizer.step(grads)
    return trained, losses

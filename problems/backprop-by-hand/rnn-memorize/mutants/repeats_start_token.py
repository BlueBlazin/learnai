# BUG: greedy_generate always feeds start_token instead of feeding back the newly predicted token.
# ruff: noqa: F821
import numpy as np


def greedy_generate(params, start_token, length, h0=None):
    if length < 1:
        raise ValueError(f"length must be at least 1, got {length}")
    E = np.asarray(params["E"], dtype=np.float64)
    W = np.asarray(params["W"], dtype=np.float64)
    U = np.asarray(params["U"], dtype=np.float64)
    b = np.asarray(params["b"], dtype=np.float64)
    V = np.asarray(params["V"], dtype=np.float64)
    c = np.asarray(params["c"], dtype=np.float64)

    vocab = E.shape[0]
    H = U.shape[0]
    start = int(start_token)
    if start < 0 or start >= vocab:
        raise ValueError(f"start_token {start} out of range [0, {vocab})")

    if h0 is None:
        h = np.zeros((1, H), dtype=np.float64)
    else:
        h = np.asarray(h0, dtype=np.float64)
        if h.shape != (1, H):
            raise ValueError(f"expected h0 shape (1, {H}), got {h.shape}")

    generated = [start]
    for _ in range(length - 1):
        h, _ = rnn_step_forward(np.array([start], dtype=np.int64), h, E, W, U, b)
        logits, _ = affine_forward(h, V, c)
        generated.append(int(np.argmax(logits[0])))
    return generated

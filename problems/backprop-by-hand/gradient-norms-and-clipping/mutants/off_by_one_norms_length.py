# BUG: rnn_state_grad_norms returns length T instead of T + 1, omitting norms[0] == ||dh_last||_2.
# ruff: noqa: F821
import numpy as np


def rnn_state_grad_norms(tokens, h0, E, W, U, b, dh_last):
    t_raw = np.asarray(tokens)
    if not np.issubdtype(t_raw.dtype, np.integer):
        raise ValueError(f"tokens must have integer dtype, got {t_raw.dtype}")
    t_arr = t_raw.astype(np.int64, copy=False)
    if t_arr.ndim != 2 or t_arr.shape[0] == 0 or t_arr.shape[1] == 0:
        raise ValueError(f"tokens must be non-empty 2-D (B, T), got {t_arr.shape}")
    h = np.asarray(h0, dtype=np.float64)
    dh = np.asarray(dh_last, dtype=np.float64)
    if dh.shape != h.shape:
        raise ValueError(f"expected dh_last shape {h.shape}, got {dh.shape}")
    T = t_arr.shape[1]
    caches = []
    for step in range(T):
        h, cache = rnn_step_forward(t_arr[:, step], h, E, W, U, b)
        caches.append(cache)
    norms = np.empty(T, dtype=np.float64)
    for step in range(T - 1, -1, -1):
        dh, _, _, _, _ = rnn_step_backward(dh, caches[step])
        norms[T - 1 - step] = float(np.linalg.norm(dh))
    return norms

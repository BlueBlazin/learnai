# BUG: lstm_state_grad_norms returns h_norms and c_norms in forward time order (step 0 to T) instead of 0 to T steps back.
# ruff: noqa: F821
import numpy as np


def lstm_state_grad_norms(xs, h0, c0, W_x, W_h, b, dh_last, dc_last):
    xs_arr = np.asarray(xs, dtype=np.float64)
    if xs_arr.ndim != 3 or xs_arr.shape[0] == 0 or xs_arr.shape[1] == 0:
        raise ValueError(f"xs must be non-empty 3-D (B, T, D), got {xs_arr.shape}")
    h = np.asarray(h0, dtype=np.float64)
    c = np.asarray(c0, dtype=np.float64)
    dh = np.asarray(dh_last, dtype=np.float64)
    dc = np.asarray(dc_last, dtype=np.float64)
    if dh.shape != h.shape or dc.shape != c.shape:
        raise ValueError("shape mismatch")

    T = xs_arr.shape[1]
    caches = []
    for step in range(T):
        h, c, cache = lstm_step_forward(xs_arr[:, step], h, c, W_x, W_h, b)
        caches.append(cache)

    h_norms = np.empty(T + 1, dtype=np.float64)
    c_norms = np.empty(T + 1, dtype=np.float64)
    h_norms[T] = float(np.linalg.norm(dh))
    c_norms[T] = float(np.linalg.norm(dc))
    for step in range(T - 1, -1, -1):
        _, dh, dc, _, _, _ = lstm_step_backward(dh, dc, caches[step])
        h_norms[step] = float(np.linalg.norm(dh))
        c_norms[step] = float(np.linalg.norm(dc))
    return h_norms, c_norms

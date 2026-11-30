# BUG: rnn_step_forward skips strict shape checks, allowing broadcastable shapes such as b of shape (1,).
# ruff: noqa: F821
import numpy as np


def rnn_step_forward(tokens_t, h_prev, E, W, U, b):
    t_raw = np.asarray(tokens_t)
    if t_raw.ndim != 1:
        raise ValueError(f"tokens_t must be 1-D (B,), got {t_raw.shape}")
    h_arr = np.asarray(h_prev, dtype=np.float64)
    W_arr = np.asarray(W, dtype=np.float64)
    U_arr = np.asarray(U, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64)
    x, emb_cache = embedding_forward(t_raw, E)
    pre = x @ W_arr + h_arr @ U_arr + b_arr
    h_next, act_cache = tanh_forward(pre)
    return h_next, (x, h_arr, W_arr, U_arr, emb_cache, act_cache)

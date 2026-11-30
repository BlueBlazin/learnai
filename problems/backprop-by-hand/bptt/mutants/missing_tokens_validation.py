# BUG: rnn_forward skips validation of empty or non-integer tokens, returning silently or crashing with IndexError instead of ValueError.
# ruff: noqa: F821
import numpy as np


def rnn_forward(tokens, h0, params):
    t_arr = np.asarray(tokens, dtype=np.int64)
    E = np.asarray(params["E"], dtype=np.float64)
    W = np.asarray(params["W"], dtype=np.float64)
    U = np.asarray(params["U"], dtype=np.float64)
    b = np.asarray(params["b"], dtype=np.float64)
    V = np.asarray(params["V"], dtype=np.float64)
    c = np.asarray(params["c"], dtype=np.float64)
    h = np.asarray(h0, dtype=np.float64)
    T = t_arr.shape[1] if t_arr.ndim == 2 else 0
    logits_steps = []
    step_caches = []
    out_caches = []
    for step in range(T):
        h, step_cache = rnn_step_forward(t_arr[:, step], h, E, W, U, b)
        logits_t, out_cache = affine_forward(h, V, c)
        logits_steps.append(logits_t)
        step_caches.append(step_cache)
        out_caches.append(out_cache)
    logits = np.stack(logits_steps, axis=1) if logits_steps else np.zeros((h.shape[0], 0, c.shape[0]))
    param_shapes = {k: np.asarray(params[k], dtype=np.float64).shape for k in ("E", "W", "U", "b", "V", "c")}
    return logits, h, (step_caches, out_caches, param_shapes, logits.shape, h.shape)

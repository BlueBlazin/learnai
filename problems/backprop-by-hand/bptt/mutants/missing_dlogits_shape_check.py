# BUG: rnn_backward skips shape validation on dlogits and dh_last, allowing broadcastable shapes to pass.
# ruff: noqa: F821
import numpy as np


def rnn_backward(dlogits, cache, dh_last=None):
    step_caches, out_caches, param_shapes, logits_shape, h_shape = cache
    dlogits_arr = np.asarray(dlogits, dtype=np.float64)
    if dh_last is None:
        dh_next = np.zeros(h_shape, dtype=np.float64)
    else:
        dh_next = np.asarray(dh_last, dtype=np.float64)

    grads = {k: np.zeros(shape, dtype=np.float64) for k, shape in param_shapes.items()}
    T = logits_shape[1]
    for step in range(T - 1, -1, -1):
        dh_out, dV_t, dc_t = affine_backward(dlogits_arr[:, step], out_caches[step])
        grads["V"] += dV_t
        grads["c"] += dc_t
        dh_total = dh_out + dh_next
        dh_next, dE_t, dW_t, dU_t, db_t = rnn_step_backward(dh_total, step_caches[step])
        grads["E"] += dE_t
        grads["W"] += dW_t
        grads["U"] += dU_t
        grads["b"] += db_t
    return grads, dh_next

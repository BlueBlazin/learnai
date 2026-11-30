# BUG: rnn_backward overwrites shared parameter gradients at each step instead of accumulating across T.
# ruff: noqa: F821
import numpy as np


def rnn_backward(dlogits, cache, dh_last=None):
    step_caches, out_caches, param_shapes, logits_shape, h_shape = cache
    dlogits_arr = np.asarray(dlogits, dtype=np.float64)
    if dlogits_arr.shape != logits_shape:
        raise ValueError(f"expected dlogits shape {logits_shape}, got {dlogits_arr.shape}")
    if dh_last is None:
        dh_next = np.zeros(h_shape, dtype=np.float64)
    else:
        dh_next = np.asarray(dh_last, dtype=np.float64)
        if dh_next.shape != h_shape:
            raise ValueError(f"expected dh_last shape {h_shape}, got {dh_next.shape}")

    grads = {k: np.zeros(shape, dtype=np.float64) for k, shape in param_shapes.items()}
    T = logits_shape[1]
    for step in range(T - 1, -1, -1):
        dh_out, dV_t, dc_t = affine_backward(dlogits_arr[:, step], out_caches[step])
        grads["V"] = dV_t
        grads["c"] = dc_t
        dh_total = dh_out + dh_next
        dh_next, dE_t, dW_t, dU_t, db_t = rnn_step_backward(dh_total, step_caches[step])
        grads["E"] = dE_t
        grads["W"] = dW_t
        grads["U"] = dU_t
        grads["b"] = db_t
    return grads, dh_next

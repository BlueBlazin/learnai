# BUG: lstm_step_backward applies the sigmoid derivative g * (1 - g) instead of (1 - g**2) on the tanh candidate gate g.
import numpy as np


def lstm_step_backward(dh_next, dc_next, cache):
    x, h_prev, c_prev, W_x, W_h, i, f, g, o, tanh_c = cache
    dh_arr = np.asarray(dh_next, dtype=np.float64)
    dc_arr = np.asarray(dc_next, dtype=np.float64)
    if dh_arr.shape != h_prev.shape or dc_arr.shape != c_prev.shape:
        raise ValueError("shape mismatch")
    do = dh_arr * tanh_c
    dc_total = dc_arr + dh_arr * o * (1.0 - tanh_c * tanh_c)
    dc_prev = dc_total * f
    df = dc_total * c_prev
    di = dc_total * g
    dg = dc_total * i

    da_i = di * i * (1.0 - i)
    da_f = df * f * (1.0 - f)
    da_g = dg * g * (1.0 - g)
    da_o = do * o * (1.0 - o)
    dgates = np.concatenate([da_i, da_f, da_g, da_o], axis=1)

    dx = dgates @ W_x.T
    dh_prev = dgates @ W_h.T
    dW_x = x.T @ dgates
    dW_h = h_prev.T @ dgates
    db = np.sum(dgates, axis=0)
    return dx, dh_prev, dc_prev, dW_x, dW_h, db

# BUG: skips explicit shape checks in lstm_step_forward, allowing broadcastable (1, H) states or (1,) bias.
# ruff: noqa: F821
import numpy as np


def lstm_step_forward(x, h_prev, c_prev, W_x, W_h, b):
    x_arr = np.asarray(x, dtype=np.float64)
    h_arr = np.asarray(h_prev, dtype=np.float64)
    c_arr = np.asarray(c_prev, dtype=np.float64)
    Wx_arr = np.asarray(W_x, dtype=np.float64)
    Wh_arr = np.asarray(W_h, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64)
    if (
        x_arr.ndim != 2
        or h_arr.ndim != 2
        or c_arr.ndim != 2
        or Wx_arr.ndim != 2
        or Wh_arr.ndim != 2
        or b_arr.ndim != 1
    ):
        raise ValueError("unexpected ndims")
    gates = x_arr @ Wx_arr + h_arr @ Wh_arr + b_arr
    a_i, a_f, a_g, a_o = np.split(gates, 4, axis=1)
    i = sigmoid(a_i)
    f = sigmoid(a_f)
    g = np.tanh(a_g)
    o = sigmoid(a_o)
    c_next = f * c_arr + i * g
    tanh_c = np.tanh(c_next)
    h_next = o * tanh_c
    cache = (x_arr, h_arr, c_arr, Wx_arr, Wh_arr, i, f, g, o, tanh_c)
    return h_next, c_next, cache

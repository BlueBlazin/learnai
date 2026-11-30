# BUG: splits gates in [i, f, o, g] order instead of PyTorch's [i, f, g, o] order.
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
    B, D = x_arr.shape
    H = h_arr.shape[1]
    if (
        h_arr.shape != (B, H)
        or c_arr.shape != (B, H)
        or Wx_arr.shape != (D, 4 * H)
        or Wh_arr.shape != (H, 4 * H)
        or b_arr.shape != (4 * H,)
    ):
        raise ValueError("incompatible shapes")
    gates = x_arr @ Wx_arr + h_arr @ Wh_arr + b_arr
    a_i, a_f, a_o, a_g = np.split(gates, 4, axis=1)
    i = sigmoid(a_i)
    f = sigmoid(a_f)
    o = sigmoid(a_o)
    g = np.tanh(a_g)
    c_next = f * c_arr + i * g
    tanh_c = np.tanh(c_next)
    h_next = o * tanh_c
    cache = (x_arr, h_arr, c_arr, Wx_arr, Wh_arr, i, f, g, o, tanh_c)
    return h_next, c_next, cache

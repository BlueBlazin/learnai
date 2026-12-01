## The idea

A vanilla tanh RNN forces every backpropagated gradient through $\operatorname{diag}(1 - h_t^2) U^\top$ at every step, causing exponential decay or explosion. An LSTM separates long-term memory ($c_t$) from the nonlinear readout ($h_t$):

1. **Additive cell update.** Fusing all four gate projections into one matrix multiply `x @ W_x + h_prev @ W_h + b` of width `4*H` produces `[a_i, a_f, a_g, a_o]`. After applying `sigmoid` to `i`, `f`, `o` and `tanh` to `g`, the cell updates via $c_t = f \odot c_{t-1} + i \odot g$.
2. **Two-path backward merge at `c_next`.** Because `c_next` feeds both the next cell state and $h_{\text{next}} = o \odot \tanh(c_{\text{next}})$, its total gradient is $dc_{\text{total}} = dc_{\text{next}} + dh_{\text{next}} \odot o \odot (1 - \tanh^2(c_{\text{next}}))$. Passing `dc_total` backward along the additive highway multiplies only elementwise by the forget gate (`dc_prev = dc_total * f`), keeping the gradient alive across 50 steps whenever $f \approx 1$ (for instance when the forget-gate bias is positive).
3. **Fused backward projection.** Converting `di`, `df`, `dg`, `do` to pre-activation gradients (`i*(1-i)` for sigmoid gates, `1 - g**2` for `tanh`) and concatenating `[da_i, da_f, da_g, da_o]` into `dgates` of shape `(B, 4*H)` lets the backward pass compute `dx`, `dh_prev`, `dW_x`, `dW_h`, and `db` with the same four matrix products as a single affine layer.
4. **Overflow-safe `sigmoid`.** Computing `z = exp(-|x|)` guarantees the exponent is non-positive everywhere, returning `1 / (1 + z)` for `x >= 0` and `z / (1 + z)` for `x < 0` with zero overflow even at `x = -1000`.

## Reference solution (Python)

```python
def sigmoid(x):
    x_arr = np.asarray(x, dtype=np.float64)
    z = np.exp(-np.abs(x_arr))
    return np.where(x_arr >= 0.0, 1.0 / (1.0 + z), z / (1.0 + z))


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
        raise ValueError(
            f"unexpected ndims: x {x_arr.shape}, h_prev {h_arr.shape}, c_prev {c_arr.shape}, "
            f"W_x {Wx_arr.shape}, W_h {Wh_arr.shape}, b {b_arr.shape}"
        )
    B, D = x_arr.shape
    H = h_arr.shape[1]
    if (
        h_arr.shape != (B, H)
        or c_arr.shape != (B, H)
        or Wx_arr.shape != (D, 4 * H)
        or Wh_arr.shape != (H, 4 * H)
        or b_arr.shape != (4 * H,)
    ):
        raise ValueError(
            f"incompatible shapes: x {x_arr.shape}, h_prev {h_arr.shape}, c_prev {c_arr.shape}, "
            f"W_x {Wx_arr.shape}, W_h {Wh_arr.shape}, b {b_arr.shape}"
        )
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


def lstm_step_backward(dh_next, dc_next, cache):
    x, h_prev, c_prev, W_x, W_h, i, f, g, o, tanh_c = cache
    dh_arr = np.asarray(dh_next, dtype=np.float64)
    dc_arr = np.asarray(dc_next, dtype=np.float64)
    if dh_arr.shape != h_prev.shape or dc_arr.shape != c_prev.shape:
        raise ValueError(
            f"expected dh_next and dc_next of shape {h_prev.shape}, "
            f"got {dh_arr.shape} and {dc_arr.shape}"
        )
    do = dh_arr * tanh_c
    dc_total = dc_arr + dh_arr * o * (1.0 - tanh_c * tanh_c)
    dc_prev = dc_total * f
    df = dc_total * c_prev
    di = dc_total * g
    dg = dc_total * i

    da_i = di * i * (1.0 - i)
    da_f = df * f * (1.0 - f)
    da_g = dg * (1.0 - g * g)
    da_o = do * o * (1.0 - o)
    dgates = np.concatenate([da_i, da_f, da_g, da_o], axis=1)

    dx = dgates @ W_x.T
    dh_prev = dgates @ W_h.T
    dW_x = x.T @ dgates
    dW_h = h_prev.T @ dgates
    db = np.sum(dgates, axis=0)
    return dx, dh_prev, dc_prev, dW_x, dW_h, db


def lstm_state_grad_norms(xs, h0, c0, W_x, W_h, b, dh_last, dc_last):
    xs_arr = np.asarray(xs, dtype=np.float64)
    if xs_arr.ndim != 3 or xs_arr.shape[0] == 0 or xs_arr.shape[1] == 0:
        raise ValueError(f"xs must be non-empty 3-D (B, T, D), got {xs_arr.shape}")
    h = np.asarray(h0, dtype=np.float64)
    c = np.asarray(c0, dtype=np.float64)
    dh = np.asarray(dh_last, dtype=np.float64)
    dc = np.asarray(dc_last, dtype=np.float64)
    if dh.shape != h.shape or dc.shape != c.shape:
        raise ValueError(
            f"expected dh_last and dc_last of shape {h.shape}, got {dh.shape} and {dc.shape}"
        )

    T = xs_arr.shape[1]
    caches = []
    for step in range(T):
        h, c, cache = lstm_step_forward(xs_arr[:, step], h, c, W_x, W_h, b)
        caches.append(cache)

    h_norms = np.empty(T + 1, dtype=np.float64)
    c_norms = np.empty(T + 1, dtype=np.float64)
    h_norms[0] = float(np.linalg.norm(dh))
    c_norms[0] = float(np.linalg.norm(dc))
    for step in range(T - 1, -1, -1):
        _, dh, dc, _, _, _ = lstm_step_backward(dh, dc, caches[step])
        h_norms[T - step] = float(np.linalg.norm(dh))
        c_norms[T - step] = float(np.linalg.norm(dc))
    return h_norms, c_norms
```

## Common mistakes

- **Using `[i, f, o, g]` gate order instead of `[i, f, g, o]`** (`wrong_gate_order`): disagrees with `torch.nn.LSTMCell` and applies `tanh` and `sigmoid` to the wrong slices of `W_x`, `W_h`, and `b`.
- **Evaluating `1 / (1 + np.exp(-x))` directly** (`naive_sigmoid_overflow`): overflows `exp(1000)` to `inf` with a `RuntimeWarning` on large negative inputs.
- **Dropping the `dh_next` path into `dc_total`** (`drops_dh_to_dc`): setting `dc_total = dc_next` severs the gradient from `h_next` into the cell state and leaves `dc_prev` zero whenever `dc_next = 0`.
- **Dropping `dc_next` from `dc_total`** (`drops_dc_next`): breaks the additive cell highway so gradients never flow directly from `c_{t+1}` to `c_t`.
- **Using `dc_next * f` instead of `dc_total * f` for `dc_prev`** (`dc_prev_uses_dc_next`): loses the indirect gradient from `dh_next` through `tanh(c_next)` when passing back to `c_prev`.
- **Omitting `1 - tanh_c**2` in `dh_next -> dc_total`** (`missing_tanh_deriv_in_dc`): treats `tanh(c_next)` as the identity during backprop, inflating `dc_total` whenever `c_next` is non-zero.
- **Using `g * (1 - g)` on the `g` gate** (`sigmoid_deriv_on_g_gate`): applies the sigmoid derivative to the `tanh` candidate gate instead of `1 - g**2`.
- **Swapping `dW_x` and `dW_h` in the return tuple** (`swapped_weight_grads`): produces wrong shapes whenever `D != H` and wrong gradients whenever `D == H`.
- **Returning `h_norms` and `c_norms` in forward time order** (`reversed_norms_order`): places `||dc_0||` at index `0` and `||dc_last||` at index `T`.
- **Returning norm arrays of length `T` instead of `T + 1`** (`wrong_norms_length`): omits the `k = 0` entry (`||dh_last||_2`, `||dc_last||_2`).
- **Skipping shape checks in `lstm_step_forward` or `lstm_step_backward`** (`missing_shape_check`): allows mismatched or broadcastable inputs (such as `(1, H)` states or `(1,)` bias) to broadcast silently instead of raising `ValueError`.
- **Importing an autograd library** (`uses_autograd`): violates the module's no-autograd rule.

## Complexity

One `lstm_step_forward` or `lstm_step_backward` call takes $O(B H (D + H))$ time (four times the matrix-multiply work of a vanilla RNN step) and $O(B (D + H))$ cache memory. `lstm_state_grad_norms` unrolls $T$ steps forward and backward, taking $O(T B H (D + H))$ time and $O(T B (D + H))$ memory.

## In the wild

The LSTM cell with its constant error carousel was introduced in Hochreiter and Schmidhuber, "Long Short-Term Memory" (*Neural Computation* 9(8), 1997, pp. 1735-1780). Gers, Schmidhuber, and Cummins added the forget gate in "Learning to Forget: Continual Prediction with LSTM" (*Neural Computation* 12(10), 2000, pp. 2451-2471), and Jozefowicz, Zaremba, and Sutskever ("An Empirical Exploration of Recurrent Network Architectures", ICML 2015) showed empirically that initializing the forget-gate bias to a positive value (such as `1.0` or higher) prevents vanishing gradients early in training.

In PyTorch 2.15, `torch.nn.LSTMCell` lives in `torch/nn/modules/rnn.py` and dispatches to `_VF.lstm_cell`:

- **The same.** PyTorch packs all four gates into fused weights in `[i, f, g, o]` order and computes the exact equations $c' = f \odot c + i \odot g$ and $h' = o \odot \tanh(c')$.
- **Different.** PyTorch stores `weight_ih` and `weight_hh` transposed as `(4*H, D)` and `(4*H, H)` with two separate bias vectors `bias_ih` and `bias_hh`, initializes all weights and biases uniformly from $\mathcal{U}(-1/\sqrt{H}, 1/\sqrt{H})$ in `RNNCellBase.reset_parameters` (meaning users who want positive forget-gate bias set `bias_ih[H:2*H]` explicitly), and executes the four-gate pointwise update and backward pass inside a fused CUDA kernel on GPU (and decomposed ATen pointwise ops on CPU).

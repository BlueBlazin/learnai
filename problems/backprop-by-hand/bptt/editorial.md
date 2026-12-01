## The idea

An RNN over `T` time steps is an ordinary feed-forward DAG obtained by unrolling the same cell `T` times with shared weights `E, W, U, b, V, c`. Every variable used in more than one place receives the sum of the gradients arriving along all outgoing edges:

- Each hidden state $h_t$ feeds both the output head at step $t$ (giving `dh_out` from `affine_backward`) and the recurrent step $t + 1$ (giving `dh_next` from the previous iteration of the reverse loop, or `dh_last` at $t = T - 1$). Thus `dh_total = dh_out + dh_next` enters `rnn_step_backward`, and its output `dh_prev` becomes `dh_next` for step $t - 1$.
- Each parameter array in `params` feeds all `T` steps in parallel, so every step adds (`+=`) its local gradient into `grads[k]`.
- For `rnn_loss_and_grads`, the mean cross-entropy loss divides the sum of negative log-likelihoods by `N = B * T`. Because `softmax_cross_entropy_backward` already scales `dlogits` by `1 / (B * T)`, `rnn_backward` propagates that normalization automatically to every parameter gradient.

## Reference solution (Python)

```python
def rnn_forward(tokens, h0, params):
    t_raw = np.asarray(tokens)
    if not np.issubdtype(t_raw.dtype, np.integer):
        raise ValueError(f"tokens must have integer dtype, got {t_raw.dtype}")
    t_arr = t_raw.astype(np.int64, copy=False)
    if t_arr.ndim != 2 or t_arr.shape[0] == 0 or t_arr.shape[1] == 0:
        raise ValueError(f"tokens must be non-empty 2-D (B, T), got {t_arr.shape}")

    E = np.asarray(params["E"], dtype=np.float64)
    W = np.asarray(params["W"], dtype=np.float64)
    U = np.asarray(params["U"], dtype=np.float64)
    b = np.asarray(params["b"], dtype=np.float64)
    V = np.asarray(params["V"], dtype=np.float64)
    c = np.asarray(params["c"], dtype=np.float64)

    h = np.asarray(h0, dtype=np.float64)
    T = t_arr.shape[1]
    logits_steps = []
    step_caches = []
    out_caches = []
    for step in range(T):
        h, step_cache = rnn_step_forward(t_arr[:, step], h, E, W, U, b)
        logits_t, out_cache = affine_forward(h, V, c)
        logits_steps.append(logits_t)
        step_caches.append(step_cache)
        out_caches.append(out_cache)

    logits = np.stack(logits_steps, axis=1)
    param_shapes = {k: np.asarray(params[k], dtype=np.float64).shape for k in ("E", "W", "U", "b", "V", "c")}
    cache = (step_caches, out_caches, param_shapes, logits.shape, h.shape)
    return logits, h, cache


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
        grads["V"] += dV_t
        grads["c"] += dc_t
        dh_total = dh_out + dh_next
        dh_next, dE_t, dW_t, dU_t, db_t = rnn_step_backward(dh_total, step_caches[step])
        grads["E"] += dE_t
        grads["W"] += dW_t
        grads["U"] += dU_t
        grads["b"] += db_t
    return grads, dh_next


def rnn_loss_and_grads(tokens, targets, h0, params):
    logits, h_last, rnn_cache = rnn_forward(tokens, h0, params)
    loss, loss_cache = softmax_cross_entropy_forward(logits, targets)
    dlogits = softmax_cross_entropy_backward(loss_cache)
    grads, _ = rnn_backward(dlogits, rnn_cache)
    return loss, grads, h_last
```

Because `rnn_forward` only stores the opaque `step_caches` and `out_caches` returned by earlier lessons without unpacking them, any correct implementation of `affine-tanh-backward` and `rnn-step-backward` drops in cleanly.

## Common mistakes

- **Overwriting parameter gradients instead of accumulating** (`overwrites_weight_grads`): writing `grads["W"] = dW_t` passes when `T == 1` and silently drops steps `1..T-1` whenever `T > 1`.
- **Dropping the recurrent `dh_next` path** (`drops_dh_next_path`): passing only `dh_out` to `rnn_step_backward` truncates gradient flow to 1 step and zeroes out `dh0` for any upstream signal at later steps.
- **Dropping the output `dh_out` path** (`drops_dh_out_path`): passing only `dh_next` prevents loss gradients from logits at step `t` from reaching `E, W, U, b`, yielding all-zero recurrent gradients whenever `dh_last is None`.
- **Looping backward in forward order `0..T-1`** (`forward_time_order`): sends step `t`'s recurrent gradient forward to step `t + 1` instead of backward to step `t - 1`.
- **Ignoring `dh_last`** (`ignores_dh_last`): always initializing `dh_next` to zeros breaks any case with a non-zero upstream gradient into `h_last`.
- **Mixing mean loss with summed gradients** (`sum_not_mean_grad`): multiplying `dlogits` by `B * T` (or dividing loss by `B * T` without dividing gradients) inflates every gradient by `B * T`.
- **Skipping `dlogits` or `dh_last` shape checks** (`missing_dlogits_shape_check`): allows mismatched shapes to broadcast or crash with obscure indexing errors instead of raising `ValueError`.
- **Skipping `tokens` rank/empty/dtype checks** (`missing_tokens_validation`): fails to raise `ValueError` on empty sequences, 1-D/3-D tokens, or float/bool token arrays.
- **Importing an autograd library** (`uses_autograd`): violates the module's no-autograd rule.

## Complexity

Unrolling `T` steps takes $O(T B (D H + H^2 + H V))$ multiply-adds in both forward and backward passes. Memory for the saved caches scales linearly with sequence length as $O(T B (D + H))$ because every time step's intermediate hidden state and pre-activation must stay alive until the reverse pass reaches that step.

## In the wild

In PyTorch 2.15, calling `torch.nn.RNN` on CPU (`torch/nn/modules/rnn.py` -> `_VF.rnn_tanh` in `aten/src/ATen/native/RNN.cpp`) builds an autograd tape of per-step `TanhBackward0` nodes joined by `StackBackward0` (and uses a fused cuDNN backward kernel on CUDA). Unrolling `torch.nn.RNNCell` in a Python loop builds the exact same chain of per-step nodes dynamically.

- **The same.** Every time step saves its hidden state for backward, each shared weight tensor receives an `AccumulateGrad` sink that sums contributions from all `T` steps, and each hidden state `h_t` has two outgoing edges (to the output head and to step `t + 1`) whose gradients are summed in the autograd engine's `InputBuffer` before `TanhBackward0` runs.
- **Different.** To run truncated BPTT across long streams in PyTorch, you carry `h_last` into the next chunk as `h_last.detach()`: `detach()` returns a view sharing the same data with `grad_fn = None`, cutting the backward graph at the chunk boundary, which corresponds to calling `rnn_backward` with `dh_last = None` while passing `h_last` as the next chunk's `h0`. PyTorch's `nn.RNN` also supports multi-layer stacks, bidirectional passes, and `PackedSequence` for variable-length batches.

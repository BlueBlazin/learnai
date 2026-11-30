## The idea

An embedding lookup `out = E[tokens]` is a linear gather: each element of `tokens` copies one row of `E` into `out`. The transpose (vector-Jacobian product) of a gather is a **scatter-add**: start from a zero array `dE` of shape `E.shape`, and add each slice of `dx` into the row selected by the corresponding entry of `tokens`. Because NumPy evaluates `dE[tokens] += dx` by reading all indexed rows into a temporary, adding, and writing back (last write wins on duplicate indices), you must use `np.add.at(dE, tokens, dx)`, which accumulates unbuffered for every index occurrence across arbitrary leading ranks of `tokens`.

One RNN step composes embedding lookup, two affine projections with a shared bias, and `tanh`:

$$
x = E[\text{tokens}_t], \qquad a = x W + h_{\text{prev}} U + b, \qquad h_{\text{next}} = \tanh(a) .
$$

By the chain rule, pulling `dh_next` backward through `tanh_backward` gives $da = \text{dh\_next} \odot (1 - h_{\text{next}}^2)$. The sum $a = xW + h_{\text{prev}} U + b$ sends the same gradient $da$ into each term:

- $db = \sum_b da_{b, :}$ (summed across the batch axis, not averaged),
- $dW = x^\top da$ and $dx = da\, W^\top$,
- $dU = h_{\text{prev}}^\top da$ and $dh_{\text{prev}} = da\, U^\top$,
- $dE = \text{embedding\_backward}(dx, \text{emb\_cache})$.

## Reference solution (Python)

```python
def embedding_forward(tokens, E):
    E_arr = np.asarray(E, dtype=np.float64)
    if E_arr.ndim != 2:
        raise ValueError(f"E must be 2-D (vocab, D), got {E_arr.shape}")
    t_raw = np.asarray(tokens)
    if not np.issubdtype(t_raw.dtype, np.integer):
        raise ValueError(f"tokens must have integer dtype, got {t_raw.dtype}")
    t = t_raw.astype(np.int64, copy=False)
    vocab = E_arr.shape[0]
    if t.size > 0 and np.any((t < 0) | (t >= vocab)):
        raise ValueError(f"token indices out of range [0, {vocab})")
    out = E_arr[t]
    return out, (t, E_arr.shape)


def embedding_backward(dx, cache):
    tokens, E_shape = cache
    dx_arr = np.asarray(dx, dtype=np.float64)
    expected = (*tokens.shape, E_shape[1])
    if dx_arr.shape != expected:
        raise ValueError(f"expected dx shape {expected}, got {dx_arr.shape}")
    dE = np.zeros(E_shape, dtype=np.float64)
    np.add.at(dE, tokens, dx_arr)
    return dE


def rnn_step_forward(tokens_t, h_prev, E, W, U, b):
    t_raw = np.asarray(tokens_t)
    if t_raw.ndim != 1:
        raise ValueError(f"tokens_t must be 1-D (B,), got {t_raw.shape}")
    h_arr = np.asarray(h_prev, dtype=np.float64)
    W_arr = np.asarray(W, dtype=np.float64)
    U_arr = np.asarray(U, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64)
    x, emb_cache = embedding_forward(t_raw, E)
    B, D = x.shape
    if h_arr.ndim != 2 or W_arr.ndim != 2 or U_arr.ndim != 2 or b_arr.ndim != 1:
        raise ValueError(
            f"unexpected ndims: h_prev {h_arr.shape}, W {W_arr.shape}, U {U_arr.shape}, b {b_arr.shape}"
        )
    H = h_arr.shape[1]
    if (
        h_arr.shape != (B, H)
        or W_arr.shape != (D, H)
        or U_arr.shape != (H, H)
        or b_arr.shape != (H,)
    ):
        raise ValueError(
            f"incompatible shapes: x {x.shape}, h_prev {h_arr.shape}, "
            f"W {W_arr.shape}, U {U_arr.shape}, b {b_arr.shape}"
        )
    pre = x @ W_arr + h_arr @ U_arr + b_arr
    h_next, act_cache = tanh_forward(pre)
    return h_next, (x, h_arr, W_arr, U_arr, emb_cache, act_cache)


def rnn_step_backward(dh_next, cache):
    x, h_prev, W, U, emb_cache, act_cache = cache
    da = tanh_backward(dh_next, act_cache)
    db = np.sum(da, axis=0)
    dW = x.T @ da
    dU = h_prev.T @ da
    dx = da @ W.T
    dE = embedding_backward(dx, emb_cache)
    dh_prev = da @ U.T
    return dh_prev, dE, dW, dU, db
```

Notice how `rnn_step_forward` delegates token validation to `embedding_forward` and activation caching to `tanh_forward`, and `rnn_step_backward` delegates `dh_next` shape checking to `tanh_backward` and row accumulation to `embedding_backward`. None of the cached arrays is mutated in place.

## Common mistakes

- **Using `dE[tokens] += dx` instead of `np.add.at`** (`fancy_index_plus_equals`): silently drops duplicate token contributions, passing whenever all tokens in a batch are distinct and failing as soon as a token repeats.
- **Computing `dU = h_next.T @ da` instead of `h_prev.T @ da`** (`dU_uses_h_next`): pairs the post-activation output with `da` instead of the recurrent input `h_prev`.
- **Forgetting `.T` on `U` in `dh_prev`** (`dh_prev_untransposed_U`): computes `da @ U` instead of `da @ U.T`. Because `U` is square `(H, H)`, this bug never raises a shape error and is only caught numerically on non-symmetric `U`.
- **Transposing the wrong operand in `dW`** (`dW_wrong_transpose`): computes `da.T @ x` of shape `(H, D)` instead of `x.T @ da` of shape `(D, H)`.
- **Averaging `db` over the batch** (`db_averaged_not_summed`): divides `db` by `B` instead of summing across axis 0.
- **Skipping `tanh_backward`** (`forgets_tanh_backward`): treats `dh_next` as `da`, omitting the `(1 - h_next**2)` factor.
- **Skipping token dtype or range checks** (`missing_token_validation`): lets negative indices wrap around in NumPy or accepts float/bool arrays instead of raising `ValueError`.
- **Skipping shape checks** (`missing_shape_check`): lets broadcastable wrong shapes like `b` of shape `(1,)` or mismatched `dx` pass silently instead of raising `ValueError`.
- **Importing an autograd library** (`uses_autograd`): violates the module's no-autograd rule.

## Complexity

`embedding_forward` and `embedding_backward` take $O(N D)$ time (plus $O(V D)$ to zero-initialize `dE`), where $N = \text{tokens.size}$, $V = \text{vocab}$, and $D$ is the embedding width. `rnn_step_forward` and `rnn_step_backward` each take $O(B D H + B H^2)$ floating-point multiply-adds and cache $O(B D + B H + D H + H^2)$ floats (parameter arrays are cached by reference, not copied).

## In the wild

In PyTorch 2.15, `torch.nn.functional.embedding` records `EmbeddingBackward0`, which dispatches on CPU to `embedding_dense_backward` (`embedding_dense_backward_cpu` in `aten/src/ATen/native/Embedding.cpp`). A single tanh recurrent cell is `torch.nn.RNNCell` (`torch/nn/modules/rnn.py`), which calls `_VF.rnn_tanh_cell` (`rnn_tanh_cell` in `aten/src/ATen/native/RNN.cpp`).

- **The same.** `embedding_dense_backward_cpu` zero-initializes `grad_weight` of shape `(num_weights, embedding_dim)`, flattens `indices` and `grad_output`, and accumulates every occurrence of a repeated index into the corresponding row of `grad_weight`, leaving unused rows at zero. `rnn_tanh_cell` computes the same Elman step `tanh(x @ W_ih^T + b_ih + h @ W_hh^T + b_hh)` and differentiates through `TanhBackward0` and the linear terms.
- **Different.** PyTorch's `embedding_dense_backward` also supports `padding_idx` (skipping gradients for a designated pad token), `scale_grad_by_freq` (dividing each row's accumulated gradient by its occurrence count), and sparse gradient tensors (`sparse=True`) so optimizers only touch updated rows when `vocab` is huge. `torch.nn.RNNCell` stores weights transposed as `(H, D)` and `(H, H)` and keeps two separate bias vectors `bias_ih` and `bias_hh` (matching cuDNN's layout) rather than a single combined bias `b`.

Understanding scatter-add accumulation in `embedding_backward` directly explains why GPU embedding backward kernels require atomic adds or index-sorted reductions to avoid race conditions on repeated tokens.

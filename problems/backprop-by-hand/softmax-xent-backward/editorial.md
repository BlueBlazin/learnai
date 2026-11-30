## The idea

Subtracting the per-row maximum $m = \max_j z_j$ from every logit keeps all shifted values $s_k = z_k - m \le 0$. Then $e^{s_k} \in [0, 1]$ cannot overflow, and since at least one entry is $e^0 = 1$, the sum $\sum_j e^{s_j}$ lies in $[1, V]$ and cannot underflow to zero.

Writing `log_softmax(z)` as $s_k - \log \sum_j e^{s_j}$ avoids computing `np.log(softmax(z))`: a logit gap of `1000` makes `exp(-1000)` underflow to `0.0` in float64, turning `log(0.0)` into `-inf`, whereas the log-space formula stays exact.

For cross-entropy averaged over $N$ positions, differentiating $\ell(z, y) = -z_y + \log \sum_j e^{z_j}$ cancels the log-sum-exp denominator directly into the softmax probability $p_k$:

$$
\frac{\partial L}{\partial z} = (p - \operatorname{onehot}(y)) \cdot \frac{\text{dloss}}{N} .
$$

Reshaping `(*leading, V)` to `(N, V)` unifies 1-D, 2-D, and 3-D inputs so `bptt` can pass `(B, T, V)` logits straight into the loss without a loop over time.

## Reference solution (Python)

```python
def softmax(logits):
    z = np.asarray(logits, dtype=np.float64)
    if z.ndim < 1 or z.shape[-1] == 0:
        raise ValueError(f"logits must have ndim >= 1 and non-empty last axis, got {z.shape}")
    shifted = z - np.max(z, axis=-1, keepdims=True)
    ex = np.exp(shifted)
    return ex / np.sum(ex, axis=-1, keepdims=True)


def log_softmax(logits):
    z = np.asarray(logits, dtype=np.float64)
    if z.ndim < 1 or z.shape[-1] == 0:
        raise ValueError(f"logits must have ndim >= 1 and non-empty last axis, got {z.shape}")
    shifted = z - np.max(z, axis=-1, keepdims=True)
    lse = np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
    return shifted - lse


def softmax_cross_entropy_forward(logits, targets):
    z = np.asarray(logits, dtype=np.float64)
    if z.ndim < 1 or z.shape[-1] == 0:
        raise ValueError(f"logits must have ndim >= 1 and non-empty last axis, got {z.shape}")
    t_raw = np.asarray(targets)
    if not np.issubdtype(t_raw.dtype, np.integer):
        raise ValueError(f"targets must have integer dtype, got {t_raw.dtype}")
    t = t_raw.astype(np.int64, copy=False)
    if t.shape != z.shape[:-1] or t.size == 0:
        raise ValueError(
            f"expected non-empty targets of shape {z.shape[:-1]}, got {t.shape}"
        )
    vocab = z.shape[-1]
    if np.any((t < 0) | (t >= vocab)):
        raise ValueError(f"target indices out of range [0, {vocab})")

    flat_z = z.reshape(-1, vocab)
    flat_t = t.reshape(-1)
    n = flat_t.shape[0]
    log_probs = log_softmax(flat_z)
    loss = float(-np.mean(log_probs[np.arange(n), flat_t]))
    probs = np.exp(log_probs)
    return loss, (probs, flat_t, z.shape)


def softmax_cross_entropy_backward(cache, dloss=1.0):
    probs, flat_t, shape = cache
    n = flat_t.shape[0]
    dlogits = probs.copy()
    dlogits[np.arange(n), flat_t] -= 1.0
    dlogits *= float(dloss) / n
    return dlogits.reshape(shape)
```

Notice `dlogits = probs.copy()`: modifying `probs` in place would corrupt `cache`, causing any second backward call on the same cache to subtract `1.0` a second time. Also note `np.issubdtype(t_raw.dtype, np.integer)` rejects both floating-point arrays and `bool` arrays (`np.issubdtype(np.bool_, np.integer)` is `False`).

## Common mistakes

- **Naive `exp(z)` without max-shift** (`naive_exp_overflow`): overflows to `inf` above `709` in float64, producing `NaN` and runtime warnings at `z = 1000`.
- **Computing `log(softmax(z))`** (`log_of_softmax_underflow`): underflows `exp(-1000)` to `0.0` and returns `-inf` where the true log-probability is `-1000.0`.
- **Forgetting `/ N` in backward** (`missing_mean_division`): averages in the forward pass but sums in the backward pass, inflating gradients by a factor of `N`.
- **Dividing by vocab size `V` instead of position count `N`** (`divides_by_vocab_not_n`): confuses `probs.shape[1]` with `probs.shape[0]`.
- **Ignoring `dloss`** (`ignores_dloss`): assumes the upstream scalar gradient is always `1.0`, breaking scaled or combined losses.
- **Mutating cached `probs` in place** (`mutates_cached_probs`): passes a single backward call but returns wrong gradients if backward is invoked a second time with the same cache.
- **Skipping target validation** (`missing_target_validation`): allows negative indices (which silently wrap around in NumPy!) or float targets instead of raising `ValueError`.
- **Importing an autograd library** (`uses_autograd`): violates the module's no-autograd rule.

## Complexity

`softmax`, `log_softmax`, forward, and backward all take $O(N V)$ time and $O(N V)$ memory, where $N$ is the product of all leading dimensions and $V$ is the vocabulary size.

## In the wild

In PyTorch 2.15, `torch.nn.functional.cross_entropy` calls `torch._C._nn.cross_entropy_loss` (dispatched in `aten/src/ATen/native/Loss.cpp`), which composes `log_softmax` (`aten/src/ATen/native/SoftMax.cpp`) and `nll_loss` (`aten/src/ATen/native/LossNLL.cpp`). Inspecting `loss.grad_fn` shows `NllLossBackward0` feeding directly into `LogSoftmaxBackward0`.

- **The same.** Both compute shifted log-probabilities in log space so large logits stay finite, and the composition of PyTorch's two backward kernels reproduces the exact same formula. In `torch/_decomp/decompositions.py` (mirroring `SoftMax.cpp` and `LossNLL.cpp`), `nll_loss_backward` emits `-dloss / N` at the target class and `0` elsewhere, and `_log_softmax_backward_data` computes `grad_output - exp(output) * sum(grad_output, dim, keepdim=True)`. Substituting `sum(grad_output) = -dloss / N` gives `(-onehot + exp(log_p)) * (dloss / N) = (p - onehot) * (dloss / N)`.
- **Different.** PyTorch keeps `log_softmax` and `nll_loss` as two separate autograd nodes so `nll_loss` can support class weights, `ignore_index`, label smoothing, and `(N, C, d_1, ...)` channel-second layouts, whereas `backprop` puts the vocabulary axis last `(*leading, V)` and fuses both into one backward function that caches probabilities directly.

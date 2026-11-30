## The idea

In a tanh RNN, each backward step multiplies the incoming hidden-state gradient by $\operatorname{diag}(1 - h_t^2) U^\top$. Over $k$ steps, the product of these Jacobians shrinks exponentially when the spectral norm of $U$ is at most 1 (and even at 1, because $1 - h_t^2 < 1$ whenever $h_t \neq 0$) or grows exponentially when the spectral norm is large enough to overcome tanh saturation. `rnn_state_grad_norms` measures this product directly using the learner's own `rnn_step_forward` and `rnn_step_backward`, recording $\|dh_{T-k}\|_2$ for $k = 0, 1, \dots, T$.

To prevent exploding gradients from wrecking an update step, global L2 norm clipping computes the Euclidean norm of all parameter gradients concatenated into one vector, then scales every array by the single factor $\min(\text{max\_norm} / (\text{total\_norm} + \varepsilon), 1.0)$. Factoring out $m = \max_i |g_i|$ inside `global_grad_norm` avoids overflow on huge values (`1e200 ** 2` overflows float64 to `inf`, whereas `(3e200 / 4e200) ** 2 = 0.5625` is exact).

## Reference solution (Python)

```python
def global_grad_norm(grads):
    parts = [np.asarray(g, dtype=np.float64).ravel() for g in grads.values()]
    parts = [p for p in parts if p.size > 0]
    if not parts:
        return 0.0
    flat = np.concatenate(parts)
    scale = float(np.max(np.abs(flat)))
    if scale == 0.0 or not np.isfinite(scale):
        return scale
    scaled = flat / scale
    return float(scale * np.sqrt(np.sum(scaled * scaled)))


def clip_grad_norm(grads, max_norm, eps=1e-6):
    max_norm = float(max_norm)
    if max_norm < 0.0:
        raise ValueError(f"max_norm must be non-negative, got {max_norm}")
    if eps <= 0.0:
        raise ValueError(f"eps must be positive, got {eps}")
    total_norm = global_grad_norm(grads)
    clip_coef = min(max_norm / (total_norm + eps), 1.0)
    clipped = {k: np.asarray(g, dtype=np.float64) * clip_coef for k, g in grads.items()}
    return clipped, total_norm


def rnn_state_grad_norms(tokens, h0, E, W, U, b, dh_last):
    t_raw = np.asarray(tokens)
    if not np.issubdtype(t_raw.dtype, np.integer):
        raise ValueError(f"tokens must have integer dtype, got {t_raw.dtype}")
    t_arr = t_raw.astype(np.int64, copy=False)
    if t_arr.ndim != 2 or t_arr.shape[0] == 0 or t_arr.shape[1] == 0:
        raise ValueError(f"tokens must be non-empty 2-D (B, T), got {t_arr.shape}")

    h = np.asarray(h0, dtype=np.float64)
    dh = np.asarray(dh_last, dtype=np.float64)
    if dh.shape != h.shape:
        raise ValueError(f"expected dh_last shape {h.shape}, got {dh.shape}")

    T = t_arr.shape[1]
    caches = []
    for step in range(T):
        h, cache = rnn_step_forward(t_arr[:, step], h, E, W, U, b)
        caches.append(cache)

    norms = np.empty(T + 1, dtype=np.float64)
    norms[0] = float(np.linalg.norm(dh))
    for step in range(T - 1, -1, -1):
        dh, _, _, _, _ = rnn_step_backward(dh, caches[step])
        norms[T - step] = float(np.linalg.norm(dh))
    return norms
```

Notice that `clip_grad_norm` returns a fresh dictionary of new arrays (`np.asarray(g, dtype=np.float64) * clip_coef`), even when `clip_coef == 1.0`, so the caller's arrays are never mutated or aliased.

## Common mistakes

- **Clipping each array by its own norm** (`per_array_clipping`): scales different parameters by different factors, breaking the update direction and leaving the global norm above `max_norm`.
- **Squaring gradients directly without rescaling** (`overflows_on_huge_grads`): overflows float64 to `inf` on gradients near `1e200`, producing `0.0` or `NaN` after clipping.
- **Mutating the caller's `grads` dict or arrays in place** (`mutates_input_grads`): corrupts input gradients when the caller inspects or reuses them.
- **Dropping `eps` from the denominator** (`skips_eps_in_denominator`): disagrees with PyTorch at `total_norm == max_norm` and ignores custom `eps` values.
- **Elementwise value clipping with `np.clip`** (`elementwise_value_clip`): clamps individual coordinates to `[-max_norm, max_norm]` instead of rescaling by the global L2 norm, rotating the update vector.
- **Returning `norms` in forward time order `||dh_0|| .. ||dh_T||`** (`reversed_norms_order`): swaps `norms[0]` and `norms[T]` instead of indexing by `k` steps back from `T`.
- **Returning length `T` instead of `T + 1`** (`off_by_one_norms_length`): drops `norms[0] == ||dh_last||_2`.
- **Skipping validation on `max_norm < 0`, `eps <= 0`, or bad shapes** (`missing_validation`): accepts invalid thresholds or mismatched `dh_last` shapes instead of raising `ValueError`.
- **Importing an autograd library** (`uses_autograd`): violates the module's no-autograd rule.

## Complexity

`global_grad_norm` and `clip_grad_norm` take $O(P)$ time and memory, where $P$ is the total number of scalar gradient elements across all keys in `grads`. `rnn_state_grad_norms` runs `T` forward and `T` backward RNN steps, taking $O(T B (D H + H^2))$ time and $O(T B (D + H))$ cache memory.

## In the wild

Global L2 gradient norm clipping was formalized for recurrent networks in Pascanu, Mikolov, and Bengio, "On the difficulty of training Recurrent Neural Networks" (ICML 2013, arXiv:1211.5063). In PyTorch 2.15, `torch.nn.utils.clip_grad_norm_` lives in `torch/nn/utils/clip_grad.py`, split into `_get_total_norm` and `_clip_grads_with_norm_`.

- **The same.** `_clip_grads_with_norm_` computes the exact formula `clip_coef = max_norm / (total_norm + 1e-6)` and `clip_coef_clamped = torch.clamp(clip_coef, max=1.0)`, then multiplies every parameter gradient by `clip_coef_clamped`. `_get_total_norm` computes the L2 norm over all individual tensor norms, equivalent to the L2 norm of one concatenated vector.
- **Different.** PyTorch modifies `.grad` tensors in place (indicated by the trailing underscore), groups tensors by device and dtype to fuse work with `torch._foreach_norm` and `torch._foreach_mul_`, always multiplies by `clip_coef_clamped` (even when it equals `1.0`) to avoid a `if clip_coef < 1:` branch that would force a GPU-to-CPU synchronization, and offers `error_if_nonfinite=True` to halt training on `NaN` or `inf` norms.

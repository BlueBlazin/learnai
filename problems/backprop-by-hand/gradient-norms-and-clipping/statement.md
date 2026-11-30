After this lesson your library can measure how an RNN's hidden-state gradient decays or explodes across `T` backward steps and stabilize parameter updates with overflow-safe global L2 norm clipping matching PyTorch. This is the third and final lesson of the recurrence and diagnosis group; the training milestone in the next lesson clips every gradient step with `clip_grad_norm`.

## What is already in your file

From the previous lessons, your file has `rnn_step_forward` and `rnn_step_backward` (plus `bptt` and the layer primitives). `rnn_state_grad_norms` calls `rnn_step_forward` and `rnn_step_backward` directly without unpacking any caches.

Search the file for the comment line `# ---- gradient-norms-and-clipping ----`: all three stubs sit under it in one place.

## Mental model

Backpropagating a hidden-state gradient $dh_T$ backward through $k$ steps of a tanh RNN multiplies repeatedly by each step's recurrent Jacobian:

$$
dh_{T-k} = dh_T \prod_{j=0}^{k-1} \operatorname{diag}\!\left(1 - h_{T-j}^2\right) U^\top .
$$

Because $0 < 1 - h_t^2 \le 1$, each step scales the state gradient by at most the largest singular value of $U$, and strictly less whenever units saturate. Take a random orthogonal matrix $Q$ of size $H = 32$ and set $U = s Q$ over $T = 50$ steps starting from a unit-norm $dh_T$. Measuring $\|dh_{T-k}\|_2$ with your own `rnn_step_forward` and `rnn_step_backward` gives:

| scale $s$ | $k = 0$ | $k = 1$ | $k = 10$ | $k = 25$ | $k = 50$ |
|---|---|---|---|---|---|
| `0.5` | `1.0` | `0.475` | `5.49e-4` | `7.50e-9` | `4.36e-17` |
| `1.0` | `1.0` | `0.914` | `0.268` | `3.86e-2` | `1.84e-3` |
| `1.5` | `1.0` | `1.15` | `2.05` | `2.63` | `32.6` |
| `3.0` | `1.0` | `1.29` | `5.20` | `39.4` | `1.35e4` |

At $s = 0.5$ the gradient vanishes by 16 orders of magnitude; even at $s = 1.0$, tanh saturation shrinks it below $2 \times 10^{-3}$. At $s = 3.0$, it explodes past $10^4$, which throws an unclipped optimizer step far off the loss surface.

**Overflow-safe global L2 norm.** Given a parameter-gradient dictionary `grads`, treat all entries across all arrays as one concatenated vector $g$. Its global L2 norm is $\|g\|_2 = \sqrt{\sum_i g_i^2}$. Squaring $g_i$ directly overflows float64 when an exploding gradient exceeds $1.34 \times 10^{154}$ (for instance, `3e200 ** 2` becomes `inf`). Rescaling by $m = \max_i |g_i|$ keeps every squared term in $[0, 1]$:

$$
\|g\|_2 = m \sqrt{\sum_i \left(\frac{g_i}{m}\right)^2} .
$$

**Global norm clipping.** To bound the step size without distorting the direction of the combined parameter update, multiply every array in `grads` by one shared coefficient matching PyTorch's `clip_grad_norm_`:

$$
\text{clip\_coef} = \min\!\left(\frac{\text{max\_norm}}{\text{total\_norm} + \varepsilon},\; 1.0\right), \qquad \varepsilon = 10^{-6} .
$$

Because every gradient array receives the exact same scalar factor, the ratios between parameter gradients stay unchanged. Clipping each array by its own norm or clamping elements with `np.clip` bends the update direction.

> [!CHECK Suppose `grads = {"a": np.array([6.0, 0.0]), "b": np.array([0.0, 8.0])}` and `max_norm = 2.0` (with tiny $\varepsilon$). What is the ratio `||clipped["a"]|| / ||clipped["b"]||` under global norm clipping versus clipping each array independently to norm `2.0`?]
> Global norm clipping computes `total_norm = 10.0` and scales both arrays by `2 / (10 + 1e-6) ≈ 0.2`, giving norms `1.2` and `1.6`, whose ratio is `0.75` (identical to the original `6 / 8`). Clipping each array independently sets both norms to `2.0`, distorting the ratio to `1.0` and rotating the update vector.

## Specification

Write the bodies of the three stubs in the starter. Signatures are fixed, and none of the functions may mutate caller inputs.

```python
def global_grad_norm(grads): ...
def clip_grad_norm(grads, max_norm, eps=1e-6): ...
def rnn_state_grad_norms(tokens, h0, E, W, U, b, dh_last): ...
```

### `global_grad_norm(grads)`

- `grads` is a dict mapping names to array-like numeric values (convert each to float64).
- Return the global L2 norm $\sqrt{\sum_k \|g_k\|_2^2}$ across all elements of all arrays as a Python `float`, computed with max-rescaling so entries up to `1e200` do not overflow.
- Return `0.0` when `grads` is empty or every array in `grads` has zero elements (or all entries are `0.0`). If any entry is non-finite (`inf` or `nan`), return that non-finite float.

### `clip_grad_norm(grads, max_norm, eps=1e-6)`

- Convert `max_norm` to float; raise `ValueError` if `max_norm < 0` or `eps <= 0`.
- Compute `total_norm = global_grad_norm(grads)` and `clip_coef = min(max_norm / (total_norm + eps), 1.0)`.
- Return `(clipped_grads, total_norm)` where `clipped_grads` is a **new** dict mapping each key `k` in `grads` to a new float64 array `np.asarray(grads[k], dtype=np.float64) * clip_coef`, and `total_norm` is the pre-clipping norm as a Python `float`. Do not mutate `grads` or any array inside it.

### `rnn_state_grad_norms(tokens, h0, E, W, U, b, dh_last)`

- Require `tokens` to be a non-empty 2-D integer array of shape `(B, T)` with `B >= 1`, `T >= 1`, integer dtype (rejecting floats and booleans), and entries in `[0, vocab)`. Convert `h0`, `E`, `W`, `U`, `b`, and `dh_last` to float64, require `dh_last.shape == h0.shape`, and validate all RNN step shapes via `rnn_step_forward`. Raise `ValueError` on any violation.
- Unroll `rnn_step_forward` for `t = 0 .. T - 1` from `h0`, then run `rnn_step_backward` from `t = T - 1` down to `0` starting from `dh_last` (with zero intermediate output gradients).
- Return a float64 1-D array `norms` of shape `(T + 1,)` where `norms[k]` is $\|dh_{T-k}\|_2$ (the L2 norm over all elements of the `(B, H)` state gradient `k` steps back): `norms[0] == ||dh_last||_2` and `norms[T] == ||dh_0||_2`.

## Example

1. **Global norm clipping.** For `grads = {"W": np.array([[3.0, 0.0], [0.0, 0.0]]), "b": np.array([0.0, 4.0])}` with `max_norm = 2.0` and `eps = 1e-6`, `total_norm = 5.0` and `clip_coef = 2.0 / 5.000001 = 0.39999992`. Verify that `clipped["W"][0, 0]` is `1.19999976`, `clipped["b"][1]` is `1.59999968`, and `grads` is unchanged.
2. **State gradient norms.** Let `E = [[0.5, -0.5], [1.0, 0.0], [-0.5, 0.5]]`, `W = [[0.5, -0.5], [0.5, 0.5]]`, `b = [0.0, 0.0]`, `tokens = [[0, 1, 2]]`, `h0 = [[0.0, 0.0]]`, and `dh_last = [[1.0, 0.0]]`. With `U = [[0.0, 0.5], [-0.5, 0.0]]`, `rnn_state_grad_norms` returns `[1.0, 0.474228, 0.186478, 0.093239]`; with `U = [[0.0, 2.5], [-2.5, 0.0]]`, it returns `[1.0, 0.821050, 1.614282, 4.035704]`.

## Constraints

- All floating-point computations run in `numpy.float64`; token arrays are integer indices cast to `int64`.
- `global_grad_norm` and `clip_grad_norm` are checked against `torch.nn.utils.clip_grad_norm_` in float64 (`rtol = 1e-12`, `atol = 1e-12`).
- `rnn_state_grad_norms` is checked against `torch.autograd` (`rtol = 1e-10`, `atol = 1e-10`) and against the vanishing (`scale = 0.5, 1.0`) and exploding (`scale = 3.0`) regimes over `T = 50` steps.
- Do not import or reference any autodiff library (`torch`, `jax`, `mlx`, `autograd`, `tensorflow`).

## Why this matters

Exploding gradients in recurrent networks and deep transformers cause sudden loss spikes and NaN weights within a single step. Global norm clipping keeps training stable without changing the optimization direction, while inspecting state-gradient norms across time directly exposes why vanilla RNNs struggle to learn long-range dependencies and motivates the LSTM cell at the end of this module.

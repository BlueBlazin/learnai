After this lesson your library can compute numerically stable `softmax` and `log_softmax` along the last axis and run the fused forward and backward pass of mean cross-entropy loss on logits of arbitrary leading shape `(*leading, V)`. This is the third and final lesson of the checking and layers group; every loss computation in the RNN lessons calls these functions directly.

## What is already in your file

From the earlier lessons, your file has `numeric_grad`, `rel_error`, `check_grad`, and the `affine`/`tanh` layer pair. Use `check_grad` on `softmax_cross_entropy_forward` and `softmax_cross_entropy_backward` before submitting.

Search the file for the comment line `# ---- softmax-xent-backward ----`: all four stubs sit under it in one place.

## Mental model

Given a vector of unnormalized scores (logits) $z \in \mathbb{R}^V$, softmax maps them to probabilities $p_k = e^{z_k} / \sum_{j=0}^{V-1} e^{z_j}$. Evaluating $e^{z_k}$ directly fails in float64 whenever $z_k > 709$ (overflow to `inf`, yielding `inf / inf = NaN`) or all $z_k < -745$ (underflow to `0 / 0 = NaN`).

Subtracting the row maximum $m = \max_j z_j$ leaves the mathematical value unchanged because $e^{-m}$ cancels between numerator and denominator. Let $s_k = z_k - m$. Now every $s_k \le 0$, so $e^{s_k} \in [0, 1]$ never overflows, and at least one entry satisfies $s_k = 0$, so $\sum_j e^{s_j} \ge 1$ never underflows to zero:

$$
\operatorname{softmax}(z)_k = \frac{e^{s_k}}{\sum_{j=0}^{V-1} e^{s_j}}, \qquad
\operatorname{log\_softmax}(z)_k = s_k - \log \sum_{j=0}^{V-1} e^{s_j} .
$$

Keeping `log_softmax` in log space avoids a second failure mode. On $z = [0.0, -1000.0]$, $e^{-1000}$ underflows to `0.0` in float64, so `np.log(softmax(z))` returns `[0.0, -inf]` even though the exact log-probability `-1000.0` is an ordinary finite float64 number. The log-space formula gives `[-0.0, -1000.0]` cleanly.

For a single position with logits $z \in \mathbb{R}^V$ and integer target class $y \in \{0, \dots, V - 1\}$, the negative log-likelihood loss is:

$$
\ell(z, y) = -\operatorname{log\_softmax}(z)_y = -z_y + \log \sum_{j=0}^{V-1} e^{z_j} .
$$

Differentiating with respect to each logit $z_k$ produces an exact cancellation:

$$
\frac{\partial \ell}{\partial z_k} = -\mathbf{1}[k = y] + \frac{e^{z_k}}{\sum_{j=0}^{V-1} e^{z_j}} = p_k - \mathbf{1}[k = y] .
$$

When `logits` has arbitrary leading dimensions `(*leading, V)` with $N = \prod \text{leading}$ total positions (for example `N = 1` for 1-D `(V,)`, `N = B` for 2-D `(B, V)`, or `N = B * T` for 3-D `(B, T, V)`), the forward loss averages $\ell$ over all $N$ positions. Multiplying by the upstream scalar gradient `dloss` gives:

$$
\frac{\partial L}{\partial z} = (p - \operatorname{onehot}(y)) \cdot \frac{\text{dloss}}{N} .
$$

Computing `p = np.exp(log_probs)` from shifted `log_softmax` keeps both forward loss and backward gradient finite even at logits of $\pm 1000$, and never divides by a near-zero probability.

> [!CHECK A 3-D logit tensor has shape `(2, 3, 5)` (batch 2, time 3, vocab 5) with mean cross-entropy loss and `dloss = 1.0`. What factor divides `(p - onehot)`, and what is the sum of `dlogits` along the last axis?]
> The divisor is $N = 2 \times 3 = 6$ (all positions across the leading axes, not `B = 2` and not `V = 5`). Every slice along `axis=-1` sums to `0.0`, because `p` sums to `1` and `onehot` sums to `1`.

## Specification

Write the bodies of the four stubs in the starter. The signatures are fixed. The `cache` passed from `softmax_cross_entropy_forward` to `softmax_cross_entropy_backward` is opaque and must not be mutated by backward.

```python
def softmax(logits): ...
def log_softmax(logits): ...
def softmax_cross_entropy_forward(logits, targets): ...
def softmax_cross_entropy_backward(cache, dloss=1.0): ...
```

### `softmax(logits)` and `log_softmax(logits)`

- Convert `logits` to float64. Raise `ValueError` if `logits.ndim < 1` or `logits.shape[-1] == 0`.
- Apply along `axis=-1` using the max-shifted formulations above and return a float64 array of shape `logits.shape`.
- Both must stay finite without overflow or spurious `-inf` for finite logits up to $\pm 10^4$ and wide gaps such as `[0.0, -1000.0]`.

### `softmax_cross_entropy_forward(logits, targets)`

- Convert `logits` to float64; require `logits.ndim >= 1` and `V = logits.shape[-1] >= 1`.
- Convert `targets` with `np.asarray(targets)`. Require an integer dtype (`np.issubdtype(t.dtype, np.integer)` so floats and booleans raise `ValueError`), shape equal to `logits.shape[:-1]`, at least one element (`t.size >= 1`), and every entry in `[0, V)`. Raise `ValueError` on any violation.
- Return `(loss, cache)` where `loss` is a Python `float` equal to the mean negative log-probability across all $N = \text{targets.size}$ positions, and `cache` is an opaque object for `softmax_cross_entropy_backward`.

### `softmax_cross_entropy_backward(cache, dloss=1.0)`

- `cache` is returned by `softmax_cross_entropy_forward` and `dloss` is the scalar upstream gradient (default `1.0`).
- Return `dlogits` as a float64 array of the original `logits.shape` equal to `(p - onehot) * (float(dloss) / N)`.
- Do not mutate `cache`: calling `softmax_cross_entropy_backward` multiple times on the same `cache` (with the same or different `dloss`) must return exact results every time.

## Example

Take `logits` of shape `(2, 3)` (`N = 2`, `V = 3`) and `targets = np.array([2, 0])`:

```python
logits = np.array([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]])
targets = np.array([2, 0])
```

- `softmax(logits)` returns `[[0.090031, 0.244728, 0.665241], [0.333333, 0.333333, 0.333333]]`.
- `log_softmax(logits)` returns `[[-2.407606, -1.407606, -0.407606], [-1.098612, -1.098612, -1.098612]]`.
- `loss` averages `-(-0.407606)` and `-(-1.098612)` to `0.753109`.
- On row 1 (`target = 0`, `p = [1/3, 1/3, 1/3]`), subtracting `1` at class 0 and dividing by `N = 2` gives `[-0.333333, 0.166667, 0.166667]`. Work out row 0 (`target = 2`) yourself and confirm that `dlogits[0, 2] = -0.167380` and that each row sums to `0`.

## Constraints

- All floating-point computations run in `numpy.float64`; targets are converted to `int64`.
- Outputs and gradients are checked against `torch.nn.functional.cross_entropy` and `torch.autograd` in float64 (`rtol = 1e-10`, `atol = 1e-10`) and against central finite differences (`tol = 1e-7`).
- Extreme logit tests (magnitudes up to `1000.0`) run with NumPy warnings treated as errors, so no overflow or divide-by-zero warning may occur.
- Do not import or reference any autodiff library (`torch`, `jax`, `mlx`, `autograd`, `tensorflow`).

## Why this matters

Every language model ends with a cross-entropy loss over a 3-D `(B, T, V)` logit tensor. Differentiating `softmax` and `log` separately would construct a $V \times V$ Jacobian per position and divide by probabilities that can be $10^{-300}$. Fusing them collapses the backward pass to a single subtraction `(p - onehot) * (dloss / N)` in $O(N V)$ time with full numerical stability.

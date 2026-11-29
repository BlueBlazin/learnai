Implement three functions that use a boolean mask to select which entries of a tensor count. Masked-out entries can hold any float32 value, including `inf`, `-inf`, and `NaN`, and none of those values may affect the result.

## Specification

```python
def fill_masked(scores, keep): ...
def masked_mean(x, mask): ...
def masked_max(x, mask): ...
```

**`fill_masked(scores, keep)`** takes a 2D tensor `scores` with `B` rows and `V` columns, along with a boolean mask `keep` of the same shape. It returns a tensor of shape `(B, V)` that keeps `scores[b, v]` where `keep[b, v]` is true and replaces every other entry with $-\infty$:

$$
\text{out}[b, v] = \begin{cases} \text{scores}[b, v] & \text{if keep}[b, v], \\ -\infty & \text{otherwise.} \end{cases}
$$

The fill value must be exact `-inf`. A large finite number such as `-1e9` is not accepted.

**`masked_mean(x, mask)`** takes a 3D tensor `x` of shape `(B, T, D)` representing `B` rows of `T` steps with `D` features each. Its boolean `mask` has shape `(B, T)`, where `mask[b, t]` is true when step `t` of row `b` is kept. Let $n_b$ be the number of kept steps in row `b`. The function returns the mean over the kept steps for each row and feature, with shape `(B, D)`:

$$
\text{out}[b, d] = \frac{1}{n_b} \sum_{t\,:\,\text{mask}[b, t]} x[b, t, d] .
$$

If a row keeps no steps ($n_b = 0$), its output is all zeros.

**`masked_max(x, mask)`** takes the same `x` and `mask` arguments and returns the largest kept value for each row and feature, with shape `(B, D)`:

$$
\text{out}[b, d] = \max_{t\,:\,\text{mask}[b, t]} x[b, t, d] .
$$

If a row keeps no steps, its output is $-\infty$ in every feature.

Kept entries in `scores` and `x` are always finite, while masked-out entries may be any float32 value (including `inf`, `-inf`, and `NaN`). Output shapes must remain `(B, V)` and `(B, D)` even when `B`, `T`, `V`, or `D` is 1.

## Shapes

| name | shape | dtype |
|---|---|---|
| `scores` | `(B, V)` | float32 |
| `keep` | `(B, V)` | bool |
| result of `fill_masked` | `(B, V)` | float32 |
| `x` | `(B, T, D)` | float32 |
| `mask` | `(B, T)` | bool |
| result of `masked_mean`, `masked_max` | `(B, D)` | float32 |

## Mental model

A boolean mask marks which entries belong to a computation. To keep tensor shapes fixed while ignoring dropped entries (even if they hold `inf`, `-inf`, or `NaN`), select with `where(mask, x, fill)` and choose `fill` to be the reduction's **identity element**: `0.0` for sum/mean, `-inf` for max or softmax, and `+inf` for min.

Suppose a single row is `x = [-2.0, inf, -5.0]` with `keep = [True, False, True]`:

| operation | intermediate / output | result for sum / max | why |
|---|---|---|---|
| `x * keep` | `[-2.0, NaN, -5.0]` | `NaN` / `NaN` | `0 * inf = NaN` poisons the reduction |
| `where(keep, x, 0.0)` | `[-2.0, 0.0, -5.0]` | sum `-7.0`, max `0.0` (wrong) | `0.0` is neutral for sum, but beats negative values in max |
| `where(keep, x, -inf)` | `[-2.0, -inf, -5.0]` | sum `-inf` (wrong), max `-2.0` | `-inf` loses to every finite value in max |
| `x[keep]` | `[-2.0, -5.0]` | variable-length 1D | drops batch structure; unsupported in MLX and `jax.jit` |

> [!WARNING]
> Multiplying by a mask is not selection because `0 * inf` and `0 * nan` produce `NaN`. In PyTorch and MLX, `x * mask` produces `NaN` wherever a masked-out entry is non-finite, which then poisons a sum or max. JAX does the same when the mask broadcasts against `x`, and returns `0` only when a boolean mask has the exact shape of `x`.

> [!CHECK If `x = [-3.0, -1.0, 5.0]` and `keep = [True, True, False]`, what does `where(keep, x, 0.0).max()` return vs. `where(keep, x, float("-inf")).max()`?]
> `0.0` vs. `-1.0`. Filling with `0.0` inserts a fake zero that beats all negative kept values; filling with `-inf` returns the true maximum `-1.0`.

> [!CHECK In `masked_mean`, why is clamping the kept count with `max(count, 1)` cleaner than dividing by `count + 1e-8`?]
> When `count == 0`, the masked sum is `0.0`, so `0.0 / 1` yields exact `0.0`, while every non-empty row (`count >= 1`) keeps its exact integer denominator with zero bias.

## Toolkit

> [!FRAMEWORK torch]
> - `torch.where(cond, a, b)` selects `a` where `cond` is True and `b` elsewhere without running arithmetic on the unchosen entry (broadcasts all three arguments; accepts scalars like `0.0` and `float("-inf")`).
> - `mask[:, :, None]` gives a `(B, T)` mask shape `(B, T, 1)` so it aligns with `(B, T, D)`.
> - `mask.sum(dim=1)` counts True entries per row; `count.clamp(min=1)` guards against division by zero.
> - `t.amax(dim=1)` returns the maximum values along axis 1 directly (unlike `t.max(dim=1)`, which returns a `(values, indices)` tuple).

> [!FRAMEWORK jax]
> - `jnp.where(cond, a, b)` selects `a` where `cond` is True and `b` elsewhere without running arithmetic on the unchosen entry (broadcasts all three arguments; accepts scalars like `0.0` and `-jnp.inf`).
> - `mask[:, :, None]` gives a `(B, T)` mask shape `(B, T, 1)` so it aligns with `(B, T, D)`.
> - `mask.sum(axis=1)` counts True entries per row; `jnp.maximum(count, 1)` guards against division by zero.
> - `t.max(axis=1)` returns the maximum values along axis 1.

> [!FRAMEWORK mlx]
> - `mx.where(cond, a, b)` selects `a` where `cond` is True and `b` elsewhere without running arithmetic on the unchosen entry (broadcasts all three arguments; accepts scalars like `0.0` and `float("-inf")`).
> - `mask[:, :, None]` gives a `(B, T)` mask shape `(B, T, 1)` so it aligns with `(B, T, D)`.
> - `mask.sum(axis=1)` counts True entries per row; `mx.maximum(count, 1)` guards against division by zero.
> - `t.max(axis=1)` returns the maximum values along axis 1.

> [!WORKED Worked micro-example: masked minimum over each row of a 2D matrix]
> Suppose `a = [[3.0, nan, -1.0], [inf, -inf, 2.0]]` (shape `(2, 3)`) and `keep = [[True, False, True], [False, False, False]]`, and we want the minimum kept entry per row (`+inf` if no entry is kept).
>
> ```python
> # 1. Replace dropped entries with +inf (the identity element for min) using where.
> clean = where(keep, a, float("inf"))  # [[3.0, inf, -1.0], [inf, inf, inf]]
>
> # 2. Reduce along axis 1: row 0 gives -1.0, and the empty row 1 naturally gives +inf.
> out = clean.min(axis=1)  # [-1.0, inf] (use .amin(dim=1) in PyTorch)
> ```

## Example

```python
scores = [[1.0, 2.0, inf, 4.0], [nan, -1.0, 0.5, -inf]]
keep = [[True, True, False, False], [False, True, True, False]]
fill_masked(scores, keep)
# [[ 1.0,  2.0, -inf, -inf],
#  [-inf, -1.0,  0.5, -inf]]

x = [
    [[0.0, 1.0], [inf, nan], [20.0, 21.0], [30.0, -inf]],
    [[100.0, 101.0], [110.0, 111.0], [120.0, 121.0], [130.0, 131.0]],
    [[200.0, 201.0], [nan, 211.0], [220.0, -inf], [230.0, 231.0]],
]  # shape (3, 4, 2); finite entries are 100*b + 10*t + d
mask = [
    [True, False, True, False],  # steps 0 and 2
    [False, False, False, True],  # step 3
    [False, False, False, False],  # nothing
]
masked_mean(x, mask)
# [[ 10.0,  11.0],                   # (0 + 20) / 2 and (1 + 21) / 2
#  [130.0, 131.0],                   # one step: divided by 1, not by T = 4
#  [  0.0,   0.0]]                   # no step kept
masked_max(x, mask)
# [[ 20.0,  21.0],
#  [130.0, 131.0],
#  [ -inf,  -inf]]                   # no step kept
```

Row 0 drops the step `[inf, nan]`. Multiplying by a float mask turns that step into `[nan, nan]`, which makes the row's mean and max `NaN`.

## Constraints

- `fill_masked` and `masked_max` copy values directly and are checked for exact equality. `masked_mean` is checked with a relative tolerance of `1e-4` and an absolute tolerance of `1e-6`.
- Each dimension size (`B`, `T`, `V`, `D`) is between 1 and 16. Any size can be 1, and any two sizes can be equal.
- Kept entries lie in $[-1000, 1000]$.
- No Python loops are needed.

## Why this matters

Causal and Padding Masks applies `fill_masked` to attention scores, where a finite stand-in for `-inf` leaks probability mass into masked positions. Sequence Log-Likelihood and Perplexity sums log-probabilities over real tokens where masked positions can hold `-inf`, so it must select with `where`.

Pooling and Normalizing Embeddings averages hidden states over real tokens, dividing by each sequence's real length rather than the padded length. In serving systems, masked positions often hold uninitialized padding or logits already set to `-inf` by an earlier filter. A reduction that multiplies by a mask appears to work during testing and silently returns `NaN` once a batch contains one of those values.

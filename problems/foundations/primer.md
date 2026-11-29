Every problem in Foundations rests on four numerical and shape invariants. Getting the algebra right on small, clean inputs is the easy half; keeping the arithmetic finite at float32 extremes and aligned across padded batches is what separates a reference implementation from a silent serving bug.

## 1. Numerical stability via max-rescaling

Float32 overflows to `inf` above $3.4 \times 10^{38}$: `exp(x)` overflows once $x > 88.7$, and `x * x` overflows once $|x| > 1.8 \times 10^{19}$. Whenever a formula is invariant to a shift or a positive scale factor, pull out the per-slice maximum before applying the nonlinear step.

![Float32 overflow thresholds on a log scale. Shifting by the maximum keeps exp arguments at most 0, and scaling pulls squares into [0, 1].](assets/float32-rescale.svg)

| operation | invariance | stable form | what it prevents |
|---|---|---|---|
| `softmax` | shift by $m = \max_j x_j$ | $e^{x_i - m} / \sum_j e^{x_j - m}$ | `exp` overflow (`inf / inf`) and underflow (`0 / 0`) |
| `log_softmax` | shift by $m = \max_j x_j$ | $(x_i - m) - \log \sum_j e^{x_j - m}$ | `log(0) = -inf` on small-probability logits |
| `rms_norm` | scale by $s = \max(1, \max_j \lvert x_j \rvert)$ | $u = x / s$, denominator $\sqrt{\text{mean}(u^2) + \varepsilon / s^2}$ | float32 overflow in $x^2$ without leaving float32 |
| `silu` | sign of exponent | $x / (1 + e^{-x})$ | `inf / inf = NaN` at large positive $x$ |

In every normalization layer, keep track of two exact checkpoint conventions: add $\varepsilon$ **inside** the square root, and divide variance by $d$ (population variance, not Bessel's $d - 1$, which is PyTorch's default in `torch.var`).

## 2. `-inf` masking semantics

Attention and log-likelihood masks represent forbidden positions with exact `-inf`, never a finite stand-in like `-1e9`.

![Causal right-padded mask for length 3 with key k3 padded. Future and padding entries hold $-\infty$, while diagonal (q3, k3) stays 0 to prevent NaN.](assets/mask-semantics.svg)

- **Before `softmax`:** add `0.0` at allowed entries and `-inf` at disallowed entries. After shifting by a finite row maximum $m$, `(-inf) - m` stays `-inf`, so `exp(-inf) = 0.0` removes the position completely.
- **Avoid all-`-inf` rows:** if every entry in a softmax slice is `-inf`, the row maximum is `-inf` and `(-inf) - (-inf)` produces `NaN`. In causal padding masks, keeping the main diagonal (`j == i`) open guarantees every padding query has at least one `0.0` entry.
- **After `log_softmax`:** select valid positions with `where(counted, logp, 0.0)` before summing.

> [!WARNING]
> Never zero out masked values by multiplying with a boolean or 0/1 mask. In IEEE 754 arithmetic, `0.0 * (-inf)` evaluates to `NaN` and corrupts the entire reduction.

## 3. Layout conventions: `(B, H, T, d)` vs `(B, T, H, d)`

Linear projections operate on token vectors of shape `(B, T, D)` where $D = H \cdot d$. Multi-head attention operates on head-major tensors of shape `(B, H, T, d)` so each head `h` sees its own `(T, d)` sequence and attention scores have shape `(B, H, T, S)` (Figure 3, top).

- **`split_heads`:** split the last axis first with `reshape(B, T, H, d)`, then swap axes `1` and `2` to reach `(B, H, T, d)`.
- **`merge_heads`:** undo those two steps in reverse order: swap axes `1` and `2` back to `(B, T, H, d)`, then merge the last two axes with `reshape(B, T, H * d)`.
- **Contiguity:** swapping axes changes strides without copying data. Always call `reshape` (never bare `view` in PyTorch) after a transpose or `swapaxes`.

Reshaping `(B, T, D)` directly into `(B, H, T, d)` without swapping axes produces the right shape with scrambled tokens and features.

## 4. Padding side symmetry

Batched sequences have variable lengths `lengths[b]` inside a rectangular width `T`. The two padding conventions mirror each other cleanly (Figure 3, bottom):

![Top: reshape and transpose map linear tokens to head-major tensors. Bottom: right padding ends at `len - 1`, while left padding ends at `T - 1`.](assets/layout-and-padding.svg)

| convention | typical use | real token positions | last real token index |
|---|---|---|---|
| `padding_side == "right"` | training, scoring, embeddings | $j < \text{lengths}[b]$ | `lengths[b] - 1` |
| `padding_side == "left"` | batched autoregressive decode | $j \ge T - \text{lengths}[b]$ | `T - 1` (final column) |

Two rules hold regardless of padding side:
- **Padding masks columns (keys), not rows (queries):** broadcast the `(B, T)` real-token mask as `real[:, None, :]` against the `(T, T)` causal mask so real queries never read padding keys, and add the `(B, 1, T, T)` head axis so the mask broadcasts across all `H` heads.
- **Use paired indexing for per-row positions:** `logits[arange(B), last]` reads one `(V,)` vector per batch item. Slicing with `logits[:, last]` reads every row's index for every batch item, yielding `(B, B, V)`.

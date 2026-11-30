After this lesson your library runs the forward pass and cross-entropy loss of a recurrent language model from scratch, matching PyTorch on both the `python` device and the opaque-buffer device. This is the milestone of `dyad`: every piece you built across the module, from storage and strides to broadcasting, `matmul`, `gather`, `stack`, and devices, works together in one real computation.

## What is already in your file

Everything the model needs is already in your library:

- Reductions and masks: `amax`, `sum`, `mean`, `abs`, `masked_fill`, `exp`, `log`, `tanh`, `add_`, `to(float32)`.
- Shape and indexing: `squeeze`, `unsqueeze`, `embedding[tokens[:, step]]` (integer-tensor indexing), `gather`, and `stack`.
- Linear algebra and broadcasting: `@`, `+`, `-`, and `math.inf` (`math` is already imported).

Search the file for `# ---- dyad-forward-pass ----`: the three stubs sit under it in two places (inside `Tensor` for `logsumexp`, and at module level for `rnn_language_model_logits` and `rnn_language_model_loss`).

## Mental model

**Why `logsumexp` shifts by the maximum.** Cross-entropy needs $\log \sum_j e^{x_j}$ over the vocabulary axis. When a logit reaches `1000.0`, `exp(1000.0)` overflows to `inf` even though $\log(e^{1000} + e^{1000} + e^{999}) \approx 1000.86$ is completely finite. Factoring out $m = \max_j x_j$ gives an identical value whose largest exponent is $0$:

$$
\log \sum_j e^{x_j} = m + \log \sum_j e^{x_j - m} .
$$

When $m$ is $+\infty$ or $-\infty$, subtracting $m$ from an infinite entry produces $\infty - \infty = \text{NaN}$. Replacing any infinite entry of $m$ with $0.0$ before subtracting leaves the infinite entries untouched so $+\infty$ stays $+\infty$ and an all-$-\infty$ slice evaluates to $\log(0) = -\infty$.

> [!CHECK What does `m + log(sum(exp(x - m)))` produce for the row `[-inf, -inf, -inf]` if infinite entries of `m` are NOT replaced by `0.0`?]
> `nan`. Here `m = -inf`, so `x - m` is `(-inf) - (-inf) = nan`, and `exp(nan)` and `sum` propagate `nan`. Replacing infinite entries of `m` with `0.0` gives `x - 0.0 = [-inf, -inf, -inf]`, whose `exp` is `[0, 0, 0]`, whose `log(0)` is `-inf`, and `-inf + 0.0 = -inf`.

**The RNN language model.** Given a batch of $B$ token sequences of length $T$ over a vocabulary of size $V$, an embedding size $D$, and a hidden size $H$, each step looks up the current token's embedding row, updates the recurrent state, and projects to vocabulary logits.

![Each step embeds tokens[:, t], updates h via tanh(x @ W + h @ U + b), and projects logits h @ V + c. Stacking the T steps along axis 1 feeds logsumexp, gather, and mean cross-entropy.](assets/rnn-forward.svg)

## Specification

```python
class Tensor:
    def logsumexp(self, dim, keepdim=False): ...

def rnn_language_model_logits(embedding, W, U, b, V, c, tokens, h0): ...
def rnn_language_model_loss(embedding, W, U, b, V, c, tokens, targets, h0): ...
```

### `Tensor.logsumexp(self, dim, keepdim=False)`

Computes $\log \sum e^x$ over `dim` without overflowing, matching PyTorch 2.15.

- `dim` is an int (negative allowed) or a tuple of ints, with **no default** (calling `x.logsumexp()` raises `TypeError`). Out-of-range `dim` raises `IndexError`; duplicate axes raise `RuntimeError`.
- Non-floating inputs (`int64`, `bool`) are cast to `float32` first. `float32` and `float64` keep their dtype.
- If `self.numel() == 0`, compute without taking a maximum (`x.exp().sum(dim, keepdim).log()`), so a reduced size-0 axis yields `-inf`.
- Otherwise, let `top = x.amax(dim, keepdim=True)`, replace any `top` entry whose `abs()` is `inf` with `0.0`, compute `total = (x - top).exp().sum(dim, keepdim)`, and add `top` (squeezed on `dim` when `keepdim` is false) **in place** to `total.log()`.
- As in PyTorch, adding in place means an empty tuple `dim=()` with `keepdim=False` raises `RuntimeError` on any non-empty tensor with at least one axis (because `amax(())` reduces every axis to size 1 and `squeeze(())` squeezes none), while succeeding on 0-d tensors or when `keepdim=True`.

### `rnn_language_model_logits(embedding, W, U, b, V, c, tokens, h0)`

Runs a single-layer tanh RNN language model over $T \ge 1$ steps and returns logits of shape `(B, T, vocab)` with the weights' dtype and device.

| argument | shape | dtype | role |
|---|---|---|---|
| `embedding` | `(vocab, D)` | float | token embedding table |
| `W` | `(D, H)` | float | input-to-hidden weights |
| `U` | `(H, H)` | float | hidden-to-hidden weights |
| `b` | `(H,)` | float | hidden bias |
| `V` | `(H, vocab)` | float | hidden-to-logits weights |
| `c` | `(vocab,)` | float | logits bias |
| `tokens` | `(B, T)` | int64 | input token ids |
| `h0` | `(B, H)` | float | initial hidden state |

Starting with $h = h_0$, for each step $t = 0, \ldots, T - 1$:

1. Look up $x_t = \text{embedding}[\text{tokens}[:, t]]$, shape `(B, D)`.
2. Update $h = \tanh(x_t W + h U + b)$, shape `(B, H)`.
3. Project $\text{logits}_t = h V + c$, shape `(B, vocab)`.

Stack the $T$ logit tensors along axis `1` to return shape `(B, T, vocab)`.

### `rnn_language_model_loss(embedding, W, U, b, V, c, tokens, targets, h0)`

Takes the arguments of `rnn_language_model_logits` plus `targets` (int64, shape `(B, T)`).

1. Compute `logits` of shape `(B, T, vocab)`.
2. Compute log-probabilities along the vocabulary axis: `log_probs = logits - logits.logsumexp(2, keepdim=True)`.
3. Gather the log-probability of each target token: `picked = log_probs.gather(2, targets.unsqueeze(2))`, shape `(B, T, 1)`.
4. Return `-picked.mean()`, a 0-d tensor of the weights' dtype and device.

## Example

**`logsumexp` in float64:**

```python
s = dd.tensor([[1.0, 2.0, 3.0], [1000.0, 1000.0, 999.0]], dtype=dd.float64)
s.logsumexp(1)                     # [3.4076059644443806, 1000.8619948040582]

inf = float("inf")
dd.tensor([[inf, 1.0, -inf], [-inf, -inf, -inf]], dtype=dd.float64).logsumexp(1)
# [inf, -inf]
```

**RNN forward pass (`B = 1, T = 2, D = 3, H = 2, vocab = 4`, float64):**

```python
emb = dd.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, -1.0, 0.5]], dtype=dd.float64)
W = dd.tensor([[0.5, -0.5], [1.0, 0.5], [-0.5, 1.0]], dtype=dd.float64)
U = dd.tensor([[0.5, 0.0], [0.0, -0.5]], dtype=dd.float64)
b = dd.tensor([0.1, -0.1], dtype=dd.float64)
V = dd.tensor([[1.0, 0.0, -1.0, 0.5], [0.0, 1.0, 0.5, -0.5]], dtype=dd.float64)
c = dd.tensor([0.0, 0.2, -0.2, 0.1], dtype=dd.float64)
tokens, targets = dd.tensor([[0, 3]]), dd.tensor([[1, 2]])
h0 = dd.tensor([[0.0, 0.0]], dtype=dd.float64)
```

- Step 0 (`token = 0`, `target = 1`): $h_1 = [0.5370, -0.5370]$, logits $[0.5370, -0.3370, -1.0056, 0.6370]$, `logsumexp = 1.5436`, target log-prob $-1.8807$.
- Step 1 (`token = 3`, `target = 2`): $h_2 = [-0.3640, -0.3198]$, logits $[-0.3640, -0.1198, 0.0041, 0.0779]$, `logsumexp = 1.2994`, target log-prob $-1.2953$.
- Mean cross-entropy loss: $-(-1.8807 - 1.2953) / 2 = 1.5880$.

## Constraints

- `logsumexp` is compared against PyTorch 2.15 across all four dtypes, strided and 0-d views, negative and tuple `dim`, empty tensors, and extreme values (`1000.0`, `-1000.0`, `inf`, `-inf`, `nan`) within `2e-6` relative (float32) and `1e-12` relative (float64).
- In the RNN forward pass, a small logit can be a sum of larger terms, so float32 logits differ from PyTorch's by up to about `1.6e-5` at `scale=1.0` (about `2e-6` relative to the largest logit). Logits are judged within `tol * max(1.0, max(|expected_logits|))` and the loss within `tol * max(1.0, |expected_loss|)`, with `tol = 1e-12` for float64 and `tol = 1e-5` for float32.
- The RNN tests run in float64 and float32, at small (`scale = 1.0`) and large (`scale = 30.0`) weight scales, at `B = 1, T = 1`, and on both `python` and `opaque` devices.
- No NumPy and no PyTorch in your file.

## Why this matters

Every neural language model computes next-token cross-entropy from unnormalized logits using the exact `logsumexp` and `gather` pattern you wrote here. Running this forward pass on your own `dyad` library verifies every layer you built from scratch, and the next two modules (`backprop-by-hand` and `nabla`) will differentiate this exact RNN by hand and then automatically.

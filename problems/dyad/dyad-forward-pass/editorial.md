## The idea

This milestone combines two ideas:

1. **Numerically stable `logsumexp`.** For any finite vector $x$ with $m = \max_j x_j$:

$$
\log \sum_j e^{x_j} = \log \left( e^m \sum_j e^{x_j - m} \right) = m + \log \sum_j e^{x_j - m} .
$$

Because $x_j - m \le 0$ for every $j$, every exponential lies in $[0, 1]$, so the sum cannot overflow and at least one term equals $e^0 = 1$ (so the sum cannot underflow to 0). Three edge cases complete the behavior:
- **Infinite maxima:** if $m$ is $+\infty$ or $-\infty$, subtracting $m$ causes $\infty - \infty = \text{NaN}$. Masking infinite entries of $m$ to $0.0$ makes $x - 0 = x$ on those slices, so $+\infty$ produces $\log(\infty) + 0 = +\infty$ and an all-$-\infty$ slice produces $\log(0) + 0 = -\infty$.
- **Empty tensors:** `amax` raises on a 0-element reduction, whereas `x.exp().sum(dim, keepdim).log()` produces `log(0) = -inf` along any reduced size-0 axis and preserves empty non-reduced axes.
- **Integer and bool inputs:** casting non-floating tensors to `float32` first matches PyTorch's rule that transcendental reductions return floating point.

2. **An RNN language model built purely on `dyad` primitives.** Each time step executes:
- integer-tensor indexing (`embedding[tokens[:, step]]`) via `take`,
- two matrix multiplications (`x @ W`, `h @ U`) via `matmul`,
- broadcast bias addition (`+ b`) via `binary`,
- elementwise nonlinearity (`.tanh()`) via `unary`,
- output projection (`h @ V + c`) via `matmul` and `binary`.

Stacking the $T$ logit tensors along axis `1` (`cat` with `unsqueeze`) produces `(B, T, vocab)`. Subtracting `logits.logsumexp(2, keepdim=True)` yields log-probabilities without computing raw probabilities that could underflow. Gathering each target index along axis `2` (`gather(2, targets.unsqueeze(2))`) selects the target log-probabilities in one `take` kernel call, and negating their `mean()` gives the scalar cross-entropy loss.

## Reference solution (Python)

```python
class Tensor:
    def logsumexp(self, dim, keepdim=False):
        x = self if self.dtype.is_floating_point else self.to(float32)
        if x.numel() == 0:
            return x.exp().sum(dim, keepdim).log()
        top = x.amax(dim, keepdim=True)
        top = top.masked_fill(top.abs() == math.inf, 0.0)
        total = (x - top).exp().sum(dim, keepdim)
        return total.log().add_(top if keepdim else top.squeeze(dim))


def rnn_language_model_logits(embedding, W, U, b, V, c, tokens, h0):
    h = h0
    steps = []
    for step in range(tokens.shape[1]):
        x = embedding[tokens[:, step]]  # (B, D): one row of the table per token
        h = (x @ W + h @ U + b).tanh()
        steps.append(h @ V + c)
    return stack(steps, 1)


def rnn_language_model_loss(embedding, W, U, b, V, c, tokens, targets, h0):
    logits = rnn_language_model_logits(embedding, W, U, b, V, c, tokens, h0)
    log_probs = logits - logits.logsumexp(2, keepdim=True)
    picked = log_probs.gather(2, targets.unsqueeze(2))  # (B, T, 1)
    return -picked.mean()
```

Notice why `total.log().add_(top if keepdim else top.squeeze(dim))` matches PyTorch on `dim=()` with `keepdim=False`: on a non-0-d tensor such as shape `(2, 3)`, `amax((), keepdim=True)` produces shape `(1, 1)`, `sum((), False)` produces shape `()`, and `squeeze(())` squeezes no axis, leaving `(1, 1)`. Adding `(1, 1)` in place into `()` raises `RuntimeError: output with shape [] doesn't match the broadcast shape [1, 1]`, matching PyTorch 2.15 verbatim.

## Common mistakes

- **Omitting the max shift (`logsumexp_naive_no_shift`).** Computing `x.exp().sum(dim, keepdim).log()` works on small weights and overflows to `inf` at `1000.0` or at RNN weight `scale = 30.0`.
- **Not masking infinite maxima (`logsumexp_no_inf_guard`).** Leaving `top` at `inf` or `-inf` turns `inf - inf` into `nan` on rows containing infinities.
- **Not casting integer or bool inputs (`logsumexp_no_float_cast`).** `int64` and `bool` inputs must be promoted to `float32`; otherwise `top` stays integer or bool and `masked_fill(..., 0.0)` or arithmetic mismatches PyTorch's `float32` output.
- **Adding `top` out of place (`logsumexp_adds_out_of_place`).** Writing `total.log() + top.squeeze(dim)` broadcasts `()` with `(1, 1)` into `(1, 1)` on `dim=(), keepdim=False` instead of raising `RuntimeError`.
- **No empty-tensor branch (`logsumexp_no_empty_branch`).** Calling `x.amax(...)` on a 0-element tensor raises `RuntimeError` instead of returning `-inf` or an empty tensor.
- **Dropping `tanh` (`rnn_forgets_tanh`).** The hidden state grows linearly without saturation, diverging from the model's logits.
- **Dropping the recurrent term `h @ U` (`rnn_drops_recurrent_state`).** Passes only when `h0` is zero and `T = 1`; fails as soon as `T >= 2` or `h0` is nonzero.
- **Stacking step logits on axis 0 (`rnn_stacks_wrong_dim`).** Produces shape `(T, B, vocab)` instead of `(B, T, vocab)`, exposed immediately whenever `B != T`.
- **Missing minus sign in the loss (`rnn_loss_wrong_sign`).** Returns the negative of cross-entropy.
- **Taking `logsumexp` over the time axis (`rnn_loss_wrong_lse_dim`).** Normalizing over `dim=1` instead of `dim=2` sums probabilities across time steps instead of vocabulary tokens.
- **Summing instead of averaging (`rnn_loss_uses_sum_not_mean`).** Passes at `B = 1, T = 1` and is off by a factor of `B * T` for any larger batch or sequence.

## Complexity

- `logsumexp` on $N$ elements: $O(N)$ time (one `amax` reduction, one elementwise shift and `exp`, one `sum` reduction, one `log` and `add_`).
- `rnn_language_model_logits` over batch $B$, length $T$, embedding size $D$, hidden size $H$, vocabulary $V$: $O(B T (D H + H^2 + H V))$ multiply-adds across $T$ sequential steps.
- `rnn_language_model_loss`: adds $O(B T V)$ for `logsumexp` and $O(B T)$ for `gather` and `mean`.

## In the wild

Put your `logsumexp` beside PyTorch 2.15's `logsumexp_out_impl` in `aten/src/ATen/native/ReduceOps.cpp`:

```cpp
static Tensor& logsumexp_out_impl(Tensor& result, const Tensor& self, IntArrayRef dims, bool keepdim) {
  if (self.numel() != 0) {
    auto maxes = at::amax(at::real(self), dims, true);
    auto maxes_squeezed = (keepdim ? maxes : at::squeeze(maxes, dims));
    maxes_squeezed.masked_fill_(maxes_squeezed.abs() == INFINITY, 0);
    at::sum_out(result, (self - maxes).exp_(), dims, keepdim);
    result.log_().add_(maxes_squeezed);
  } else {
    at::sum_out(result, at::exp(self), dims, keepdim);
    result.log_();
  }
  return result;
}
```

- **The same.** Every single line maps one-to-one to your `dyad` implementation: the `numel() != 0` guard, `amax(..., keepdim=True)`, masking `abs() == INFINITY` to `0`, shifting `self - maxes`, summing `exp`, and finishing with `log_().add_(maxes_squeezed)`. Even the quirk that `dim=()` with `keepdim=False` raises a broadcast shape error on non-0-d tensors falls out of that exact `add_` line.
- **Different.** PyTorch calls `at::real(self)` to support complex numbers, reuses the preallocated `result` buffer with `sum_out`, `exp_`, and `log_`, and writes `masked_fill_` in place on `maxes_squeezed` (which is a view of `maxes`, so mutating it mutates `maxes` without allocating a copy). For cross-entropy, `torch.nn.functional.cross_entropy` (`torch/nn/functional.py`) dispatches to `torch._C._nn.cross_entropy_loss` (`aten/src/ATen/native/Loss.cpp` and `LossNLL.cpp`), which fuses `log_softmax` and negative log-likelihood (`nll_loss`) in C++ to avoid materializing extra intermediates and to support `ignore_index`, class weights, and label smoothing.

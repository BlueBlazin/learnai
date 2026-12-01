For `sigmoid`, rewrite $1 / (1 + e^{-x})$ by factoring out $e^x$ whenever $x < 0$: both branches share $z = \exp(-|x|) \in (0, 1]$, which never overflows for any finite input. For `TanhBackward` and `SigmoidBackward`, save the output `out` (not the input `x`) so the backward pass evaluates $1 - y^2$ and $y(1 - y)$ directly in `nabla` ops.

---

For `LogSumExpBackward`, remember that `grad` and `out` have the reduced shape when `keepdim=False`, whereas `x` has the full input shape. Use `_expand_reduced_grad` (from `nabla-sum-mean`) on **both** `grad` and `out` before computing `(x - out_exp).exp()`. Notice that `x - out_exp` equals the log-softmax probabilities, so its exponential is always in `[0, 1]`.

---

For `LogSoftmaxBackward`, normalize `dim` with `_normalize_reduce_dims(dim, x.ndim)[0]` (or `0` for 0-d tensors) in forward and save `out` (the log-probabilities). In `apply(grad)`, sum `grad` along `self.dim` with `keepdim=True` so it broadcasts cleanly against `out.exp()`.

---

For `CrossEntropyBackward`, flatten `logits` to `(N, V)` and `self.targets_data` to `(N,)` so 1-D, 2-D, and 3-D logits share one path. Compute probabilities with differentiable `log_softmax(flat_logits, dim=-1).exp()`, build the one-hot matrix as a non-differentiable `Tensor` (using `dd.zeros` and `scatter_`), multiply `(probs - one_hot)` by `(grad / N)` so non-unit upstream gradients scale properly, and reshape back to `logits.shape`.

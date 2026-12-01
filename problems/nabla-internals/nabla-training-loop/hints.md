Start with `clip_grad_norm_(parameters, max_norm, eps=1e-6)`. Validate `max_norm >= 0.0` and `eps > 0.0` first, then materialize the non-`None` gradients into a list in one pass so a generator is never exhausted. Sum squared elements across all gradients in that list before taking `math.sqrt` to get the single global norm.

---

For the scaling step in `clip_grad_norm_`, compute `clip_coef = max_norm / (total_norm + eps)` and only multiply each gradient in place when `clip_coef < 1.0` so small gradients are never amplified. Remember to return the **pre-clip** `total_norm` as a Python `float`, and return `0.0` immediately when no parameter has a gradient.

---

In `RNNLanguageModel`, initialize `self.embed`, `self.i2h` (`bias=True`), `self.h2h` (`bias=False`), and `self.head` (`bias=True`) in that exact order using the same shared `random.Random` instance so parameter initialization matches deterministically. In `forward(tokens, h0)`, unwrap `tokens.data` if `tokens` is a `nabla.Tensor`, loop over time index `0..T-1`, compute `h = (self.i2h(x) + self.h2h(h)).tanh()`, collect `self.head(h)`, and stack along `dim=1` to produce `(B, T, V)`.

---

In `train_truncated_bptt`, keep a running `h = None` outside the chunk loop. On the first chunk create `zeros((B, model.hidden_dim), dtype=dtype, device=device)`; on every later chunk call `h = h.detach()` before calling `model(tokens_dd, h)` so forward context carries over while the backward graph stops at the chunk boundary. Record `loss.item()` before `loss.backward()`, clip only when `max_grad_norm is not None`, call `optimizer.step()`, and return `(losses, h.detach() if h is not None else None)`.

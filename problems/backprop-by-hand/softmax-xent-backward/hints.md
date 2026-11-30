In `softmax` and `log_softmax`, subtract `np.max(z, axis=-1, keepdims=True)` first. Keep `keepdims=True` on both `np.max` and `np.sum` so the shifted array broadcasts cleanly for any rank (1-D, 2-D, or 3-D). In `log_softmax`, compute `shifted - np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))` instead of `np.log(softmax(z))`.

---

To support arbitrary leading dimensions `(*leading, V)` in `softmax_cross_entropy_forward`, validate `targets.shape == z.shape[:-1]` and `targets.size > 0`, then flatten `flat_z = z.reshape(-1, vocab)` and `flat_t = t.reshape(-1)`. Now `n = flat_t.shape[0]` is always the exact number of positions, even for 1-D `(V,)` or 3-D `(B, T, V)` logits.

---

On the flattened `(n, vocab)` arrays, `log_probs = log_softmax(flat_z)` lets you compute the loss directly with `float(-np.mean(log_probs[np.arange(n), flat_t]))` and recover probabilities with `probs = np.exp(log_probs)` without a second pass over the logits.

---

In `softmax_cross_entropy_backward`, copy `probs` (`dlogits = probs.copy()`) before subtracting `1.0` at `[np.arange(n), flat_t]` and scaling by `float(dloss) / n`, then reshape back to the saved `logits.shape`. Copying prevents mutating the cached `probs` if backward is called more than once.

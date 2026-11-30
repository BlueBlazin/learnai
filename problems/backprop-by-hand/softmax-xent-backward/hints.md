Before exponentiating in `softmax` and `log_softmax`, subtract each row's maximum along the last axis. Every shifted entry is then non-positive (so exponentials never overflow) and at least one entry is zero (so the sum of exponentials is at least `1` and never underflows). Keep the reduced dimension intact so broadcasting works identically across 1-D, 2-D, and 3-D tensors.

---

Keep `log_softmax` in log space rather than taking the logarithm of already-computed probabilities. On a wide logit gap such as `[0.0, -1000.0]`, the probability of the smaller logit underflows to `0.0` in float64 and turns its logarithm into `-inf`, whereas subtracting the log-sum-exp directly from the shifted logits stays exact.

---

To handle arbitrary leading dimensions `(*leading, V)` in `softmax_cross_entropy_forward`, validate that `targets` has an integer dtype (excluding booleans and floats), matches the leading shape of `logits`, is non-empty, and lies in `[0, V)`. Flattening all leading axes into a single position axis of length `N` turns 1-D, 2-D, and 3-D inputs into the same 2-D table of `N` rows by `V` classes.

---

Differentiating the mean cross-entropy loss collapses the softmax Jacobian to $(p - \operatorname{onehot}(y)) \cdot \text{dloss} / N$—scaled by the upstream `dloss` and divided by the total position count `N`, not by the vocabulary size `V`. Compute the gradient on a fresh copy rather than modifying cached probabilities in place so repeated backward calls on the same cache stay exact.

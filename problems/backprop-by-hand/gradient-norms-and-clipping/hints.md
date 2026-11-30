In `global_grad_norm`, watch out for two edge cases: empty dicts or empty arrays should return `0.0`, and very large exploding gradients (such as `1e200`) overflow float64 if you square them directly. Factor out the largest absolute entry across all arrays first so every scaled value lies in `[-1, 1]`, square and sum the scaled entries, take the square root, and multiply back by that scale factor.

---

In `clip_grad_norm`, check that `max_norm >= 0` and `eps > 0` before calling `global_grad_norm`. Compute one shared scale factor `min(max_norm / (total_norm + eps), 1.0)` for the entire dictionary so the relative magnitudes between different parameter arrays are preserved, and return a brand-new dictionary of float64 arrays so the caller's arrays are never modified in place.

---

In `rnn_state_grad_norms`, first validate that `tokens` is a non-empty 2-D integer array and that `dh_last` has the exact same shape as `h0`. Run `rnn_step_forward` forward across all `T` columns of `tokens`, saving each step's opaque cache in a list.

---

Allocate a 1-D float64 array of length `T + 1` for the norms and store the L2 norm of `dh_last` at index `0` (zero steps back). Then step backward from `T - 1` down to `0` using `rnn_step_backward`, storing the L2 norm of each returned `dh_prev` at index `T - step` so index `T` holds `||dh_0||_2`.

In `global_grad_norm`, squaring exploding gradients such as `1e200` overflows float64 to `inf` before `sqrt` can bring the norm back. Factor out the largest absolute entry $s = \max |g|$ first so every scaled value lies in $[-1, 1]$, returning `0.0` when all arrays are empty or zero and returning $s$ directly when $s$ is non-finite (`inf` or `nan`).

---

Global norm clipping preserves the direction of the full parameter update by multiplying every array in the dictionary by one shared scalar coefficient, rather than clipping each array or entry independently. Return a brand-new dictionary of float64 arrays so the caller's gradients are never mutated in place.

---

Match PyTorch's exact clipping coefficient $\min(\text{max\_norm} / (\text{total\_norm} + \varepsilon),\; 1.0)$ directly instead of branching on `total_norm >= max_norm`. When `total_norm` is slightly below `max_norm`, adding `eps` in the denominator can still pull the ratio below `1.0`.

---

In `rnn_state_grad_norms`, unroll `rnn_step_forward` over `0..T-1` to save each step's cache, then step backward from `T - 1` down to `0` starting from `dh_last` with no output-head gradients. Record `||dh_last||_2` at index `0` and each returned `||dh_prev||_2` at index `T - step` so the length `T + 1` array tracks gradient norm by steps back (`0..T`).

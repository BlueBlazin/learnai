For `sigmoid`, avoid evaluating `exp(-x)` on large negative values where `-x` is huge and positive. Compute `exp(-|x|)` once so the exponent is always less than or equal to zero, then branch on whether `x >= 0` using the two algebraically equivalent forms of the logistic function.

---

In `lstm_step_forward`, validate the ranks and dimensions of all six inputs before projecting `x @ W_x + h_prev @ W_h + b`. Split the `(B, 4*H)` pre-activation matrix along `axis=1` into four equal blocks strictly in PyTorch's `[i, f, g, o]` order: `i`, `f`, and `o` pass through `sigmoid`, while `g` passes through `tanh`. Save `x`, `h_prev`, `c_prev`, `W_x`, `W_h`, the four activated gates, and `tanh(c_next)` in your opaque cache.

---

In `lstm_step_backward`, combine both gradient paths entering `c_next` first: `dc_next` plus the gradient flowing back from `dh_next` through `o` and `tanh(c_next)` (do not forget the `1 - tanh(c_next)**2` derivative). Multiply that combined `dc_total` by `f` to get `dc_prev`, and use `dc_total` for the `f`, `i`, and `g` gate gradients. When moving back to pre-activations, remember that `i`, `f`, and `o` use the sigmoid derivative while `g` uses the tanh derivative, then concatenate the four blocks in `[i, f, g, o]` order to differentiate the fused linear projection.

---

In `lstm_state_grad_norms`, follow the same structure as `rnn_state_grad_norms` from lesson 60: validate that `xs` is non-empty 3-D `(B, T, D)` and that `dh_last` and `dc_last` match `h0` and `c0`, unroll `lstm_step_forward` over `0..T-1` while collecting each step's cache, record the initial L2 norms of `dh_last` and `dc_last` at index `0`, and loop backward from `T - 1` down to `0` storing `||dh||_2` and `||dc||_2` at index `T - step`.

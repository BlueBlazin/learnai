Watch two traps before writing the cell: PyTorch packs the fused `(B, 4*H)` projection strictly in `[i, f, g, o]` order (with `tanh` on `g` and `sigmoid` on `i`, `f`, `o`), and evaluating $1 / (1 + e^{-x})$ directly overflows at $x = -1000$. Compute $z = e^{-|x|}$ so the exponent is always non-positive, using $1 / (1 + z)$ for $x \ge 0$ and $z / (1 + z)$ for $x < 0$.

---

On the backward pass, `c_next` feeds both the next cell state directly (`dc_next`) and the hidden readout $h_{\text{next}} = o \odot \tanh(c_{\text{next}})$. Merge both paths first into $dc_{\text{total}} = dc_{\text{next}} + dh_{\text{next}} \odot o \odot (1 - \tanh^2(c_{\text{next}}))$ before differentiating any branch that touches `c_next`.

---

Route `dc_total` straight back along the additive cell highway via $dc_{\text{prev}} = dc_{\text{total}} \odot f$, and use `dc_total` for `df`, `di`, and `dg`. Convert gate gradients to pre-activation gradients using $s(1 - s)$ for the sigmoid gates `i`, `f`, `o` and $1 - g^2$ for the tanh candidate `g`, then concatenate `[da_i, da_f, da_g, da_o]` to compute `dx`, `dh_prev`, `dW_x`, `dW_h`, and `db` in one fused linear backward pass.

---

Structure `lstm_state_grad_norms` like `rnn_state_grad_norms` from Vanishing, Exploding, and Clipping (`gradient-norms-and-clipping`): unroll `lstm_step_forward` over `0..T-1`, place `||dh_last||_2` and `||dc_last||_2` at index `0`, and loop backward from `T - 1` down to `0` storing each step's `||dh_prev||_2` and `||dc_prev||_2` at index `T - step` so both arrays have length `T + 1`.

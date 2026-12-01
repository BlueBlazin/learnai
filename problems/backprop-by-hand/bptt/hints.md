An unrolled RNN reuses the same weights `E`, `W`, `U`, `b`, `V`, and `c` at every time step $t$. Because each shared weight feeds all $T$ steps in parallel, every step in `rnn_backward` must add (`+=`) its local parameter gradients into running totals—overwriting passes $T = 1$ and silently drops steps whenever $T > 1$.

---

Keep `rnn_forward` and `rnn_backward` modular by delegating to `rnn_step_forward`/`rnn_step_backward` and `affine_forward`/`affine_backward`. Collect each step's opaque caches in lists during the forward pass `0..T-1`, then replay those lists strictly in reverse from `T - 1` down to `0` so recurrent gradients travel backward in time.

---

At step $t$ inside the reverse loop, hidden state $h_t$ has two consumers: the output head at step $t$ and the recurrent cell at step $t + 1$. Add the output-head gradient `dh_out` from `affine_backward` to the incoming recurrent gradient `dh_next` (initialized from `dh_last`, or zeros if omitted) to form `dh_total` before calling `rnn_step_backward`.

---

`rnn_loss_and_grads` needs no time loop of its own: compose `rnn_forward`, `softmax_cross_entropy_forward`, `softmax_cross_entropy_backward`, and `rnn_backward`. Because `softmax_cross_entropy_backward` already scales `dlogits` by $1 / (B \cdot T)$, every parameter gradient automatically matches the mean loss.

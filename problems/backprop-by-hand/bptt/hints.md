In `rnn_forward`, validate that `tokens` has an integer dtype (not float or bool) and is 2-D with both `B >= 1` and `T >= 1`. Loop forward across time steps `0` through `T - 1`, feeding the hidden state from each step into the next, computing per-step logits with `affine_forward`, and saving each step's opaque caches in lists so `rnn_backward` can walk them in reverse.

---

In `rnn_backward`, start by checking the shapes of `dlogits` and `dh_last` (defaulting `dh_last` to zeros matching the hidden state shape when omitted), and allocate zero arrays for all six parameter keys `"E"`, `"W"`, `"U"`, `"b"`, `"V"`, `"c"`. Walk time steps strictly in reverse order from `T - 1` down to `0` so the recurrent gradient flows backward from later steps to earlier ones.

---

At every step `t` inside the reverse loop, remember that the hidden state `h_t` has two consumers: the output projection at step `t` and the recurrent cell at step `t + 1`. Add the hidden-state gradient returned by `affine_backward` to the incoming recurrent gradient `dh_next` before calling `rnn_step_backward`, and accumulate (never overwrite) every parameter gradient returned at step `t` into `grads`.

---

`rnn_loss_and_grads` needs no loops of its own: call `rnn_forward` to obtain `logits`, `h_last`, and the cache, pass `logits` and `targets` to `softmax_cross_entropy_forward`, compute `dlogits` with `softmax_cross_entropy_backward`, and feed `dlogits` and the cache to `rnn_backward`. Because `softmax_cross_entropy_backward` already divides by `B * T`, the returned parameter gradients match the mean loss directly.

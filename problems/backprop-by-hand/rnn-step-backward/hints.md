Think about what happens in `embedding_backward` when two positions in `tokens` index the same row $v$ of `E`. Because row $v$ was copied into both output positions on the forward pass, its gradient must sum both upstream rows, while every unused row stays zero. Plain fancy-index `+=` in NumPy buffers reads and loses duplicate updates—use unbuffered scatter-addition (`np.add.at`) instead.

---

Decompose `rnn_step_forward` into three stages: look up `x` with `embedding_forward`, form the combined pre-activation $a = x W + h_{\text{prev}} U + b$, and apply `tanh_forward`. Keep both sub-layer caches opaque inside the step cache alongside the forward inputs and weights needed for backward.

---

On the backward pass, pull `dh_next` through `tanh_backward` first to obtain the pre-activation gradient `da`. Because `a` sums three branches, `da` fans directly into all of them: sum `da` over the batch axis for `db`, contract the forward inputs with `da` for `dW` and `dU`, and multiply `da` by the transposed weights for `dx` and `dh_prev`.

---

Double-check which hidden state enters `dU`: the recurrent term multiplies the previous state $h_{\text{prev}}$ by $U$, so `dU` pairs `h_prev` (not `h_next`) with `da`. Finish by passing `dx` into `embedding_backward` so repeated tokens accumulate into `dE` without mutating any cached array.

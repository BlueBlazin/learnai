Think about what happens when two positions in `tokens` point to the same row `v` of the embedding table `E`. Row `v` is copied into both output positions during the forward pass, so its gradient must be the sum of both upstream gradient rows. Why does plain fancy-index augmented assignment in NumPy lose contributions when indices repeat, and which NumPy ufunc method avoids buffering?

---

Validate every input before computing the lookup or step. For embeddings, reject non-2-D tables, non-integer token dtypes (including floats and booleans), and any index outside `[0, vocab)` when the token array is non-empty, while still allowing empty token arrays and arbitrary token ranks. For the RNN step, check that `tokens_t` is 1-D and that `h_prev`, `W`, `U`, and `b` match `(B, H)`, `(D, H)`, `(H, H)`, and `(H,)` exactly without implicit broadcasting.

---

On the backward pass of `rnn_step_forward`, first pull `dh_next` through `tanh_backward` to obtain the pre-activation gradient `da`. Because the pre-activation is the sum of the input projection, the recurrent projection, and the bias, `da` is shared across all three branches: sum `da` over the batch axis for `db`, contract the forward inputs with `da` for `dW` and `dU`, and multiply `da` by the transposed weights for `dx` and `dh_prev`.

---

Double-check which hidden state enters `dU`: the forward recurrent term multiplies the previous state `h_prev` by `U`, so `dU` pairs `h_prev` (not `h_next`) with `da`. Finally, route `dx` into `embedding_backward` using the saved embedding cache so repeated tokens accumulate into `dE`, and return `(dh_prev, dE, dW, dU, db)` without mutating anything stored in the cache.

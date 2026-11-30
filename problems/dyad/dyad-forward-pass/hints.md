This is a milestone lesson, so the hints point back to earlier lessons and to ways to check your work rather than giving away the code.

For `logsumexp`, every building block is already in your file: `to` (`dyad-dtypes`), `amax` and `sum` (`dyad-reductions`), `masked_fill` (`dyad-masks`), `squeeze` (`dyad-permute-squeeze`), and `add_` (`dyad-inplace`). Re-read how `amax` and `squeeze` handle an empty tuple `dim=()` in those lessons.

---

Test `logsumexp` in the scratchpad on four tiny inputs before submitting:
1. A finite large row `[1000.0, 1000.0, 999.0]` (checks the max shift).
2. Rows with infinities `[inf, 1.0, -inf]` and `[-inf, -inf, -inf]` (checks whether `inf - inf` produces `nan`).
3. An empty tensor `dd.zeros(2, 0)` reduced on dim `0` and dim `1` (checks the empty-tensor path).
4. An `int64` tensor and a `bool` tensor (checks promotion to `float32`).

---

For `rnn_language_model_logits`, check the shape of every intermediate at step `t` in the scratchpad on a batch where `B`, `T`, `D`, `H`, and `vocab` are all distinct (for example `B=2, T=3, D=4, H=5, vocab=6`):
- `tokens[:, step]` uses basic indexing (`dyad-index-views`).
- `embedding[tokens[:, step]]` uses integer-tensor indexing (`dyad-index-tensors`).
- `x @ W + h @ U + b` uses matrix multiplication (`dyad-matmul`) and broadcasting (`dyad-expand-broadcast`).
- Collecting the `T` steps into `(B, T, vocab)` uses `stack` (`dyad-join-split`).

---

For `rnn_language_model_loss`, check that `logits` and `logits.logsumexp(..., keepdim=True)` broadcast along the vocabulary axis (`dim=2`), that `targets` has the same number of axes as `log_probs` before calling `gather` (`dyad-gather` requires matching ranks), and that a loss is positive and scales independently of `B` and `T` when you double the batch by repeating a sequence. If an `opaque` device test fails, check `dyad-devices`: nothing in your three functions should touch `_storage.buffer` or create a new tensor on `"python"` instead of keeping the inputs' device.

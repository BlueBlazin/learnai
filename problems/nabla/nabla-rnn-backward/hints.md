This is a milestone lesson, so the hints point back to earlier lessons and to invariants you can verify in the scratchpad rather than giving away the code.

For `rnn_forward`, every operation is already in your library: integer-tensor indexing (`nabla-indexing`), matrix multiplication (`nabla-matmul`), broadcast addition (`nabla-broadcast-arith`), `tanh` (`nabla-nonlinear-losses`), and `stack` (`nabla-cat-stack-split`). Check in the scratchpad on a batch with all five dimensions distinct (`B=2, T=3, D=4, V=5, H=6`):
- `tokens` may arrive as either a `nabla.Tensor` or a raw `dd.Tensor`; unwrap `.data` if needed before indexing `E[...]`.
- Verify that `logits` has shape `(B, T, V)` (not `(T, B, V)`) and `h_last` has shape `(B, H)`.

---

For `rnn_loss`, combine `rnn_forward` with `cross_entropy` (`nabla-nonlinear-losses`). Before writing the training loop, run your own `gradcheck` (`nabla-gradcheck`) in float64 against `rnn_loss` with respect to all six parameters (`E`, `W`, `U`, `b`, `V`, `c`) and `h0` on a tiny batch containing repeated token IDs. If any gradient disagrees, check which earlier lesson's node is on the failing path.

---

For `train_rnn_sgd`, check four invariants in the scratchpad on a 3-step run:
1. `steps = 0` returns `[]` and leaves every parameter untouched; `steps < 0` raises `ValueError`.
2. `losses[0]` equals the loss computed before the first update, and `losses[1]` is strictly smaller than `losses[0]` for a moderate learning rate such as `lr = 0.2`.
3. Every `params[k]` is still the exact same leaf `Tensor` (`p.is_leaf` is `True`, `p.requires_grad` is `True`, `p.grad_fn` is `None`) after all steps complete.
4. Zeroing `.grad` on every step matters: compare step 2's parameter values against taking a single step from the step-1 parameters with fresh zero grads; they must match identically.

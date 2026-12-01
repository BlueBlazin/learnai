This is the culminating milestone of `nabla-internals`, so these hints give diagnostic checks and point back to earlier lessons rather than giving away formulas or code.

For `GRUCell` and `LSTMCell`, every building block is already in your file: `Module` and `Parameter` (`nabla-modules`), `chunk` (`nabla-cat-stack-split`), `matmul` (`nabla-matmul`), and `sigmoid` / `tanh` (`nabla-nonlinear-losses`). Before testing backward passes, inspect a single cell instance in the scratchpad with distinct `B`, `D`, and `H` (for example `B=2, D=3, H=4`):
- Check `named_parameters()` keys and shapes when `bias=True` versus `bias=False` (`bias_ih` and `bias_hh` should both be absent from `named_parameters()` when `bias=False`).
- Verify that calling the cell with `hx=None` produces the exact same output as passing explicit zero state tensors of shape `(B, H)` on the input's `dtype` and `device`.

---

If a cell's forward values disagree with the verification table (or with PyTorch), isolate which gate disagrees by running a probe in the scratchpad where you zero out all but one gate slice of `weight_ih`, `weight_hh`, `bias_ih`, and `bias_hh`:
- On `GRUCell`, check whether the reset gate scales the hidden projection branch alone, whether the three slices are in `[r, z, n]` order, and which side of the final interpolation multiplies the old hidden state.
- On `LSTMCell`, check that the four slices follow `[i, f, g, o]` order, that both biases (`bias_ih` and `bias_hh`) contribute, and that the nonlinearities on the candidate gate and the output cell state match PyTorch's cell definition.

---

Once forward values match, run your own `gradcheck` (`nabla-gradcheck`) in float64 on a small `GRUCell` and `LSTMCell` with respect to `x`, `hx`, and every parameter. Because you write zero manual backward code here, any `gradcheck` failure points directly to an earlier operation's backward node (most often `chunk`, `sigmoid`, `tanh`, or broadcast bias addition).

---

For `train_gated_lm`, combine `Embedding`, `Linear`, `Adam` (`nabla-optimizers`), and `clip_grad_norm_` (`nabla-training-loop`). Check four invariants on a short 5-step run in the scratchpad:
1. An invalid `cell_type` raises `ValueError`, and `steps = 0` returns `((embed, cell, head), [])`.
2. `losses[0]` matches the cross-entropy loss of the freshly initialized modules before any optimizer update.
3. Forgetting `opt.zero_grad()` or passing an unshared RNG across `(embed, cell, head)` causes losses to diverge from step 0 or step 1 onward; compare step 0 and step 1 loss against the verification table.
4. On a short repeating sequence, loss should drop smoothly below `0.05` within 20 steps for both `"gru"` and `"lstm"`. If loss stalls or blows up, check the gradient norms returned by `clip_grad_norm_` and verify that state is re-initialized cleanly at the start of each training step.

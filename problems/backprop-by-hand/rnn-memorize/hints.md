This is a milestone lesson, so the hints point back to earlier lessons and to invariants you can verify in the scratchpad rather than giving away the code.

For `Adam`, test your class in the scratchpad on a single 1-D array with a constant gradient `g`:
- On step 1, bias correction must cancel the `(1 - beta)` scaling so `m_hat` equals `g` and `v_hat` equals `g**2`. With tiny `eps`, the first step should move every coordinate by almost exactly `lr * sign(g)`, regardless of `betas`.
- Check a large `eps` (such as `eps = 0.5`) by hand to confirm `eps` is added after taking the square root of `v_hat`, not inside the square root.
- Verify that `step` updates each array inside `params` in place, that `lr = 0.0` leaves `params` untouched, and that out-of-range hyperparameters or mismatched gradient shapes raise `ValueError`.

---

For `train_rnn`, every forward, backward, and clipping building block is already in your file: `rnn_loss_and_grads` (`bptt`), `clip_grad_norm` (`gradient-norms-and-clipping`), and the given `init_rnn_params`. Check four invariants in the scratchpad before submitting:
1. After calling `train_rnn`, compare every array in the original `params` dict against a saved copy: none of the caller's arrays may change.
2. Check that `losses[0]` equals the loss returned by calling `rnn_loss_and_grads` directly on the initial `params` with a zero `h0` (pre-update, not post-update).
3. Check that `steps = 0` returns a copied parameter dict and an empty list `[]`.
4. Check that passing `max_grad_norm = None` skips clipping and produces larger updates when the initial gradient norm exceeds `max_grad_norm`.

---

For `greedy_generate`, reuse `rnn_step_forward` (`rnn-step-backward`) and `affine_forward` (`affine-tanh-backward`). Trace a 3-step generation in the scratchpad:
- Verify that `length = 1` returns `[int(start_token)]` without stepping the RNN, and that every entry of the returned list is a Python `int`.
- Verify that both the input token and the hidden state `h` change from step to step (feeding the newly predicted argmax token and the updated `h` into the next `rnn_step_forward`).
- After memorizing a sequence that contains repeated tokens with different successors, check that loss drops well below `0.05` and `greedy_generate(trained, seq[0], len(seq))` reproduces `seq` exactly. If training stalls above `1.0`, re-check your earlier gradients with `check_grad` (`gradient-checker`).

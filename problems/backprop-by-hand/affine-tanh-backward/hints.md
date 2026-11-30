Check the shapes of every gradient in `affine_backward`: `dx` must match `x` of shape `(B, D)`, `dW` must match `W` of shape `(D, H)`, and `db` must match `b` of shape `(H,)`. Given `dout` of shape `(B, H)`, `x` of shape `(B, D)`, and `W` of shape `(D, H)`, only one matrix multiplication order gives `(B, D)` and only one gives `(D, H)`.

---

Verify the bias gradient with the chain rule: $b_h$ is added to every row $b = 0, \dots, B - 1$ of `out[:, h]`, so its gradient sums `dout` along axis 0 (`np.sum(dout, axis=0)`), never axis 1 and never `np.mean`.

---

In `tanh_forward`, save `out` (the result of `np.tanh(x)`), not `x`, in the cache. In `tanh_backward`, validate `dout.shape == out.shape` explicitly before multiplying `dout * (1.0 - out * out)` so NumPy cannot silently broadcast a mismatched `dout`.

---

`affine_tanh_forward` and `affine_tanh_backward` do not need any new math. Forward calls `affine_forward` then `tanh_forward` and packs both caches; backward unpacks them, calls `tanh_backward` first to get `dpre`, and passes `dpre` to `affine_backward`.

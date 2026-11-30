Check the shapes of every gradient in `affine_backward`: `dx` must match `x` of shape `(B, D)`, `dW` must match `W` of shape `(D, H)`, and `db` must match `b` of shape `(H,)`. Given `dout` of shape `(B, H)`, `x` of shape `(B, D)`, and `W` of shape `(D, H)`, only one matrix multiplication order gives `(B, D)` and only one gives `(D, H)`.

---

Verify the bias gradient with the chain rule: each bias entry $b_h$ is added to every row $b = 0, \dots, B - 1$ of output column $h$, so its gradient is the sum of the upstream gradient across the batch axis (axis 0)—never across the feature axis and never averaged over the batch.

---

In `tanh_forward`, saving the forward output $h = \tanh(x)$ rather than the raw input lets `tanh_backward` multiply the upstream gradient by $1 - h^2$ without recomputing `tanh`. Validate that the upstream gradient's shape matches the cached output shape explicitly before multiplying so NumPy cannot silently broadcast a mismatched shape, and never modify the cached array in place.

---

`affine_tanh_forward` and `affine_tanh_backward` do not need any new math. Forward runs the affine layer then `tanh` and stores both caches; backward unpacks them and reverses the order, running `tanh_backward` first to obtain `dpre` and then passing `dpre` into `affine_backward`.

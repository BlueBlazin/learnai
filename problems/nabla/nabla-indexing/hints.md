Start with the forward dispatch in `Tensor.__getitem__` and `Tensor.gather`: before touching `self.data`, unwrap any `nabla.Tensor` indices to their underlying `dyad` tensors, and decide whether to build a backward node using both `_grad_enabled` and `self.requires_grad`. For `__getitem__`, use the provided classification helper to choose `SliceBackward` for basic indices and `IndexBackward` for advanced ones.

---

Think about what a backward node for indexing actually needs to remember. Indexing is a linear map whose transpose depends only on the input shape and the index specification — never on the forward input's values. Keep `saved_tensors` empty so the graph does not retain the forward activation, and use the provided zero-pad / scatter-add helper in `SliceBackward` and `IndexBackward` so repeated integer indices and masks accumulate rather than overwrite.

---

For `GatherBackward`, normalize negative `dim` up front in `Tensor.gather` before storing it on the node. In `apply`, start from a zero `dyad` tensor matching the input shape, `grad.dtype`, and `grad.device`, and accumulate `grad.data` into it along the normalized axis using an **accumulating** scatter rather than an overwriting scatter (duplicate indices along `dim` must sum their gradients).

---

Because the scatter step operates on raw `dyad` tensors, higher-order differentiability will not happen automatically unless you attach the reverse node yourself. When — and only when — both `_grad_enabled` and `grad.requires_grad` are true, wrap the scattered result with `_IndexScatterBackward` (for `SliceBackward` and `IndexBackward`) or `_ScatterAddBackward` (for `GatherBackward`); otherwise return a non-differentiable `Tensor`.

For `set_grad_enabled`, `no_grad`, and `enable_grad`, remember that nesting fails whenever exit hard-codes `True` or `False` instead of restoring the previous value captured on entry. Wrap the body in `try ... finally` (with `@contextlib.contextmanager` and `yield`, or in `__enter__`/`__exit__`) so exceptions cannot leave `_grad_enabled` modified.

---

For `Tensor.detach`, you want a new leaf `Tensor` with `requires_grad=False` and `grad_fn=None` that still points to `self.data._storage` with the exact same shape, strides, and storage offset. Construct a zero-copy `dyad` view via `as_strided` using the underlying tensor's shape, strides, and storage offset, then wrap that view in a new non-grad `Tensor`.

---

Check the exact guard order in `Tensor.requires_grad_(self, requires_grad=True)`: coerce `requires_grad = bool(requires_grad)` first, return `self` immediately when `requires_grad == self.requires_grad` (so calling `requires_grad_(True)` on a non-leaf or `requires_grad_(False)` on an `int64` tensor is a no-op just like PyTorch), then reject non-leaf tensors and non-floating-point tensors before mutating `self.requires_grad` in place and returning `self`.

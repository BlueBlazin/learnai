Start with `DualTensor.__init__` and `_lift`. Validate that both `primal` and `tangent` are `Tensor` instances (`TypeError`) and have the same `.shape` (`RuntimeError`). In `_lift(self, other)`, return `other` unchanged if it is already a `DualTensor`; otherwise convert it with `_ensure_tensor(other, self.primal)` and pair it with `zeros_like(t)` so constants have zero tangent. Once `_lift` works, all five given reflected operators (`__radd__` through `__rpow__`) work automatically for Python scalars on the left.

---

Write every tangent rule using `nabla.Tensor` operations (not raw `.data` arithmetic) so that whenever `primal` has `requires_grad=True`, the resulting `tangent` automatically carries a live reverse-mode graph. For `relu`, build a constant 0/1 mask from `(self.primal.data > 0).to(self.primal.dtype)` wrapped with `requires_grad=False`, and multiply `self.tangent * mask` using `nabla.Tensor` multiplication.

---

Watch `DualTensor.__pow__` carefully for constant `Tensor` exponents: do NOT delegate `isinstance(exponent, Tensor)` to `DualTensor ** DualTensor`, because `p * self.primal.log() * 0` evaluates `log(0)` or `log(negative)` and produces `NaN`. Instead, compute `exponent * (self.primal ** safe_exp) * self.tangent` using `where` to substitute `1.0` into `safe_exp` where `exponent == 0` and zero out the factor at those entries. For scalar exponents, handle `0` and `1` explicitly as special cases.

---

In `jvp(func, primals, tangents)`, normalize single-tensor and tuple inputs to tuples of matching length (raising `ValueError` on length mismatch), construct `DualTensor(p, t)` for each pair, call `func(duals[0])` for a single primal or `func(*duals)` for a tuple, and unpack either a single `DualTensor` or a tuple of `DualTensor`s (raising `TypeError` for anything else).

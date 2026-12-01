Start with the three simple unary operations (`exp`, `sqrt`, `log`). Notice which tensor each backward node needs: `ExpBackward` and `SqrtBackward` save the forward **output** tensor `out` (after creating `out` with `grad_fn=node`), while `LogBackward` saves the **input** tensor `x`. Write every `apply` formula using differentiable `nabla` operations (`*`, `/`) rather than `.data` math.

---

For `PowScalarBackward`, handle the two boundary exponents explicitly before applying the power rule: when `exponent == 0`, return `(zeros_like(grad),)` so `0 * (0 ** -1)` never produces `NaN`; when `exponent == 1`, return `(grad,)` directly; otherwise compute `grad * c * (x ** (c - 1))` with `nabla` operations.

---

For `PowTensorBackward`, check `self.next_edges[0].function is not None` and `self.next_edges[1].function is not None` separately so you never compute the exponent derivative (or call `log` on a negative base) when the exponent does not require gradients. On inputs with no zeros, use differentiable `nabla` ops `grad * y * (x ** (y - 1.0))` and `grad * out * x.log()` so higher-order graphs stay intact.

---

When `x` or `y` contains zeros in `PowTensorBackward.apply`, remember that `dd.where(cond, a, b)` evaluates both branches before selecting: replace dangerous entries **before** taking powers or logs (e.g., substitute `1.0` where `y == 0` before computing `x ** (y - 1)`, and substitute `1.0` where `(x == 0) & (y >= 0)` before calling `.log()`), then select `0.0` (or `grad` where `y == 1`) with `dd.where`.

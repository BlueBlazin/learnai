## The idea

All five operations are elementwise, so their backward nodes compute local derivatives at the broadcast shape and let `Engine._run_topo` un-broadcast via `sum_to_size`:

- **Exponential ($y = e^x$):** $\frac{dy}{dx} = e^x = y$, so saving the output $y$ yields `grad * out` with zero extra `exp` calls.
- **Square root ($y = \sqrt{x}$):** $\frac{dy}{dx} = \frac{1}{2\sqrt{x}} = \frac{1}{2y}$, so saving the output $y$ yields `grad / (2.0 * out)`.
- **Natural logarithm ($y = \ln x$):** $\frac{dy}{dx} = \frac{1}{x}$, so saving the input $x$ yields `grad / x`.
- **Scalar power ($y = x^c$):** $\frac{dy}{dx} = c x^{c - 1}$, with explicit guards for $c = 0$ (derivative $0$, avoiding $0 \cdot 0^{-1} = \text{NaN}$) and $c = 1$ (derivative $1$).
- **Tensor power ($z = x^y$):** $\frac{\partial z}{\partial x} = y x^{y - 1}$ and $\frac{\partial z}{\partial y} = z \ln x$.

The tricky part of `PowTensorBackward` is combining **differentiability** (using `nabla` ops on normal inputs for future `create_graph=True`) with **NaN-free zero boundaries**:

- When `x` and `y` have no zero entries, `grad * y * (x ** (y - 1.0))` and `grad * out * x.log()` stay purely inside differentiable `nabla` ops.
- When `x` or `y` contains zeros, naively masking *after* computing `x ** (y - 1)` or `x.log()` still produces `NaN` inside `dd.where` (or IEEE `0 * (-inf) = NaN`). Replacing dangerous entries with `1.0` *before* exponentiating or taking `log`, then selecting `0.0` (or `grad` at `y == 1`) with `dd.where`, avoids every `NaN` and matches PyTorch 2.15 at `x == 0, y in {0, 1, 2}`.
- Guarding `need_x` and `need_y` against `self.next_edges[i].function is not None` also guarantees that differentiating `(-2.0) ** y` with a non-grad integer tensor `y` never evaluates `log(-2.0)`.

## Reference solution (Python)

```python
class PowScalarBackward(Node):
    def __init__(self, x, exponent):
        super().__init__(
            next_edges=(_make_edge(x),),
            input_metadata=(InputMetadata(x.shape, x.dtype, x.device),),
        )
        self.exponent = exponent
        self.save_for_backward(x)

    def apply(self, grad):
        (x,) = self.saved_tensors
        c = self.exponent
        if c == 0:
            return (zeros_like(grad),)
        if c == 1:
            return (grad,)
        return (grad * c * (x ** (c - 1)),)


class PowTensorBackward(Node):
    def __init__(self, x, y):
        super().__init__(
            next_edges=(_make_edge(x), _make_edge(y)),
            input_metadata=(
                InputMetadata(x.shape, x.dtype, x.device),
                InputMetadata(y.shape, y.dtype, y.device),
            ),
        )

    def apply(self, grad):
        x, y, out = self.saved_tensors
        need_x = self.next_edges[0].function is not None
        need_y = self.next_edges[1].function is not None
        has_zero_x = bool((x.data == 0).any())
        has_zero_y = bool((y.data == 0).any())
        gx = None
        gy = None
        if need_x:
            if not has_zero_x and not has_zero_y:
                gx = grad * y * (x ** (y - 1.0))
            else:
                y_zero = y.data == 0
                y_one = y.data == 1
                safe_ym1 = dd.where(y_zero, 1.0, y.data - 1.0)
                raw = grad.data * y.data * (x.data ** safe_ym1)
                gx_data = dd.where(y_zero, 0.0, dd.where(y_one, grad.data, raw))
                gx = Tensor(gx_data, requires_grad=False)
        if need_y:
            if not has_zero_x:
                gy = grad * out * x.log()
            else:
                x_zero_nonneg = (x.data == 0) & (y.data >= 0)
                safe_x = dd.where(x_zero_nonneg, 1.0, x.data)
                gy_data = dd.where(x_zero_nonneg, 0.0, grad.data * out.data * safe_x.log())
                gy = Tensor(gy_data, requires_grad=False)
        return (gx, gy)


class SqrtBackward(Node):
    def __init__(self, x):
        super().__init__(
            next_edges=(_make_edge(x),),
            input_metadata=(InputMetadata(x.shape, x.dtype, x.device),),
        )

    def apply(self, grad):
        (out,) = self.saved_tensors
        return (grad / (2.0 * out),)


class ExpBackward(Node):
    def __init__(self, x):
        super().__init__(
            next_edges=(_make_edge(x),),
            input_metadata=(InputMetadata(x.shape, x.dtype, x.device),),
        )

    def apply(self, grad):
        (out,) = self.saved_tensors
        return (grad * out,)


class LogBackward(Node):
    def __init__(self, x):
        super().__init__(
            next_edges=(_make_edge(x),),
            input_metadata=(InputMetadata(x.shape, x.dtype, x.device),),
        )
        self.save_for_backward(x)

    def apply(self, grad):
        (x,) = self.saved_tensors
        return (grad / x,)
```

## Common mistakes

- **Omitting the `c == 0` guard in `PowScalarBackward`** (`pow_scalar_missing_zero_guard`): computing `grad * 0 * (x ** -1)` produces `NaN` wherever `x == 0`.
- **Omitting the `x == 0` guard in `PowTensorBackward`** (`pow_tensor_missing_zero_guard`): evaluating `out * x.log()` at `x == 0` yields `0 * (-inf) = NaN` instead of `0.0`.
- **Swapping base and exponent formulas in `PowTensorBackward`** (`pow_tensor_swaps_base_exponent`): returns `(gy, gx)` instead of `(gx, gy)`.
- **Multiplying by input `x` in `ExpBackward`** (`exp_uses_input_not_output`): computes `grad * x` instead of `grad * exp(x)`.
- **Multiplying instead of dividing in `LogBackward`** (`log_multiplies_instead_of_divides`): computes `grad * x` instead of `grad / x`.
- **Forgetting the factor of 2 in `SqrtBackward`** (`sqrt_missing_factor_two`): returns `grad / out` instead of `grad / (2.0 * out)`, doubling every square-root gradient.
- **Using raw `.data` math in `PowScalarBackward`** (`pow_scalar_raw_data_math`): returns a non-differentiable `Tensor` even when `_grad_enabled = True`.
- **Evaluating `gy` for a non-grad exponent** (`pow_tensor_ignores_non_grad_edge`): fails to return `None` when `exponent.requires_grad` is `False` and crashes or produces `NaN` on negative bases with integer exponents.
- **Importing a forbidden library** (`uses_torch`): violates the module constraint against NumPy, PyTorch, and other autodiff libraries.

## Complexity

Every operation performs $O(N)$ elementwise work over the $N$ output elements in both forward and backward passes, with $O(N)$ memory for saved tensors (`out` for `exp`/`sqrt`, `x` for `log`/`pow` scalar, and `(x, y, out)` for tensor `pow`).

## In the wild

PyTorch declares all five backward rules in `tools/autograd/derivatives.yaml` and implements the power edge-case helpers (`pow_backward`, `pow_backward_self`, `pow_backward_exponent`) in `torch/csrc/autograd/FunctionsManual.h` and `torch/csrc/autograd/FunctionsManual.cpp`.

- **The same.** `exp` (`ExpBackward0`) saves `result` and computes `grad * result` (with `.conj()` for complex tensors); `sqrt` (`SqrtBackward0`) saves `result` and computes `grad / (2 * result)`; `log` (`LogBackward0`) saves `self` and computes `grad / self`; scalar `pow` (`PowBackward0`) calls `pow_backward(grad, self, exponent)` with a zero-exponent guard; and tensor `pow` (`PowBackward1`) calls `pow_backward_self` and `pow_backward_exponent` with the exact same `x == 0, y >= 0 -> 0.0` guard.
- **Different.** PyTorch's `derivatives.yaml` also attaches `result.conj()` for complex Wirtinger derivatives, marks `exp` and `sqrt` with `auto_element_wise` to generate forward-mode JVP rules automatically, and writes the `where` zero guards using differentiable ATen `torch.where` so even zero-boundary points remain compatible with double backward.

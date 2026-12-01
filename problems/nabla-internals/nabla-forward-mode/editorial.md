## The idea

Forward-mode automatic differentiation evaluates $f(x + \dot{x}\,\varepsilon) = f(x) + (J_f(x)\,\dot{x})\,\varepsilon$ in one forward pass by pairing every tensor value (`primal`) with its directional derivative (`tangent`) inside `DualTensor`. Unlike reverse mode, no computation tape is required for first-order directional derivatives: each operation immediately produces both the output primal and its tangent from its inputs.

Because `DualTensor` stores `nabla.Tensor` objects for both `primal` and `tangent` and computes every tangent rule with differentiable `nabla.Tensor` ops, forward mode composes directly with reverse mode: if `x` has `requires_grad=True`, then the scalar tangent $\dot{y} = \nabla f(x) \cdot v$ returned by `jvp(f, x, v)` is itself connected to `x` in the reverse graph. Differentiating $\dot{y}$ with `nabla.grad(tangent, x)` computes $\nabla_x (\nabla f(x) \cdot v) = H(x)\,v$ in one forward JVP pass plus one reverse pass (forward-over-reverse).

## Reference solution (Python)

```python
class DualTensor:
    def __init__(self, primal, tangent):
        if not isinstance(primal, Tensor) or not isinstance(tangent, Tensor):
            raise TypeError("DualTensor primal and tangent must be nabla.Tensor instances")
        if primal.shape != tangent.shape:
            raise RuntimeError(
                f"primal shape {list(primal.shape)} must match tangent shape {list(tangent.shape)}"
            )
        self.primal = primal
        self.tangent = tangent

    def _lift(self, other):
        if isinstance(other, DualTensor):
            return other
        t = _ensure_tensor(other, self.primal)
        return DualTensor(t, zeros_like(t))

    def __add__(self, other):
        o = self._lift(other)
        return DualTensor(self.primal + o.primal, self.tangent + o.tangent)

    def __sub__(self, other):
        o = self._lift(other)
        return DualTensor(self.primal - o.primal, self.tangent - o.tangent)

    def __neg__(self):
        return DualTensor(-self.primal, -self.tangent)

    def __mul__(self, other):
        o = self._lift(other)
        return DualTensor(
            self.primal * o.primal,
            self.tangent * o.primal + self.primal * o.tangent,
        )

    def __truediv__(self, other):
        o = self._lift(other)
        q = self.primal / o.primal
        return DualTensor(q, (self.tangent - q * o.tangent) / o.primal)

    def __pow__(self, exponent):
        if isinstance(exponent, DualTensor):
            p = self.primal ** exponent.primal
            t = (
                exponent.primal * (self.primal ** (exponent.primal - 1.0)) * self.tangent
                + p * self.primal.log() * exponent.tangent
            )
            return DualTensor(p, t)
        if isinstance(exponent, Tensor):
            zero_mask = exponent == 0.0
            safe_exp = where(zero_mask, ones_like(exponent), exponent - 1.0)
            factor = where(zero_mask, zeros_like(exponent), exponent * (self.primal ** safe_exp))
            return DualTensor(self.primal ** exponent, factor * self.tangent)
        if exponent == 0:
            return DualTensor(self.primal ** 0, zeros_like(self.tangent))
        if exponent == 1:
            return DualTensor(self.primal ** 1, self.tangent)
        return DualTensor(
            self.primal ** exponent,
            exponent * (self.primal ** (exponent - 1)) * self.tangent,
        )

    def __matmul__(self, other):
        o = self._lift(other)
        return DualTensor(
            self.primal @ o.primal,
            self.tangent @ o.primal + self.primal @ o.tangent,
        )

    def exp(self):
        p = self.primal.exp()
        return DualTensor(p, p * self.tangent)

    def log(self):
        return DualTensor(self.primal.log(), self.tangent / self.primal)

    def sqrt(self):
        p = self.primal.sqrt()
        return DualTensor(p, self.tangent / (2.0 * p))

    def tanh(self):
        p = self.primal.tanh()
        return DualTensor(p, (1.0 - p * p) * self.tangent)

    def sigmoid(self):
        p = self.primal.sigmoid()
        return DualTensor(p, p * (1.0 - p) * self.tangent)

    def relu(self):
        mask = Tensor((self.primal.data > 0).to(self.primal.dtype), requires_grad=False)
        return DualTensor(self.primal.relu(), self.tangent * mask)

    def sum(self, dim=None, keepdim=False):
        return DualTensor(
            self.primal.sum(dim=dim, keepdim=keepdim),
            self.tangent.sum(dim=dim, keepdim=keepdim),
        )

    def mean(self, dim=None, keepdim=False):
        return DualTensor(
            self.primal.mean(dim=dim, keepdim=keepdim),
            self.tangent.mean(dim=dim, keepdim=keepdim),
        )

    def reshape(self, *shape):
        return DualTensor(self.primal.reshape(*shape), self.tangent.reshape(*shape))

    def transpose(self, dim0, dim1):
        return DualTensor(self.primal.transpose(dim0, dim1), self.tangent.transpose(dim0, dim1))


def jvp(func, primals, tangents):
    single = isinstance(primals, Tensor)
    p_tuple = (primals,) if single else tuple(primals)
    t_tuple = (tangents,) if isinstance(tangents, Tensor) else tuple(tangents)
    if len(p_tuple) != len(t_tuple):
        raise ValueError(f"got {len(p_tuple)} primals and {len(t_tuple)} tangents")
    duals = tuple(DualTensor(p, t) for p, t in zip(p_tuple, t_tuple))
    out = func(duals[0]) if single else func(*duals)
    if isinstance(out, DualTensor):
        return out.primal, out.tangent
    if isinstance(out, tuple) and all(isinstance(o, DualTensor) for o in out):
        return tuple(o.primal for o in out), tuple(o.tangent for o in out)
    raise TypeError(
        f"jvp expected func to return DualTensor or tuple of DualTensor, got {type(out).__name__}"
    )
```

## Common mistakes

- **Skipping the shape check in `DualTensor.__init__`** (`init_skips_shape_check`): allows misaligned primal and tangent tensors to broadcast silently instead of raising `RuntimeError`.
- **Dropping the second product-rule term in `__mul__` or `__matmul__`** (`mul_drops_second_term`, `matmul_drops_second_term`): works when the right operand is a constant, but gives wrong tangents whenever both operands depend on the input (such as `x * x` or `a @ b`).
- **Using the wrong sign in `__truediv__`** (`truediv_wrong_sign`): computing `(tangent + q * o.tangent) / o.primal` flips the sign of the denominator's derivative.
- **Delegating constant `Tensor` exponents to `DualTensor ** DualTensor`** (`pow_tensor_takes_log_on_zero`): evaluates `log(0)` or `log(negative)` multiplied by zero tangent, producing `NaN` where PyTorch returns finite tangents.
- **Writing `tanh`'s derivative as `1 - p` instead of `1 - p * p`** (`tanh_wrong_derivative`): confuses `tanh` with `sigmoid`-like formulas.
- **Using `>= 0` instead of `> 0` in `relu`** (`relu_tangent_one_at_zero`): disagrees with PyTorch's subgradient `0` at `x == 0`.
- **Computing tangents on raw `.data`** (`detaches_tangent_breaks_for_hvp`): first-order `jvp` passes, but the tangent is detached and forward-over-reverse HVP via `nabla.grad(tangent, x)` fails.
- **Silently zipping mismatched lengths in `jvp`** (`jvp_ignores_length_mismatch`): drops trailing primals or tangents instead of raising `ValueError`.
- **Importing a forbidden library** (`uses_torch`): violates the pure-`dyad` constraint.

## Complexity

One `jvp(func, primals, tangents)` call executes every operation once on `(primal, tangent)`, costing roughly $2\times$ a plain forward pass and $O(1)$ extra memory beyond the live activations (no backward graph is needed unless `primals` have `requires_grad=True` for forward-over-reverse). Computing a full $m \times n$ Jacobian takes $n$ forward-mode passes versus $m$ reverse-mode passes, so forward mode wins whenever $n < m$.

## In the wild

PyTorch 2.15 implements forward-mode AD without a Python wrapper class like `DualTensor`:

- **`torch/csrc/autograd/forward_grad.h`**: every C++ `Tensor` can attach a `ForwardGrad` object on its `AutogradMeta` mapping integer nesting levels (`ForwardADLevel`) to tangent tensors. Using process-wide integer levels (`ForwardADLevel::get_next_idx` / `release_idx`) lets nested `jvp`-over-`jvp` calls keep their tangents isolated without leaking state when exiting a level.
- **`torch/autograd/forward_ad.py`** and **`torch/_functorch/eager_transforms.py`**: `forward_ad` exposes `dual_level()`, `make_dual(tensor, tangent)`, and `unpack_dual(tensor)` on top of `ForwardGrad`; `torch.func.jvp` builds on those dual levels to support arbitrary PyTorch ops (including in-place ops and custom `autograd.Function.jvp`), and composes with `torch.func.grad` for forward-over-reverse HVPs.

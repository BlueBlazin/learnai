After this lesson your engine computes arbitrary higher-order derivatives (second, third, and mixed partials) via `create_graph=True`, accumulates differentiable leaf gradients out of place, computes exact Hessian-vector products (`hvp`) in $O(1)$ backward passes without ever forming the Hessian matrix, and checks second-order derivatives with `gradgradcheck`. This is the final lesson of the safety, `grad`, and higher-order group.

## What is already in your file

Your file already defines:

- Every backward node written strictly in differentiable `nabla` operations (never raw `dyad` arithmetic on `.data`), so running any `node.apply(*slots)` while `_grad_enabled` is `True` automatically builds a computation graph for the backward pass itself.
- `Engine._run_ready_queue`, which already sets `_grad_enabled = bool(create_graph)` for the duration of the backward pass and restores it in a `finally` block.
- `grad(outputs, inputs, grad_outputs=None, retain_graph=None, create_graph=False, allow_unused=False)` and `gradcheck(func, inputs, eps=1e-6, atol=1e-5, rtol=1e-3, raise_exception=True)`.
- `AccumulateGrad.apply` and `Tensor.backward`, which you extend in this lesson.

Search the file for `# ---- nabla-create-graph ----`: your new stubs `hvp` and `gradgradcheck` sit near the end of the file. You also replace the `# nabla-create-graph` stub lines inside `AccumulateGrad.apply` and `Tensor.backward`.

## Mental model

Three pieces turn an existing reverse-mode engine into a higher-order engine:

1. **Higher-order differentiation for free (`create_graph=True`).** Because every backward node computes its local VJP using `nabla.Tensor` ops, turning `_grad_enabled = True` during backward makes the backward pass record its own graph of `Node`s. Two small safeguards make `Tensor.backward(..., create_graph=True)` behave cleanly:
   - When `retain_graph is None`, `Tensor.backward` defaults `retain_graph = bool(create_graph)` so intermediate graphs stay alive for subsequent differentiation.
   - Inside `AccumulateGrad.apply(grad)`, when `_grad_enabled` is `True`, leaf accumulation must stay differentiable: instead of cloning into a detached tensor or calling `var.grad.data.add_(grad.data)` in place, it assigns `var.grad = grad` (when `None`) or `var.grad = var.grad + grad` out of place, so `var.grad` carries a live `grad_fn` even across multiple `backward(create_graph=True)` calls.
2. **Hessian-vector products (`hvp`) in $O(1)$ backward passes.** For a scalar function $f : \mathbb{R}^n \to \mathbb{R}$, explicitly forming the $n \times n$ Hessian $H = \nabla^2 f(x)$ requires $n$ backward passes and $O(n^2)$ memory. By Pearlmutter's reverse-over-reverse trick, for any direction vector $v \in \mathbb{R}^n$ treated as constant:
   $$\nabla_x \langle \nabla_x f(x), v \rangle = (\nabla^2 f(x))^\top v = H(x) v$$
   Computing $g = \nabla_x f(x)$ with `create_graph=True` and then differentiating the scalar dot product $(g \cdot v).\text{sum}()$ with respect to $x$ yields the exact product $H(x) v$ in just two reverse passes and $O(n)$ memory.
3. **Second-order verification (`gradgradcheck`).** A backward formula can be numerically right for first derivatives while silently breaking second derivatives (for example, a custom `Function` that detaches saved tensors or computes `grad * x` on raw `.data`). Wrapping `func` into a function that returns its differentiable first-order gradients (`grad(func(*args), diff_inputs, create_graph=True)`) and passing that wrapper to `gradcheck` checks every entry of the analytic second derivative against central finite differences of the first derivative.

> [!CHECK Suppose a custom `Function` computes `y = x * x` in `forward` and returns `Tensor(g.data * (x.data * 2.0), requires_grad=False)` in `backward`. Predict what `gradcheck` and `gradgradcheck` return on `lambda t: CustomSquare.apply(t).sum()` at `t = [1.5, -2.0]`.]
> `gradcheck` returns `True` because the first-order numerical derivative `2 * t = [3.0, -4.0]` matches the returned tensor exactly. `gradgradcheck` fails (`AssertionError` or `False`): because the custom `backward` returned a detached tensor (`requires_grad=False`), the analytic second derivative is `0.0`, while central finite differences of the first derivative measure `2.0`.

## Specification

Write `hvp`, `gradgradcheck`, and update `AccumulateGrad.apply` and `Tensor.backward`.

```python
class AccumulateGrad(Node):
    def apply(self, grad): ...

class Tensor:
    def backward(self, gradient=None, retain_graph=None, create_graph=False): ...

def hvp(func, x, v): ...

def gradgradcheck(func, inputs, eps=1e-6, atol=1e-5, rtol=1e-3, raise_exception=True): ...
```

### `AccumulateGrad.apply(self, grad)`

- If `grad is None`, returns `()`.
- If `_grad_enabled` is true: accumulates differentiably out of place (`var.grad = grad` if `var.grad is None`, else `var.grad = var.grad + grad`), preserving `requires_grad` and `grad_fn` on `var.grad`.
- If `_grad_enabled` is false: preserves existing non-grad accumulation (detached clone on first write, in-place `var.grad.data.add_(grad.data)` on subsequent writes).
- Returns `()`.

### `Tensor.backward(self, gradient=None, retain_graph=None, create_graph=False)`

- Keeps all existing checks (`requires_grad`, scalar default `gradient`, `TypeError` on non-`Tensor` `gradient`, `RuntimeError` on shape mismatch).
- When `retain_graph is None`, sets `retain_graph = bool(create_graph)`.
- Forwards `retain_graph=retain_graph` and `create_graph=create_graph` to `Engine.backward`.

### `hvp(func, x, v)`

- `func` takes one `Tensor` and returns a scalar (1-element) `Tensor`. `x` and `v` are floating-point `Tensor`s of identical shape; if `x.shape != v.shape`, raises `RuntimeError`.
- Clones `x` into a fresh leaf `Tensor` with `requires_grad=True` and `v` into a constant `Tensor` with `requires_grad=False`, so caller tensors and their `.grad` attributes are never mutated (even when `v is x` or `v.requires_grad` is `True`).
- Computes `(g,) = grad(func(x_var), x_var, create_graph=True)`. If `g.requires_grad` is `False` (constant gradient / zero Hessian, such as a linear function), returns `(g.detach(), zeros_like(x_var))`. Otherwise computes `(hv,) = grad((g * v_const).sum(), x_var, allow_unused=True)` and returns `(g.detach(), zeros_like(x_var) if hv is None else hv.detach())`.
- Returns `(grad_x, hvp_x)`, where `grad_x` is $\nabla f(x)$ and `hvp_x` is $\nabla^2 f(x) v$, both detached. (Note that PyTorch's `torch.autograd.functional.hvp` returns `(f(x), H(x) v)` instead of `(grad_x, H(x) v)`; `nabla.hvp` returns the gradient alongside the HVP.)

### `gradgradcheck(func, inputs, eps=1e-6, atol=1e-5, rtol=1e-3, raise_exception=True)`

- Accepts a single `Tensor` or a tuple/list of arguments in `inputs` (differentiated `Tensor`s must be `dd.float64`). If no input has `requires_grad=True`, returns `True`.
- Checks second-order derivatives of scalar-valued `func(*inputs)` by invoking `gradcheck` on a wrapper that returns the first-order gradients of `func` with respect to its `requires_grad=True` inputs (returning a single `Tensor` if there is one differentiated input, or a tuple of `Tensor`s if there are several).
- Handle both call modes that `gradcheck` makes to the wrapper:
  - When all `n_diff` differentiated inputs arrive with `requires_grad=True` (the analytical pass), compute `grad(func(*args), diff_inputs, create_graph=True)` so `gradcheck` differentiates through the first-order backward pass.
  - When fewer than `n_diff` inputs arrive with `requires_grad=True` (during `gradcheck`'s output probe and during `numerical_grad`'s per-input finite-difference perturbations, where one input has `requires_grad=False`), clone the arguments restoring the original `requires_grad` flags from `inputs` and return `grad(func(*copies), req, create_graph=False)` so every first-order gradient component is evaluated cleanly for finite differences.
- Returns `True` on pass; on mismatch, raises `AssertionError` if `raise_exception=True` or returns `False` if `raise_exception=False`.

## Verification table

Confirm your implementation matches these float64 outcomes (verified against PyTorch 2.15):

| expression | expected result / behavior |
|---|---|
| `x = [2.0, -1.5]`; 1st, 2nd, 3rd derivs of `(x ** 4).sum()` via `grad(..., create_graph=True)` | `[32.0, -13.5]`, `[48.0, 27.0]`, `[48.0, -36.0]` |
| `a = [2.0, 3.0]`; `(a**3).sum().backward(create_graph=True); (a**2).sum().backward(create_graph=True)` | `a.grad == [16.0, 33.0]`, `grad(a.grad.sum(), a)[0] == [14.0, 20.0]` |
| `q(t) = (t**3).sum() + 0.5 * ((t*t).sum()**2)` at `x = [1.0, -2.0]`, `v = [0.5, 1.5]`; `hvp(q, x, v)` | `g == [13.0, -8.0]`, `hv == [-2.0, 17.0]` (both detached) |
| `y = (x**3).sum(); y.backward(create_graph=True); y.backward()` | 2nd call succeeds (`retain_graph` defaulted to `True`) |
| `gradgradcheck(f_broken, x, raise_exception=False)` (detached 1st backward) | returns `False` (raises `AssertionError` when `raise_exception=True`) |

## Constraints

- Gradients, HVPs, and higher-order derivatives are compared against PyTorch 2.15 in float64 (`rtol=1e-9, atol=1e-9`), and HVPs against central finite differences of the gradient (`rtol=1e-6, atol=1e-6`).
- `hvp` must not mutate `x`, `v`, or their `.grad` attributes, and must return detached tensors.
- `gradgradcheck` must support both single-input and multi-input (`2+` `requires_grad=True` tensors) functions.
- No NumPy, PyTorch, JAX, MLX, Autograd, or TensorFlow in your file.

## Why this matters

Higher-order derivatives power gradient-penalty losses (WGAN-GP), bilevel and meta-learning (MAML), physics-informed neural networks (differentiating PDE residuals), and curvature-aware optimization (Hessian-free Newton-CG and Lanczos eigenspectrum analysis via `hvp`). Writing backward formulas in differentiable tensor ops means every new op gains arbitrary-order derivatives automatically.

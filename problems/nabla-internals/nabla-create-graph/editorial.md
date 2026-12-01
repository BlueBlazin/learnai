## The idea

Because every backward node in `nabla` was written in differentiable `nabla` tensor operations, turning `_grad_enabled = True` during a backward pass (`create_graph=True`) records a new computation graph through the VJP formulas automatically:

1. **Differentiable leaf accumulation (`AccumulateGrad.apply`) and `retain_graph` default (`Tensor.backward`).** When `_grad_enabled` is true, `AccumulateGrad.apply` assigns `var.grad = grad if var.grad is None else var.grad + grad` out of place so `var.grad` stays differentiable across multiple `backward(create_graph=True)` calls. `Tensor.backward` defaults `retain_graph = bool(create_graph)` when `retain_graph is None` so the forward graph is not freed before higher-order passes run.
2. **Exact Hessian-vector products (`hvp`).** By Pearlmutter's reverse-over-reverse identity, differentiating $\langle \nabla f(x), v \rangle$ with respect to $x$ (holding $v$ constant) yields $H(x) v$ in two reverse passes and $O(n)$ memory, avoiding the $O(n^2)$ cost of materializing $H(x)$.
3. **Second-order verification (`gradgradcheck`).** Checking the derivatives of `grad(func(*args), diff_inputs, create_graph=True)` with `gradcheck` verifies every second partial derivative against central finite differences of the first derivative, catching custom `Function`s or backward ops whose first derivative is right but whose backward pass is not differentiable.

## Reference solution (Python)

```python
class AccumulateGrad(Node):
    def apply(self, grad):
        if grad is None:
            return ()
        var = self.variable
        if _grad_enabled:
            var.grad = grad if var.grad is None else var.grad + grad
        else:
            if var.grad is None:
                var.grad = Tensor(grad.data.clone(), requires_grad=False)
            else:
                var.grad.data.add_(grad.data)
        return ()


def hvp(func, x, v):
    if x.shape != v.shape:
        raise RuntimeError(f"x and v must have the same shape, got {x.shape} and {v.shape}")
    x_var = Tensor(x.data.clone(), requires_grad=True)
    v_const = Tensor(v.data.clone(), requires_grad=False)
    y = func(x_var)
    (g,) = grad(y, x_var, create_graph=True)
    (hv,) = grad((g * v_const).sum(), x_var)
    return g.detach(), hv.detach()


def gradgradcheck(func, inputs, eps=1e-6, atol=1e-5, rtol=1e-3, raise_exception=True):
    in_tuple = (inputs,) if isinstance(inputs, Tensor) else tuple(inputs)
    n_diff = sum(1 for a in in_tuple if isinstance(a, Tensor) and a.requires_grad)
    if n_diff == 0:
        return True

    def grad_sum(*args):
        target_args = list(args)
        diff_inputs = [a for a in target_args if isinstance(a, Tensor) and a.requires_grad]
        if len(diff_inputs) != n_diff:
            copies = [
                Tensor(a.data.clone(), requires_grad=orig.requires_grad)
                if isinstance(a, Tensor)
                else a
                for a, orig in zip(args, in_tuple)
            ]
            req = [c for c in copies if isinstance(c, Tensor) and c.requires_grad]
            y = func(*copies)
            gs = grad(y, req, create_graph=False)
            return gs if len(gs) > 1 else gs[0]
        y = func(*target_args)
        gs = grad(y, diff_inputs, create_graph=True)
        return gs if len(gs) > 1 else gs[0]

    return gradcheck(
        grad_sum,
        in_tuple,
        eps=eps,
        atol=atol,
        rtol=rtol,
        raise_exception=raise_exception,
    )
```

In `Tensor.backward`, after validating `self.requires_grad` and `gradient`, setting `if retain_graph is None: retain_graph = bool(create_graph)` and forwarding `retain_graph` and `create_graph` to `Engine.backward` completes higher-order `.backward()`.

## Common mistakes

- **Ignoring `create_graph=True` in `Tensor.backward`** (`backward_ignores_create_graph`): forwards `create_graph=False`, producing detached `.grad` tensors that cannot be differentiated again.
- **Not defaulting `retain_graph = bool(create_graph)`** (`backward_forgets_retain_default`): frees saved tensors immediately during `backward(create_graph=True)`.
- **Mutating `var.grad.data` in place inside `AccumulateGrad.apply` even when `_grad_enabled` is true** (`accumulate_grad_always_inplace`): severs the graph on accumulated leaf gradients across multiple `backward(create_graph=True)` calls.
- **Forgetting `create_graph=True` in `hvp`** (`hvp_forgets_create_graph`): makes the second `grad` call fail because `g` has no `grad_fn`.
- **Differentiating `g.sum()` instead of `(g * v_const).sum()` in `hvp`** (`hvp_forgets_v_multiply`): returns Hessian row sums $H \mathbf{1}$ instead of $H v$.
- **Delegating `gradgradcheck` straight to `gradcheck(func, inputs)`** (`gradgradcheck_skips_second_order`): checks only first derivatives and accepts a custom `Function` whose backward detaches tensors.
- **Returning `True` unconditionally from `gradgradcheck`** (`gradgradcheck_always_true`): hides broken second derivatives.
- **Testing `if not diff_inputs:` instead of `if len(diff_inputs) != n_diff:` in `gradgradcheck`** (`gradgradcheck_breaks_multi_input`): fails on any function with 2+ differentiable inputs because `numerical_grad` clears `requires_grad` on only one argument at a time.
- **Importing a forbidden library** (`uses_torch`): violates the pure-`dyad` constraint.

## Complexity

Computing `hvp(func, x, v)` runs one forward pass and two reverse passes, taking $O(1)$ times the cost of a single gradient evaluation and $O(n)$ memory (versus $O(n)$ passes and $O(n^2)$ memory to form the full Hessian). `gradgradcheck` scales with the number of scalar elements across all inputs and first-order gradient outputs, so it is used on small float64 test tensors.

## In the wild

PyTorch 2.15 implements these mechanisms across three modules (following Barak A. Pearlmutter, "Fast Exact Multiplication by the Hessian", *Neural Computation*, 1994):

- **`torch/csrc/autograd/functions/accumulate_grad.h`**: `AccumulateGrad::accumulateGrad` explicitly branches on `GradMode::is_enabled()`: when grad mode is off it steals `new_grad` or adds in place (`variable_grad += new_grad`, Case 2.3); when grad mode is on it computes `result = variable_grad + new_grad` out of place (Case 3.2) so `variable.grad` remains differentiable.
- **`torch/autograd/functional.py`**: implements `hvp(func, inputs, v=None, create_graph=False, strict=False)` and `vhp(...)`. Notice a real difference: PyTorch's `functional.hvp` returns `(func(inputs), H @ v)` and runs three reverse passes (the "double backward trick" to handle general functions without assuming symmetry), explicitly noting in its docstring that `vhp` is faster when the Hessian is symmetric, whereas `nabla.hvp` uses the two-pass reverse-over-reverse trick directly and returns `(grad_x, H @ v)`.
- **`torch/autograd/gradcheck.py`**: implements `gradgradcheck`, which supports checking both reverse-over-reverse (`check_rev_over_rev=True`) and forward-over-reverse (`check_fwd_over_rev`) second derivatives (previewing the forward-mode dual tensors coming in `nabla-forward-mode`).

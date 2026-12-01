## The idea

Reverse-mode differentiation propagates an upstream gradient from the output tensor back through the recorded `Node` graph using the chain rule. Each `Node.apply(grad)` computes local vector-Jacobian products for its forward inputs, and `Engine._run_chain` forwards each input gradient along the corresponding entry of `node.next_edges`.

Three invariants make this walk match PyTorch:

- **Single-element implicit seeding.** `y.backward()` computes $\partial y / \partial x$ for a scalar (one-element) output by seeding $\partial y / \partial y = 1$. For a multi-element tensor $y$, the Jacobian has one row per output element, so the caller must supply a cotangent vector `gradient` of shape `y.shape` to compute the vector-Jacobian product $g^\top J$.
- **Leaf-only accumulation.** Non-leaf tensors never write to `.grad`. Only `AccumulateGrad` sinks update `variable.grad`, and they add into any existing gradient so micro-batch accumulation works across separate forward/backward passes.
- **No graph recording during normal backward.** Backward formulas use differentiable `nabla` ops (`grad * b`), so the engine disables `_grad_enabled` for the walk (restoring it in `finally`) to avoid attaching `grad_fn`s to gradients.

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
```

```python
class AddBackward(Node):
    def apply(self, grad):
        return (grad, grad)


class MulBackward(Node):
    def apply(self, grad):
        a, b = self.saved_tensors
        ga = grad * b if self.next_edges[0].function is not None else None
        gb = grad * a if self.next_edges[1].function is not None else None
        return (ga, gb)
```

```python
class Engine:
    @staticmethod
    def backward(
        roots,
        grad_outputs,
        retain_graph=False,
        create_graph=False,
        inputs=None,
        accumulate_grad=True,
    ):
        return Engine._run_chain(roots[0], grad_outputs[0])

    @staticmethod
    def _run_chain(root, grad):
        global _grad_enabled
        prev = _grad_enabled
        _grad_enabled = False
        try:
            root_edge = _make_edge(root)
            if root_edge.function is None:
                return
            stack = [(root_edge.function, grad)]
            while stack:
                node, g = stack.pop()
                if g is None:
                    continue
                if isinstance(node, AccumulateGrad):
                    node.apply(g)
                    continue
                grads_in = node.apply(g)
                for edge, g_in in zip(node.next_edges, grads_in):
                    if edge.function is not None and g_in is not None:
                        stack.append((edge.function, g_in))
        finally:
            _grad_enabled = prev
```

```python
class Tensor:
    def backward(self, gradient=None, retain_graph=None, create_graph=False):
        if not self.requires_grad:
            raise RuntimeError(
                "element 0 of tensors does not require grad and does not have a grad_fn"
            )
        if gradient is None:
            if self.numel() != 1:
                raise RuntimeError("grad can be implicitly created only for scalar outputs")
            gradient = ones_like(self)
        else:
            if not isinstance(gradient, Tensor):
                raise TypeError(f"gradient must be a Tensor, got {type(gradient).__name__}")
            if gradient.shape != self.shape:
                raise RuntimeError(
                    f"Mismatch in shape: grad_output has a shape of {list(gradient.shape)} "
                    f"and output has a shape of {list(self.shape)}."
                )
        if retain_graph is None:
            retain_graph = bool(create_graph)
        Engine.backward(
            [self],
            [gradient],
            retain_graph=retain_graph,
            create_graph=create_graph,
        )
```

Starting `_run_chain` with `_make_edge(root)` unifies two cases automatically: for a non-leaf output it begins at `root.grad_fn`, and for a leaf tensor with `requires_grad=True` it begins directly at its `AccumulateGrad` sink so `leaf.backward()` deposits `1.0` into `leaf.grad`.

## Common mistakes

- **Overwriting `leaf.grad` instead of accumulating** (`overwrites_leaf_grad`): setting `var.grad = ...` unconditionally discards gradients from earlier backward calls on the same leaf.
- **Writing `.grad` onto non-leaf tensors** (`populates_non_leaf_grad`): setting `self.grad = gradient` at the start of `Tensor.backward` populates `.grad` on intermediate outputs, violating PyTorch's leaf-only rule.
- **Allowing `backward()` without `gradient` on multi-element tensors** (`accepts_non_scalar_without_grad`): implicitly creating `ones_like(self)` when `self.numel() > 1` hides a shape error that PyTorch rejects with `RuntimeError`.
- **Swapping operands in `MulBackward.apply`** (`mul_backward_swapped`): returning `(grad * a, grad * b)` instead of `(grad * b, grad * a)` computes the derivative of $a \cdot b$ with respect to the wrong variable whenever $a \neq b$.
- **Dropping one branch in `AddBackward.apply`** (`add_backward_drops_rhs`): returning `(grad, None)` cuts off gradient flow to the right-hand addend.
- **Seeding scalar output with the wrong value** (`forgets_scalar_seed`): seeding with zeros instead of `ones_like(self)` collapses every gradient along the chain to zero.
- **Ignoring an explicit `gradient` argument** (`ignores_explicit_gradient`): always substituting `ones_like(self)` breaks vector-Jacobian products with non-unit upstream seeds.
- **Leaving `_grad_enabled = True` during backward** (`leaves_grad_enabled_during_backward`): causes `MulBackward.apply` to record a new graph during backward, attaching a `grad_fn` and `requires_grad=True` to leaf `.grad`.
- **Importing a forbidden library** (`uses_torch`): violates the module constraint against NumPy, PyTorch, and other autodiff libraries.

## Complexity

On a chain or tree with $V$ nodes and $E$ edges, `_run_chain` visits each node and edge once: $O(V + E)$ graph traversal work plus the cost of each `Node.apply` tensor op, and $O(V)$ stack space. Note that on a DAG with fan-out, a plain stack walk without merging would visit shared ancestors once per path (exponentially many times on chained diamonds), which the next lesson fixes.

## In the wild

PyTorch's leaf accumulation lives in `AccumulateGrad::apply` in `torch/csrc/autograd/functions/accumulate_grad.h`, and backward execution runs in `Engine::execute` in `torch/csrc/autograd/engine.cpp`.

- **The same.** In `accumulate_grad.h`, when `variable.grad()` is undefined and grad mode is off, PyTorch initializes `.grad` (cloning if another reference shares the tensor so later writes stay isolated); when `.grad` is already defined and grad mode is off, it updates in place with `variable_grad += new_grad`; when grad mode is on (`create_graph=True`), it uses out-of-place `variable_grad = variable_grad + new_grad` so the sum remains differentiable.
- **Different.** PyTorch's `AccumulateGrad::apply` also has an ownership-stealing fast path (avoiding a clone when the incoming gradient's reference count is 1 and grad mode is off), acquires a per-variable mutex for multithreaded backward execution across devices, and runs post-accumulate-grad hooks. `nabla` always clones on first initialization and runs single-threaded, keeping the semantics identical while avoiding reference-counting and locking boilerplate.

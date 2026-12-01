After this lesson your library can run reverse-mode differentiation on chains and trees of additions and multiplications by calling `y.backward()`, populating `.grad` on every reachable leaf tensor. This is the second lesson of the engine core group.

## What is already in your file

Your file already defines `Edge`, `InputMetadata`, `_grad_enabled`, `Node`, `AccumulateGrad.__init__`, `_make_edge`, `Tensor` (`__init__`, `is_leaf`, `__add__`, `__mul__`, metadata forwarders), `AddBackward.__init__`, `MulBackward.__init__`, and the factories (`tensor`, `ones_like`, `zeros_like`, etc.).

Search the file for `# ---- nabla-first-backward ----`: your stubs sit under it in five places (`AccumulateGrad.apply`, `Engine`, `Tensor.backward`, `AddBackward.apply`, and `MulBackward.apply`).

## Mental model

A backward pass starts at an output tensor $y$ with an **upstream seed gradient** $g = \partial L / \partial y$ (for a scalar loss $L = y$, this seed is $1$) and walks backward along `next_edges` toward the leaves.

At each step, a `Node` receives the upstream gradient $g$ for its output and returns one **local input gradient** per forward operand, in the exact order of `next_edges`:

- For $z = a + b$: $\frac{\partial z}{\partial a} = 1$ and $\frac{\partial z}{\partial b} = 1$, so `AddBackward.apply(g)` returns `(g, g)`.
- For $z = a \cdot b$: $\frac{\partial z}{\partial a} = b$ and $\frac{\partial z}{\partial b} = a$, so `MulBackward.apply(g)` retrieves `(a, b)` from `self.saved_tensors` and returns `(g * b, g * a)` (or `None` for any operand whose edge has `function is None`).

Three rules govern how gradients flow and land:

1. **Only leaves store `.grad`.** An intermediate (non-leaf) tensor keeps `.grad = None`. Gradients reach leaves solely through their `AccumulateGrad` sink nodes.
2. **Leaf `.grad` accumulates across calls.** Calling `backward()` on a second computation graph built from the same leaf `x` adds the new gradient into `x.grad` rather than overwriting it. Users explicitly reset `x.grad = None` between optimization steps.
3. **Gradient recording is turned off during backward.** Backward `apply` methods are written using ordinary differentiable `nabla` tensor operations (such as `grad * b`), not raw `dyad` arithmetic on `.data`. That lets a later module turn recording on for higher-order derivatives (`create_graph=True`) without rewriting any operation. In this lesson, the engine sets `_grad_enabled = False` for the duration of the backward walk (restoring it in a `finally` block) so backward ops do not build an extra graph and leaf `.grad` tensors have `requires_grad=False` and `grad_fn=None`.

> [!CHECK Suppose `x` is a scalar leaf with `requires_grad=True`. You run `(x * 2.0).backward()`, and then without resetting `x.grad`, you run `(x * 5.0).backward()`. What is `x.grad` afterward, and what is `p.grad` on the intermediate tensor `p = x * 2.0`?]
> `x.grad` is `7.0` (`2.0 + 5.0`), because `AccumulateGrad.apply` accumulates across backward calls. `p.grad` is `None`, because non-leaf tensors do not retain `.grad` by default.

## Specification

Write the bodies of the stubs in the starter. In this lesson, graphs are chains and trees where each intermediate node has a single consumer (fan-out DAGs arrive in the next lesson).

### `AddBackward.apply` and `MulBackward.apply`

```python
class AddBackward(Node):
    def apply(self, grad): ...

class MulBackward(Node):
    def apply(self, grad): ...
```

- **`AddBackward.apply(grad)`** returns `(grad, grad)`.
- **`MulBackward.apply(grad)`** unpacks `a, b = self.saved_tensors`. For slot `0`, it computes `grad * b` (using `nabla` multiplication) when `self.next_edges[0].function is not None`, else `None`. For slot `1`, it computes `grad * a` when `self.next_edges[1].function is not None`, else `None`. Returns `(ga, gb)`.

### `AccumulateGrad.apply`

```python
class AccumulateGrad(Node):
    def apply(self, grad): ...
```

- If `grad is None`, returns `()`.
- Otherwise accumulates `grad` into `self.variable.grad` and returns `()`.
- When `_grad_enabled` is `False` (the normal backward pass here): if `self.variable.grad is None`, stores a fresh detached copy `Tensor(grad.data.clone(), requires_grad=False)` so later accumulation never mutates a caller's seed tensor; if `self.variable.grad` already exists, adds `grad.data` into it (in place via `add_` or as a fresh non-grad `Tensor` holding the sum).
- When `_grad_enabled` is `True` (a hand-off path finished in `nabla-create-graph`), raise `NotImplementedError` (or accumulate differentiably via `var.grad = grad if var.grad is None else var.grad + grad`).

### `Engine`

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
    ): ...

    @staticmethod
    def _run_chain(root, grad): ...
```

- **`Engine.backward(roots, grad_outputs, ...)`** calls `Engine._run_chain(roots[0], grad_outputs[0])` in this lesson. (The extra keyword parameters stay in the signature for later lessons.)
- **`Engine._run_chain(root, grad)`**:
  - Temporarily disables module-level `_grad_enabled` for the backward walk and restores the previous value in a `finally` block.
  - Resolves the starting edge via `_make_edge(root)` (which handles both non-leaf outputs and direct `leaf.backward()` calls); if its `function` is `None`, returns immediately.
  - Traverses the backward graph iteratively (using an explicit stack or queue, without recursion), carrying `(node, upstream_grad)` work items:
    - Skips any item whose upstream gradient is `None`.
    - Invokes `node.apply(upstream_grad)` to obtain the input gradients (or `()` for an `AccumulateGrad` sink).
    - Pairs each returned input gradient with its matching entry in `node.next_edges` and enqueues `(edge.function, input_grad)` whenever both `edge.function` and `input_grad` are non-`None`.

### `Tensor.backward`

```python
class Tensor:
    def backward(self, gradient=None, retain_graph=None, create_graph=False): ...
```

- If `not self.requires_grad`, raises `RuntimeError`.
- If `gradient is None`:
  - If `self.numel() != 1`, raises `RuntimeError` (an implicit seed gradient is allowed only for single-element outputs, such as 0-D scalars or shape `(1, 1)`).
  - Sets `gradient = ones_like(self)`.
- If `gradient is not None`:
  - If `not isinstance(gradient, Tensor)`, raises `TypeError`.
  - If `gradient.shape != self.shape`, raises `RuntimeError`.
- If `retain_graph is None`, sets `retain_graph = bool(create_graph)`.
- Calls `Engine.backward([self], [gradient], retain_graph=retain_graph, create_graph=create_graph)`.

## Example (faded)

Trace `p = x * w`, `z = p + b` with scalar leaves `x = 2.0`, `w = -3.0`, `b = 1.5` (all `requires_grad=True`):

1. **Forward.** `p = -6.0` (`MulBackward` saves `(x, w)`), `z = -4.5` (`AddBackward`).
2. **Seed.** `z.backward()` has `gradient=None` and `z.numel() == 1`, so `gradient = ones_like(z)` with value `1.0`.
3. **Through `AddBackward`.** `AddBackward.apply(1.0)` returns `(1.0, 1.0)`. The right edge targets `AccumulateGrad(b)`, which sets `b.grad = 1.0`. The left edge targets `MulBackward` with upstream gradient `1.0`.
4. **Through `MulBackward` (your turn).** What tuple `(ga, gb)` does `MulBackward.apply(1.0)` return from saved `(x, w) = (2.0, -3.0)`? Verify that `x.grad == -3.0`, `w.grad == 2.0`, `b.grad == 1.0`, and `p.grad is None`.

## Constraints

- Gradients are compared against PyTorch 2.15 in float64 (`rtol=1e-9, atol=1e-9`) and float32 (`rtol=1e-5, atol=1e-6`).
- All operands in a binary op have identical shapes in this lesson (broadcast un-reduction arrives in a later lesson), and every graph is a chain or tree (no fan-out).
- Do not call `.backward()` twice on the same graph unless `retain_graph=True` (a later lesson frees saved tensors after backward).
- No NumPy, PyTorch, JAX, MLX, Autograd, or TensorFlow in your file.

## Why this matters

Every deep learning training step invokes `loss.backward()` on a scalar loss tensor, and custom layers or vector-Jacobian products pass an explicit `gradient` seed tensor of matching shape. Keeping `.grad` strictly on leaves prevents storing megabytes of intermediate activation gradients that optimizers never read, and accumulating across calls is what makes gradient accumulation over micro-batches work automatically in PyTorch.

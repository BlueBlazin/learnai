After this lesson your engine differentiates general matrix products (`matmul` and `@`) across 1-D, 2-D, and batched inputs with broadcast batch axes. This is the first lesson of the matrix products, indexing, and multi-output nodes group.

## What is already in your file

Your file already defines `Node`, `InputMetadata`, `_make_edge`, `_grad_enabled`, `Engine._run_topo` (with central `sum_to_size` un-broadcasting), `sum_to_size`, `Tensor` (arithmetic, `unsqueeze`, `squeeze`, `transpose`, `mT`, `T`, `backward`), `gradcheck`, and `dyad`'s `dd.matmul`.

This lesson also provides one forwarding method on `Tensor` (already complete in your file): `Tensor.matmul(self, other)`, which calls `matmul(self, other)`.

Search the file for `# ---- nabla-matmul ----`: your stubs sit in two places (`Tensor.__matmul__`, and `MatmulBackward` plus `matmul`).

## Mental model

For two 2-D matrices $A$ of shape $(m, k)$ and $B$ of shape $(k, n)$ producing $C = A B$ of shape $(m, n)$, an upstream gradient $G = \partial L / \partial C$ of shape $(m, n)$ maps back to the inputs by swapping the inner and outer matrix axes:

$$\frac{\partial L}{\partial A} = G B^\top \quad (m, n) \times (n, k) \to (m, k), \qquad \frac{\partial L}{\partial B} = A^\top G \quad (k, m) \times (m, n) \to (k, n).$$

PyTorch's `matmul` extends that 2-D rule to every rank combination from 1-D dot products up to arbitrary batched tensors with broadcast batch axes. Three details make the general VJP work cleanly for all ranks:

1. **Swap only the last two axes with `.mT`, never `.T`.** For batched operands $A$ of shape $(\dots, m, k)$ and $B$ of shape $(\dots, k, n)$, the batch axes stay aligned while only the matrix axes transpose. Calling `.T` reverses every axis (turning `(5, 4, 6)` into `(6, 4, 5)`), whereas `.mT` swaps only the last two axes (`(5, 4, 6)` becomes `(5, 6, 4)`).
2. **Un-broadcast batch dimensions.** When batch prefixes broadcast, for instance `(2, 1, 3, 4) @ (5, 4, 6) -> (2, 5, 3, 6)`, the products `G @ B.mT` and `A.mT @ G` have the broadcast batch shape `(2, 5, ...)`. Reducing back to `a.shape` and `b.shape` with `sum_to_size` (either directly in `MatmulBackward.apply` or through `Engine._run_topo`) sums gradients across every broadcast batch axis.
3. **Handle 1-D operands by promoting and removing the temporary axis.** `dd.matmul` follows PyTorch's 1-D rules:
   - `(k,) @ (k,)` is a dot product producing a 0-D scalar $c = \sum_i a_i b_i$, whose gradients are $g \cdot b$ and $g \cdot a$.
   - When only `a` is 1-D of shape `(k,)`, forward prepends a size-1 row axis to `(1, k)` and strips axis `-2` from the result. Backward therefore views `a` as `(1, k)`, unsqueezes `grad` at `-2` to restore `(..., 1, n)`, applies the batched matrix rule, and squeezes axis `-2` back off `ga`.
   - When only `b` is 1-D of shape `(k,)`, forward appends a size-1 column axis to `(k, 1)` and strips axis `-1` from the result. Backward views `b` as `(k, 1)`, unsqueezes `grad` at `-1` to restore `(..., m, 1)`, applies the batched matrix rule, and squeezes axis `-1` back off `gb`.

| forward shapes | output shape | `a_mat` / `b_mat` / `g_mat` | `ga` before `sum_to_size` | `gb` before `sum_to_size` |
|---|---|---|---|---|
| `(k,) @ (k,)` | `()` | dot product | `g * b` | `g * a` |
| `(m, k) @ (k, n)` | `(m, n)` | unchanged | `g @ b.mT` | `a.mT @ g` |
| `(k,) @ (..., k, n)` | `(..., n)` | `(1, k)`, `b`, `g.unsqueeze(-2)` | `(g_mat @ b.mT).squeeze(-2)` | `a_mat.mT @ g_mat` |
| `(..., m, k) @ (k,)` | `(..., m)` | `a`, `(k, 1)`, `g.unsqueeze(-1)` | `g_mat @ b_mat.mT` | `(a.mT @ g_mat).squeeze(-1)` |
| `(..., m, k) @ (..., k, n)` | `(B..., m, n)` | unchanged | `g @ b.mT` | `a.mT @ g` |

> [!CHECK Suppose `a` has shape `(2, 1, 3, 4)` and `b` has shape `(5, 4, 6)`, so `out = a @ b` has shape `(2, 5, 3, 6)`. What shape does `g @ b.mT` have, what shape does `g @ b.T` have, and which axes must be summed to recover `a.grad` and `b.grad`?]
> `b.mT` has shape `(5, 6, 4)`, so `g @ b.mT` has shape `(2, 5, 3, 4)`; summing axis `1` with `keepdim=True` reduces it to `a.shape = (2, 1, 3, 4)`. By contrast, `b.T` reverses all axes to `(6, 4, 5)`, whose last two dimensions do not even match `g`'s `(3, 6)`. For `b.grad`, `a.mT @ g` has shape `(2, 5, 4, 6)`, and summing leading axis `0` reduces it to `b.shape = (5, 4, 6)`.

## Specification

Write `MatmulBackward`, `matmul`, and `Tensor.__matmul__`.

```python
class Tensor:
    def __matmul__(self, other): ...

class MatmulBackward(Node):
    def __init__(self, a, b): ...
    def apply(self, grad): ...

def matmul(a, b): ...
```

### Forward function and operator

- **`matmul(a, b)`**:
  - Raises `TypeError` if either `a` or `b` is not a `Tensor`.
  - Computes the product with `dd.matmul(a.data, b.data)`.
  - When `_grad_enabled` is true and at least one of `a.requires_grad` or `b.requires_grad` is true, returns a `Tensor` with `requires_grad=True` and `grad_fn=MatmulBackward(a, b)`.
  - Otherwise returns a non-differentiable `Tensor` (`requires_grad=False`, `grad_fn=None`).
- **`Tensor.__matmul__(self, other)`**: delegates to `matmul(self, other)`.

### Backward node `MatmulBackward`

- **`MatmulBackward(a, b)`**:
  - Records `next_edges=(_make_edge(a), _make_edge(b))` and `input_metadata=(InputMetadata(a.shape, a.dtype, a.device), InputMetadata(b.shape, b.dtype, b.device))`.
  - Saves `(a, b)` with `self.save_for_backward(a, b)` without detaching them.
- **`apply(grad)`**:
  - Retrieves `(a, b)` from `self.saved_tensors`.
  - Computes gradients only for operands whose corresponding edge in `self.next_edges` has a non-`None` `function`, returning `None` in the slot of any non-differentiable operand.
  - Supports all PyTorch `matmul` rank combinations: 1-D with 1-D, 2-D with 2-D, 1-D on either side with 2-D or higher-rank tensors, and N-D batched tensors with broadcast batch axes.
  - Uses differentiable `nabla` operations (`*`, `matmul`, `.mT`, `.unsqueeze`, `.squeeze`, and optionally `sum_to_size`) on `grad`, `a`, and `b` directly so that calling `apply(grad)` with `_grad_enabled = True` preserves differentiability through both `grad` and the saved operands `a` and `b`.

## Example

This is the first lesson of the group, so we trace two complete rank cases step by step.

### Part 1: 2-D matrix product `(2, 3) @ (3, 4)`

Let `a` and `b` be float64 tensors with `requires_grad=True`, and let `g` be the upstream gradient for `out = a @ b`:

```python
a = [[1.0, 2.0, 0.0], [-1.0, 0.0, 3.0]]                       # (2, 3)
b = [[2.0, 0.0, 1.0, -1.0], [1.0, 3.0, 0.0, 2.0], [0.0, 1.0, 2.0, 1.0]]  # (3, 4)
g = [[1.0, 0.0, 2.0, -1.0], [0.0, 1.0, -1.0, 2.0]]            # (2, 4)
```

1. **Forward product.** Computing `a @ b` gives shape `(2, 4)`: `[[4.0, 6.0, 1.0, 3.0], [-2.0, 3.0, 5.0, 4.0]]`.
2. **Gradient for `a`.** Transpose the last two axes of `b` to `b.mT` of shape `(4, 3)` and multiply `g @ b.mT` of shape `(2, 3)`: `a.grad = [[5.0, -1.0, 3.0], [-3.0, 7.0, 1.0]]`.
3. **Gradient for `b`.** Transpose `a` to `a.mT` of shape `(3, 2)` and multiply `a.mT @ g` of shape `(3, 4)`: `b.grad = [[1.0, -1.0, 3.0, -3.0], [2.0, 0.0, 4.0, -2.0], [0.0, 3.0, -3.0, 6.0]]`.

### Part 2: 1-D by 2-D product `(3,) @ (3, 4)`

Let `v = [1.0, -2.0, 3.0]` of shape `(3,)` (`requires_grad=True`), reuse `b` of shape `(3, 4)`, and seed `gv = [2.0, 1.0, 0.0, -1.0]` of shape `(4,)`.

1. **Forward product.** Treating `v` as `(1, 3)` and stripping the row axis gives `out = [0.0, -3.0, 7.0, -2.0]` of shape `(4,)`.
2. **Unsqueeze for matrix backward.** Promote `v` to `v_mat = v.unsqueeze(0)` of shape `(1, 3)` and `gv` to `g_mat = gv.unsqueeze(-2)` of shape `(1, 4)`.
3. **Compute and squeeze back.** `(g_mat @ b.mT).squeeze(-2)` yields `v.grad = [5.0, 3.0, 0.0]` of shape `(3,)`, and `v_mat.mT @ g_mat` yields the outer product `b.grad = [[2.0, 1.0, 0.0, -1.0], [-4.0, -2.0, 0.0, 2.0], [6.0, 3.0, 0.0, -3.0]]` of shape `(3, 4)`.

## Constraints

- Forward outputs and gradients are compared against PyTorch 2.15 in float64 (`rtol=1e-9, atol=1e-9`) and float32 (`rtol=1e-5, atol=1e-6`), and verified with `gradcheck` in float64.
- Calling `MatmulBackward.apply(grad)` with `_grad_enabled = True` must return differentiable `Tensor` outputs (`requires_grad=True`, `grad_fn is not None`) both when `grad.requires_grad` is true and when `grad.requires_grad` is false while saved operands `a` and `b` have `requires_grad=True`.
- No NumPy, PyTorch, JAX, MLX, Autograd, or TensorFlow in your file.

## Why this matters

Every linear projection, attention score matrix `Q @ K.mT`, attention value mixing `P @ V`, and MLP layer in a transformer is a batched `matmul`. Supporting broadcast batch axes and 1-D operands inside a single differentiable `MatmulBackward` lets the rest of the library compose matrix algebra freely without special-casing rank or breaking higher-order derivatives.

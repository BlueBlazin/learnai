## The idea

Matrix multiplication $C = A B$ is bilinear in its two inputs. For 2-D matrices $A \in \mathbb{R}^{m \times k}$ and $B \in \mathbb{R}^{k \times n}$ with upstream gradient $G = \partial L / \partial C \in \mathbb{R}^{m \times n}$, writing out the chain rule component by component gives:

$$\frac{\partial L}{\partial A_{i,p}} = \sum_j \frac{\partial L}{\partial C_{i,j}} B_{p,j} = (G B^\top)_{i,p}, \qquad \frac{\partial L}{\partial B_{p,j}} = \sum_i A_{i,p} \frac{\partial L}{\partial C_{i,j}} = (A^\top G)_{p,j}.$$

Generalizing this 2-D rule to PyTorch's full `matmul` semantics requires three steps:

1. **Dot product (`1-D @ 1-D`).** When both `a` and `b` have shape `(k,)`, `a @ b` is a 0-D scalar $\sum_i a_i b_i$, so `ga = grad * b` and `gb = grad * a`.
2. **Temporarily lifting 1-D operands.** Whenever one operand is 1-D and the other has rank at least 2, forward `matmul` temporarily prepends a row axis to a 1-D `a` (turning `(k,)` into `(1, k)`) or appends a column axis to a 1-D `b` (turning `(k,)` into `(k, 1)`), performs the batched product, and drops that temporary axis from the output. `MatmulBackward.apply` mirrors those exact shape edits on `a`, `b`, and `grad` (`unsqueeze(-2)` when `a.ndim == 1`, `unsqueeze(-1)` when `b.ndim == 1`), applies the batched 2-D rule, and squeezes the temporary axis back out of `ga` or `gb`.
3. **Batched transpose and un-broadcasting.** For batched inputs, `.mT` swaps only the last two axes so every batch dimension stays aligned. Calling `sum_to_size(ga, a.shape)` and `sum_to_size(gb, b.shape)` sums away any batch axes that were broadcast during forward (for example `(2, 1, 3, 4) @ (5, 4, 6)`), matching `Engine._run_topo`'s central un-broadcasting even when `apply` is invoked directly.

Because every operation inside `MatmulBackward.apply` (`*`, `matmul`, `.mT`, `.unsqueeze`, `.squeeze`, `sum_to_size`) is a differentiable `nabla` operation acting on `grad` and the saved `Tensor`s `a` and `b` without detaching them, the backward graph stays differentiable when `_grad_enabled = True` (required later for `create_graph=True` and second derivatives).

## Reference solution (Python)

```python
class MatmulBackward(Node):
    def __init__(self, a, b):
        super().__init__(
            next_edges=(_make_edge(a), _make_edge(b)),
            input_metadata=(
                InputMetadata(a.shape, a.dtype, a.device),
                InputMetadata(b.shape, b.dtype, b.device),
            ),
        )
        self.save_for_backward(a, b)

    def apply(self, grad):
        a, b = self.saved_tensors
        need_a = self.next_edges[0].function is not None
        need_b = self.next_edges[1].function is not None
        ga = gb = None
        if a.ndim == 1 and b.ndim == 1:
            if need_a:
                ga = grad * b
            if need_b:
                gb = grad * a
            return (ga, gb)
        a_mat = a.unsqueeze(0) if a.ndim == 1 else a
        b_mat = b.unsqueeze(-1) if b.ndim == 1 else b
        g_mat = grad
        if a.ndim == 1:
            g_mat = g_mat.unsqueeze(-2)
        if b.ndim == 1:
            g_mat = g_mat.unsqueeze(-1)
        if need_a:
            ga = matmul(g_mat, b_mat.mT)
            if a.ndim == 1:
                ga = ga.squeeze(-2)
            ga = sum_to_size(ga, a.shape)
        if need_b:
            gb = matmul(a_mat.mT, g_mat)
            if b.ndim == 1:
                gb = gb.squeeze(-1)
            gb = sum_to_size(gb, b.shape)
        return (ga, gb)


def matmul(a, b):
    if not isinstance(a, Tensor) or not isinstance(b, Tensor):
        raise TypeError("matmul expects Tensor arguments")
    out_data = dd.matmul(a.data, b.data)
    if _grad_enabled and (a.requires_grad or b.requires_grad):
        return Tensor(out_data, requires_grad=True, grad_fn=MatmulBackward(a, b))
    return Tensor(out_data, requires_grad=False)
```

`Tensor.__matmul__` forwards directly to `matmul(self, other)`.

## Common mistakes

- **Omitting `.mT` on the matrix operands** (`forgets_transpose`): computing `g @ b` or `a @ g` fails immediately on rectangular matrices and silently produces wrong numbers on square matrices.
- **Using `.T` instead of `.mT`** (`uses_full_T_instead_of_mT`): passes every 1-D and 2-D test, then breaks on 3-D and 4-D batched inputs because `.T` reverses all axes rather than swapping only the last two.
- **Skipping the 1-D unsqueeze/squeeze logic** (`skips_1d_unsqueeze`): passes 1-D dot products and 2-D/batched matrix products, then fails on mixed-rank calls like `(k,) @ (k, n)` or `(m, k) @ (k,)`.
- **Unsqueezing or squeezing the wrong axis for 1-D operands** (`wrong_1d_squeeze_axis`): using `-1` instead of `-2` for a 1-D left operand breaks `(k,) @ (k, n)` and `(k,) @ (B, k, n)` while leaving `(m, k) @ (k,)` intact.
- **Swapping operands in the 1-D dot product gradient** (`wrong_1d_dot_grad`): returning `(grad * a, grad * b)` instead of `(grad * b, grad * a)` gives wrong gradients whenever `a != b`.
- **Ignoring non-grad input edges in `apply`** (`ignores_non_grad_edge`): computes and returns a tensor instead of `None` for an operand with `requires_grad=False`, wasting a full matrix multiply and violating the edge contract.
- **Attaching `MatmulBackward` only when both operands require grad** (`requires_both_grads`): using `and` instead of `or` drops gradients whenever a weight matrix multiplies a non-grad input tensor (such as batch data `x @ W`).
- **Computing backward on raw `.data` tensors** (`raw_data_math`) or **detaching saved operands** (`detaches_saved_operands`): produces correct first-order values when `_grad_enabled = False`, but breaks higher-order differentiation when `_grad_enabled = True`.
- **Importing a forbidden library** (`uses_torch`): violates the module constraint against NumPy, PyTorch, and other autodiff libraries.

## Complexity

For broadcast batch size $B$ and matrix dimensions $(m, k) \times (k, n)$, forward `matmul` performs $O(B m k n)$ multiply-adds. Backward computes up to two matrix products of the same order ($G B^\top$ at $O(B m n k)$ and $A^\top G$ at $O(B k m n)$), skipping whichever operand does not require gradients, plus $O(B m k + B k n)$ work if `sum_to_size` reduces broadcast batch axes. `MatmulBackward` saves both input tensors `a` and `b` for backward.

## In the wild

In PyTorch 2.15 (`torch/csrc/autograd/generated/Functions.h`), `torch.matmul` does not always record a single monolithic node on CPU. Instead, its C++ dispatcher decomposes rank combinations into specialized primitives whose generated nodes inherit from `TraceableFunction` and save both operands as `SavedVariable` fields:

- **1-D `@` 1-D** records `DotBackward0` (saving `self_` and `tensor_`).
- **2-D `@` 2-D** records `MmBackward0` (saving `self_` and `mat2_` along with layout, sizes, and strides).
- **2-D `@` 1-D** records `MvBackward0` (saving `self_` and `vec_`).
- **1-D `@` 2-D** records a chain `SqueezeBackward4 -> MmBackward0 -> UnsqueezeBackward0`.
- **3-D and higher-rank batched products** (such as `(2, 1, 3, 4) @ (5, 4, 6)`) expand broadcast batch axes, reshape into 3-D batches, call `bmm`, and view back, recording `UnsafeViewBackward0 -> BmmBackward0 -> ... -> ExpandBackward0` (with `BmmBackward0` saving `self_` and `mat2_`). PyTorch also generates a `MatmulBackward0` struct in `generated/Functions.h` for backends or trace paths that keep `matmul` fused.

- **The same.** Both designs save both forward operands (`a` and `b`) for backward, use last-two-axis transposes in the matrix VJP, lift 1-D operands with unsqueeze/squeeze, and sum gradients across broadcast batch axes.
- **Different.** Nabla records one `MatmulBackward` node for every rank combination (matching PyTorch's fused `MatmulBackward0` structure), whereas PyTorch's CPU eager dispatcher decomposes batched `matmul` into explicit `expand`, `view`, and `bmm` nodes so `bmm` can dispatch directly to a batched BLAS kernel and reuse `ExpandBackward0` for batch un-broadcasting.

## The idea

For $y = x W + b$ with $x \in \mathbb{R}^{B \times D}$, $W \in \mathbb{R}^{D \times H}$, and $b \in \mathbb{R}^{H}$, writing out the scalar sum $y_{b, h} = \sum_d x_{b, d} W_{d, h} + b_h$ makes every partial derivative immediate:

- $\partial y_{b, h} / \partial x_{b, d} = W_{d, h}$, so summing over $h$ gives $dx = \text{dout}\, W^\top$.
- $\partial y_{b, h} / \partial W_{d, h} = x_{b, d}$, so summing over $b$ gives $dW = x^\top \text{dout}$.
- $\partial y_{b, h} / \partial b_h = 1$, so summing over $b$ gives $db = \sum_b \text{dout}_{b, :}$.

Notice that `affine_forward` needs to cache `(x, W)` for `affine_backward`, and does not need to cache `b` because $b$ does not appear in any derivative.

For $h = \tanh(a)$, differentiating $\tanh(a) = \sinh(a)/\cosh(a)$ gives $\operatorname{sech}^2(a) = 1 - \tanh^2(a) = 1 - h^2$. Caching $h$ avoids calling `np.tanh` a second time on the backward pass. Composing `affine` and `tanh` simply reverses the forward order during backward: `dh -> dpre -> (dx, dW, db)`.

## Reference solution (Python)

```python
def affine_forward(x, W, b):
    x_arr = np.asarray(x, dtype=np.float64)
    W_arr = np.asarray(W, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64)
    if x_arr.ndim != 2 or W_arr.ndim != 2 or b_arr.ndim != 1:
        raise ValueError(
            f"expected x (B, D), W (D, H), b (H,); got {x_arr.shape}, {W_arr.shape}, {b_arr.shape}"
        )
    if x_arr.shape[1] != W_arr.shape[0] or W_arr.shape[1] != b_arr.shape[0]:
        raise ValueError(
            f"incompatible shapes: x {x_arr.shape}, W {W_arr.shape}, b {b_arr.shape}"
        )
    out = x_arr @ W_arr + b_arr
    return out, (x_arr, W_arr)


def affine_backward(dout, cache):
    x_arr, W_arr = cache
    dout_arr = np.asarray(dout, dtype=np.float64)
    expected = (x_arr.shape[0], W_arr.shape[1])
    if dout_arr.shape != expected:
        raise ValueError(f"expected dout shape {expected}, got {dout_arr.shape}")
    dx = dout_arr @ W_arr.T
    dW = x_arr.T @ dout_arr
    db = np.sum(dout_arr, axis=0)
    return dx, dW, db


def tanh_forward(x):
    x_arr = np.asarray(x, dtype=np.float64)
    out = np.tanh(x_arr)
    return out, out


def tanh_backward(dout, cache):
    out = cache
    dout_arr = np.asarray(dout, dtype=np.float64)
    if dout_arr.shape != out.shape:
        raise ValueError(f"expected dout shape {out.shape}, got {dout_arr.shape}")
    return dout_arr * (1.0 - out * out)


def affine_tanh_forward(x, W, b):
    pre, aff_cache = affine_forward(x, W, b)
    h, act_cache = tanh_forward(pre)
    return h, (aff_cache, act_cache)


def affine_tanh_backward(dh, cache):
    aff_cache, act_cache = cache
    dpre = tanh_backward(dh, act_cache)
    return affine_backward(dpre, aff_cache)
```

Explicit shape checks guard against NumPy's implicit broadcasting: without `W_arr.shape[1] != b_arr.shape[0]`, a bias of shape `(1,)` would broadcast across `H` columns, and without `dout_arr.shape != out.shape`, a `(1, H)` upstream gradient would broadcast silently in `tanh_backward`.

## Common mistakes

- **Transposing the wrong side for `dW`** (`dW_wrong_transpose`): computing `dout.T @ x` gives shape `(H, D)` instead of `(D, H)`. On square weights it silently returns the transpose of the true gradient.
- **Forgetting `.T` on `W` in `dx`** (`dx_untransposed_W`): computing `dout @ W` crashes on non-square `W` and silently returns the wrong gradient on square `W`.
- **Averaging `db` over the batch** (`db_averaged_not_summed`): using `np.mean(dout, axis=0)` divides the bias gradient by `B`. Any mean-loss scaling is already folded into `dout`.
- **Summing `db` over the wrong axis** (`db_wrong_axis`): summing over axis 1 produces shape `(B,)` instead of `(H,)`, hidden only when `B == H`.
- **Using input `x` instead of output `tanh(x)`** (`tanh_uses_input_not_output`): computing `dout * (1 - x**2)` produces large negative numbers instead of near-zero derivatives when `|x| > 1`.
- **Forgetting to multiply by `dout`** (`tanh_forgets_dout`): returning `1 - out**2` computes the local derivative instead of the vector-Jacobian product.
- **Running backward in forward order** (`affine_tanh_wrong_order`): calling `affine_backward` before `tanh_backward` breaks the chain rule and fails on mismatched shapes or caches.
- **Skipping shape checks** (`missing_shape_check`): allows broadcastable wrong shapes like `b` of shape `(1,)` or `dout` of shape `(1, H)` to pass silently instead of raising `ValueError`.
- **Importing an autograd library** (`uses_autograd`): violates the module's no-autograd rule.

## Complexity

`affine_forward` and `affine_backward` each perform $O(B D H)$ floating-point multiply-adds (one matmul forward, two matmuls backward) and cache $O(B D + D H)$ floats. `tanh_forward` and `tanh_backward` are $O(N)$ elementwise in the number of entries and cache $O(N)$ floats.

## In the wild

In PyTorch 2.15, a 2-D `torch.nn.functional.linear(x, weight, bias)` dispatches to `torch.addmm`, whose autograd node is `AddmmBackward0`, and `torch.tanh` records `TanhBackward0`. Their backward rules are declared in `tools/autograd/derivatives.yaml`, and the elementwise kernel decomposition lives in `torch/_decomp/decompositions.py`.

- **The same.** For `mm(self, mat2)`, `derivatives.yaml` computes `grad.mm(mat2.t())` and `self.t().mm(grad)`, which are identical to `dout @ W.T` and `x.T @ dout`. For `tanh`, PyTorch saves the forward output `result` (visible as `_saved_result` on `TanhBackward0`), not the input `self`, and `tanh_backward(out_grad, y)` computes `out_grad * (1 - y * y)`.
- **Different.** PyTorch stores linear weights transposed as `(H, D)` rather than `(D, H)`, and its `AddmmBackward0` does not sum the bias inside the matrix rule itself: `derivatives.yaml` returns `grad` unreduced for `self` (the bias), and the autograd engine centrally calls `sum_to` to reduce broadcast axes after every node runs. `tanh_backward` also applies `.conj_physical()` for complex tensors.

Centralizing un-broadcasting in the engine keeps `derivatives.yaml` short across hundreds of ops, whereas in manual backprop you write the explicit batch sum `np.sum(dout, axis=0)` inside `affine_backward`.

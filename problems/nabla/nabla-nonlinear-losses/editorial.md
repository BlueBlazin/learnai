## The idea

Five operations complete the core differentiation library needed for neural networks and language models:

1. **Output-parameterized activations (`tanh`, `sigmoid`).** Because $\frac{d}{dx}\tanh(x) = 1 - y^2$ and $\frac{d}{dx}\sigma(x) = y(1 - y)$, saving the forward output `out` avoids recomputing transcendental functions during backward. For `sigmoid`, computing $z = \exp(-|x|)$ and selecting $1 / (1 + z)$ for $x \ge 0$ and $z / (1 + z)$ for $x < 0$ guarantees that `exp` never sees a positive argument, eliminating overflow at `x = -1000.0`.
2. **Stable log-sum-exp (`logsumexp`).** Forward delegates to `dyad`'s shifted `x.data.logsumexp(dim=dim, keepdim=keepdim)`. The partial derivative of $\log \sum_j e^{x_j}$ with respect to $x_i$ is $\frac{e^{x_i}}{\sum_j e^{x_j}} = \exp(x_i - y)$. Because $y \ge x_i$, the exponent $x_i - y \le 0$ never overflows even at `±1000.0`. Both `grad` and `out` must be expanded back to `x.shape` with `_expand_reduced_grad` when `keepdim=False`.
3. **Fused log-softmax (`log_softmax`).** Forward computes $y = x - \mathrm{logsumexp}(x, \text{dim}, \text{keepdim}=\text{True})$. Differentiating gives:
   $$\frac{\partial L}{\partial x_i} = g_i - \sum_k g_k \frac{\partial \,\mathrm{logsumexp}(x)}{\partial x_i} = g_i - e^{y_i} \sum_k g_k.$$
   Unlike composing `log(softmax(x))`, which produces `-inf` and `0 / 0 = nan` when small probabilities underflow to `0.0`, this single node stays exact and finite across arbitrary logit shifts.
4. **Fused cross-entropy (`cross_entropy`).** For `logits` of shape `(*leading, V)` and `int64` `targets` of shape `(*leading)`, flattening to `(N, V)` and `(N,)` computes the mean negative log-probability over all $N$ positions. Combining the derivative of mean NLL with `log_softmax` yields $\frac{\partial L}{\partial z_{i, c}} = \frac{1}{N}(p_{i, c} - \mathbf{1}[c = t_i])$, scaled by the scalar upstream gradient `grad`.

Every `apply` uses differentiable `nabla` operations (`*`, `-`, `/`, `.exp()`, `.sum()`, `log_softmax`, `reshape`, `_expand_reduced_grad`), so enabling `_grad_enabled = True` builds a valid higher-order graph automatically.

## Reference solution (Python)

```python
class TanhBackward(Node):
    def __init__(self, x):
        super().__init__(
            next_edges=(_make_edge(x),),
            input_metadata=(InputMetadata(x.shape, x.dtype, x.device),),
        )

    def apply(self, grad):
        (out,) = self.saved_tensors
        return (grad * (1.0 - out * out),)


class SigmoidBackward(Node):
    def __init__(self, x):
        super().__init__(
            next_edges=(_make_edge(x),),
            input_metadata=(InputMetadata(x.shape, x.dtype, x.device),),
        )

    def apply(self, grad):
        (out,) = self.saved_tensors
        return (grad * out * (1.0 - out),)


class LogSumExpBackward(Node):
    def __init__(self, x, dims, keepdim):
        super().__init__(
            next_edges=(_make_edge(x),),
            input_metadata=(InputMetadata(x.shape, x.dtype, x.device),),
        )
        self.input_shape = x.shape
        self.dims = dims
        self.keepdim = keepdim

    def apply(self, grad):
        x, out = self.saved_tensors
        g_exp = _expand_reduced_grad(grad, self.input_shape, self.dims, self.keepdim)
        out_exp = _expand_reduced_grad(out, self.input_shape, self.dims, self.keepdim)
        return (g_exp * (x - out_exp).exp(),)


class LogSoftmaxBackward(Node):
    def __init__(self, x, dim):
        super().__init__(
            next_edges=(_make_edge(x),),
            input_metadata=(InputMetadata(x.shape, x.dtype, x.device),),
        )
        self.dim = dim

    def apply(self, grad):
        (out,) = self.saved_tensors
        return (grad - out.exp() * grad.sum(dim=self.dim, keepdim=True),)


class CrossEntropyBackward(Node):
    def __init__(self, logits, targets_data):
        super().__init__(
            next_edges=(_make_edge(logits),),
            input_metadata=(InputMetadata(logits.shape, logits.dtype, logits.device),),
        )
        self.targets_data = targets_data
        self.save_for_backward(logits)

    def apply(self, grad):
        (logits,) = self.saved_tensors
        vocab = logits.shape[-1]
        flat_logits = logits.reshape(-1, vocab)
        flat_targets = self.targets_data.reshape(-1)
        n = flat_targets.numel()
        probs = log_softmax(flat_logits, dim=-1).exp()
        one_hot_dd = dd.zeros((n, vocab), dtype=logits.dtype, device=logits.device)
        one_hot_dd.scatter_(1, flat_targets.unsqueeze(1), 1.0)
        one_hot = Tensor(one_hot_dd, requires_grad=False)
        g_flat = (probs - one_hot) * (grad / n)
        return (g_flat.reshape(logits.shape),)
```

```python
def tanh(x):
    out_data = x.data.tanh()
    if _grad_enabled and x.requires_grad:
        node = TanhBackward(x)
        out = Tensor(out_data, requires_grad=True, grad_fn=node)
        node.save_for_backward(out)
        return out
    return Tensor(out_data, requires_grad=False)


def sigmoid(x):
    z = (-x.data.abs()).exp()
    out_data = dd.where(x.data >= 0.0, 1.0 / (1.0 + z), z / (1.0 + z))
    if _grad_enabled and x.requires_grad:
        node = SigmoidBackward(x)
        out = Tensor(out_data, requires_grad=True, grad_fn=node)
        node.save_for_backward(out)
        return out
    return Tensor(out_data, requires_grad=False)


def logsumexp(x, dim, keepdim=False):
    out_data = x.data.logsumexp(dim=dim, keepdim=keepdim)
    if _grad_enabled and x.requires_grad:
        dims = _normalize_reduce_dims(dim, x.ndim)
        node = LogSumExpBackward(x, dims, keepdim)
        out = Tensor(out_data, requires_grad=True, grad_fn=node)
        node.save_for_backward(x, out)
        return out
    return Tensor(out_data, requires_grad=False)


def log_softmax(x, dim=-1):
    norm_dim = _normalize_reduce_dims(dim, x.ndim)[0] if x.ndim else 0
    out_data = x.data - x.data.logsumexp(dim=norm_dim, keepdim=True)
    if _grad_enabled and x.requires_grad:
        node = LogSoftmaxBackward(x, norm_dim)
        out = Tensor(out_data, requires_grad=True, grad_fn=node)
        node.save_for_backward(out)
        return out
    return Tensor(out_data, requires_grad=False)


def cross_entropy(logits, targets):
    if logits.ndim < 1 or logits.shape[-1] == 0:
        raise ValueError(f"logits must have ndim >= 1 and non-empty last axis, got {logits.shape}")
    targets_data = targets.data if isinstance(targets, Tensor) else targets
    if targets_data.dtype is not dd.int64:
        raise ValueError(f"targets must have dtype int64, got {targets_data.dtype}")
    if targets_data.shape != logits.shape[:-1] or targets_data.numel() == 0:
        raise ValueError(
            f"expected non-empty targets of shape {logits.shape[:-1]}, got {targets_data.shape}"
        )
    vocab = logits.shape[-1]
    flat_logits = logits.data.reshape(-1, vocab)
    flat_targets = targets_data.reshape(-1)
    log_probs = flat_logits - flat_logits.logsumexp(dim=1, keepdim=True)
    picked = log_probs.gather(1, flat_targets.unsqueeze(1))
    loss_data = -picked.mean()
    if _grad_enabled and logits.requires_grad:
        return Tensor(
            loss_data, requires_grad=True, grad_fn=CrossEntropyBackward(logits, targets_data)
        )
    return Tensor(loss_data, requires_grad=False)
```

## Common mistakes

- **Using $1 - x^2$ instead of $1 - y^2$ in `TanhBackward`** (`tanh_uses_x_instead_of_y`): confuses the input $x$ with the output $y = \tanh(x)$, giving negative derivatives for $|x| > 1$.
- **Computing `sigmoid` as `exp(x) / (1 + exp(x))`** (`sigmoid_pos_branch_overflow`): overflows `exp(1000.0)` to `inf`, producing `inf / inf = nan` on large positive inputs.
- **Composing `log_softmax` via `softmax` probabilities** (`log_softmax_naive_composed`): underflows small probabilities to `0.0` on sharp logits (`[1000.0, 0.0, 0.0]`), yielding `-inf` in forward and `nan` in backward.
- **Using $1 - y^2$ in `SigmoidBackward`** (`sigmoid_uses_tanh_deriv`): applies the `tanh` derivative instead of $y(1 - y)$.
- **Skipping `_expand_reduced_grad` in `LogSumExpBackward`** (`logsumexp_forgets_expand`): works only when `keepdim=True` or on 1-D tensors and fails to align axes when `keepdim=False` on multi-dimensional tensors.
- **Dropping the `- exp(y) * sum(g)` term in `LogSoftmaxBackward`** (`log_softmax_drops_second_term`): passes through `grad` without subtracting the normalization coupling across classes.
- **Forgetting `/ N` in `CrossEntropyBackward`** (`cross_entropy_forgets_mean_div`): returns the sum-reduction gradient instead of the mean-reduction gradient whenever $N > 1$.
- **Ignoring the upstream `grad` in `CrossEntropyBackward`** (`cross_entropy_ignores_upstream_grad`): hardcodes `1.0 / N` and fails whenever `loss` is scaled (for example `(loss * 2.5).backward()` or `loss.backward(seed)`).
- **Doing raw `.data` math in `TanhBackward` or `CrossEntropyBackward`** (`tanh_raw_data_math`, `cross_entropy_raw_data_math`): breaks differentiability when `apply` runs under `_grad_enabled = True`.
- **Importing a forbidden library** (`uses_torch`): violates the module constraint against NumPy, PyTorch, and other autodiff libraries.

## Complexity

Every forward and backward pass here is $O(M)$ time and $O(M)$ memory where $M$ is the number of elements in the input tensor (`x` or `logits`). `TanhBackward`, `SigmoidBackward`, and `LogSoftmaxBackward` each save one tensor (`out`), `LogSumExpBackward` saves two (`x` and `out`), and `CrossEntropyBackward` saves `logits` plus the integer target tensor.

## In the wild

In PyTorch 2.15, `torch/csrc/autograd/generated/Functions.h` defines the exact counterparts of all five nodes:

- **`TanhBackward0` and `SigmoidBackward0`** each store a single `SavedVariable result_` (the forward output, freed in `release_variables()`) and call `at::tanh_backward(grad_output, output)` (`ATen/ops/tanh_backward.h`) and `at::sigmoid_backward(grad_output, output)` (`ATen/ops/sigmoid_backward.h`).
- **`LogsumexpBackward0`** stores `dim`, `keepdim`, and both `SavedVariable self_` and `SavedVariable result_`, delegating to `logsumexp_backward` in `torch/csrc/autograd/FunctionsManual.h`.
- **`LogSoftmaxBackward0`** stores `dim`, `self_scalar_type`, and `SavedVariable result_`, calling `at::_log_softmax_backward_data(grad_output, output, dim, input_dtype)` (`ATen/ops/_log_softmax_backward_data.h`).
- **`F.cross_entropy`** (`torch/nn/functional.py`) is **not** a single fused backward node in standard PyTorch eager mode: at runtime in PyTorch 2.15.0, `F.cross_entropy(x, tgt).grad_fn` is `NllLossBackward0` (calling `at::nll_loss_backward`, `ATen/ops/nll_loss_backward.h`) chained directly to `LogSoftmaxBackward0`.
- **The same.** Every activation and log-space node saves the forward `result_` (not the input, except `LogsumexpBackward0` which needs both `self_` and `result_`), keeping backward formulas in log/output space so extreme logits stay finite.
- **Different.** PyTorch composes `NllLossBackward0` -> `LogSoftmaxBackward0` so `ignore_index`, class `weight`, and `label_smoothing` live in one shared NLL kernel, whereas `nabla` fuses the unweighted mean cross-entropy directly into `CrossEntropyBackward` to expose the clean `(probs - one_hot) / N` identity.

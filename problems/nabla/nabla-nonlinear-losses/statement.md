After this lesson your autodiff engine differentiates nonlinear activations (`tanh`, `sigmoid`) and numerically stable log-space reductions and losses (`logsumexp`, `log_softmax`, `softmax`, `cross_entropy`) across arbitrary leading dimensions and extreme logit magnitudes. This opens the final group of `nabla`: nonlinearities, custom functions, and the recurrent language model milestone.

## What is already in your file

Your file already defines `Node` (with `save_for_backward` and `saved_tensors`), `InputMetadata`, `_make_edge`, `_grad_enabled`, `Tensor` (with `exp`, `sum`, `reshape`, and elementwise arithmetic), `_normalize_reduce_dims`, `_expand_reduced_grad`, `gradcheck`, and `dyad`'s `Tensor.tanh`, `Tensor.logsumexp`, `Tensor.gather`, `Tensor.scatter_`, `dd.where`, and `dd.zeros`.

This lesson also provides five forwarding helpers already complete in your file: `Tensor.tanh`, `Tensor.sigmoid`, `Tensor.logsumexp`, `Tensor.log_softmax`, and module-level `softmax(x, dim=-1)` (defined as `log_softmax(x, dim=dim).exp()`).

Search the file for `# ---- nabla-nonlinear-losses ----`: all ten stubs sit together in one place near the end of the file (`TanhBackward` through `cross_entropy`).

## Mental model

Two design principles govern every operation in this lesson: **save the output when the derivative uses it**, and **fuse log-space operations so intermediate exponentials never overflow or underflow**.

1. **Activations (`tanh` and `sigmoid`).** Both derivatives are simple polynomials of the forward output $y$, not the input $x$:
   $$\frac{d}{dx}\tanh(x) = 1 - y^2, \qquad \frac{d}{dx}\sigma(x) = y(1 - y).$$
   Saving $y$ instead of $x$ avoids recomputing the activation in backward. In forward, `exp(x) / (1 + exp(x))` overflows to `inf / inf = nan` for large positive $x$ (`1000.0`), while `1 / (1 + exp(-x))` overflows the intermediate `exp(-x)` for large negative $x$ (`-1000.0`). Splitting on the sign of $x$ using $z = e^{-|x|} \in (0, 1]$ gives the exact same value with no positive exponent anywhere:
   $$\sigma(x) = \begin{cases} \frac{1}{1 + e^{-x}} & x \ge 0, \\ \frac{e^{x}}{1 + e^{x}} & x < 0. \end{cases}$$

2. **Why fused log-space backward beats composing `log(softmax(x))`.** Consider logits $x = [1000, 0, 0]$. In float64, `softmax(x)` rounds to `[1.0, 0.0, 0.0]`: the small probabilities underflow to zero, so `log(softmax(x))` yields `[0.0, -inf, -inf]` and differentiating `log` divides by `0.0`, producing `nan`. Computing $y = x - \mathrm{logsumexp}(x)$ directly stays finite (`[0.0, -1000.0, -1000.0]`) and gives an exact single-node VJP whose only exponential is $e^y = \mathrm{softmax}(x) \in [0, 1]$.

| forward op | saved | backward VJP (in differentiable `nabla` ops) |
|---|---|---|
| $y = \tanh(x)$ | `out` | $g \cdot (1 - y^2)$ |
| $y = \sigma(x)$ | `out` | $g \cdot y \cdot (1 - y)$ |
| $y = \mathrm{logsumexp}(x, \text{dim})$ | `x, out` | $g_{\text{exp}} \cdot \exp(x - y_{\text{exp}})$ |
| $y = \mathrm{log\_softmax}(x, \text{dim})$ | `out` | $g - \exp(y) \cdot \sum_{\text{dim}} g$ |
| $L = \mathrm{cross\_entropy}(\text{logits}, \text{targets})$ | `logits` | $(\mathrm{softmax}(\text{logits}) - \mathrm{one\_hot}(\text{targets})) \cdot \frac{g}{N}$ |

Here $g_{\text{exp}}$ and $y_{\text{exp}}$ restore any reduced axes via `_expand_reduced_grad`, and $N$ is the total number of target positions (`prod(leading)`).

> [!CHECK Suppose `x = [1000.0, 999.0, 1001.0]` and we compute `y = log_softmax(x, dim=0)`. With upstream gradient `g = [0.0, 0.0, -1.0]`, what is the sum of the three entries of `dx = g - exp(y) * sum(g)`?]
> `0.0`. Because $\sum_j \exp(y_j) = 1$, $\sum_j \text{dx}_j = \sum_j g_j - (\sum_j \exp(y_j)) (\sum_k g_k) = 0$. Shifting every logit by a constant $c$ does not change `log_softmax`, so its gradient is always orthogonal to the all-ones vector.

## Specification

Write `TanhBackward`, `SigmoidBackward`, `LogSumExpBackward`, `LogSoftmaxBackward`, `CrossEntropyBackward`, `tanh`, `sigmoid`, `logsumexp`, `log_softmax`, and `cross_entropy`.

```python
class TanhBackward(Node):
    def __init__(self, x): ...
    def apply(self, grad): ...

class SigmoidBackward(Node):
    def __init__(self, x): ...
    def apply(self, grad): ...

class LogSumExpBackward(Node):
    def __init__(self, x, dims, keepdim): ...
    def apply(self, grad): ...

class LogSoftmaxBackward(Node):
    def __init__(self, x, dim): ...
    def apply(self, grad): ...

class CrossEntropyBackward(Node):
    def __init__(self, logits, targets_data): ...
    def apply(self, grad): ...

def tanh(x): ...
def sigmoid(x): ...
def logsumexp(x, dim, keepdim=False): ...
def log_softmax(x, dim=-1): ...
def cross_entropy(logits, targets): ...
```

### Forward functions

When `_grad_enabled` is false or the floating input (`x` or `logits`) has `requires_grad=False`, return a non-differentiable `Tensor(out_data, requires_grad=False)` with `grad_fn=None`. Otherwise attach the matching backward node, save the tensors listed below via `save_for_backward`, and return `Tensor(out_data, requires_grad=True, grad_fn=node)`.

- **`tanh(x)`**: computes `x.data.tanh()`. Attaches `TanhBackward(x)` and saves `out`.
- **`sigmoid(x)`**: computes $\sigma(x)$ elementwise without overflowing for large positive or negative inputs (including `±1000.0` in float64). Attaches `SigmoidBackward(x)` and saves `out`.
- **`logsumexp(x, dim, keepdim=False)`**: computes `x.data.logsumexp(dim=dim, keepdim=keepdim)` where `dim` may be a positive or negative int or a tuple of ints. Normalizes `dims = _normalize_reduce_dims(dim, x.ndim)`, attaches `LogSumExpBackward(x, dims, keepdim)`, and saves `(x, out)`.
- **`log_softmax(x, dim=-1)`**: normalizes `norm_dim = _normalize_reduce_dims(dim, x.ndim)[0] if x.ndim else 0` and computes `x.data - x.data.logsumexp(dim=norm_dim, keepdim=True)`. Attaches `LogSoftmaxBackward(x, norm_dim)` and saves `out`.
- **`cross_entropy(logits, targets)`**: computes the mean negative log-likelihood over arbitrary leading dimensions: `logits` has shape `(*leading, V)` with `logits.ndim >= 1` and `V > 0`; `targets` is a `nabla.Tensor` or `dd.Tensor` of dtype `dd.int64`, shape `(*leading)`, and `numel() > 0`. Raises `ValueError` if any of these conditions fail. Flattens `logits` to `(N, V)` and `targets` to `(N,)`, computes `log_probs = flat_logits - flat_logits.logsumexp(dim=1, keepdim=True)`, gathers target log-probabilities, and returns the 0-d mean `-picked.mean()`. Attaches `CrossEntropyBackward(logits, targets_data)`.

### Backward nodes

All five nodes record `next_edges=(_make_edge(inp),)` and `input_metadata=(InputMetadata(inp.shape, inp.dtype, inp.device),)` and write `apply(grad)` exclusively with differentiable `nabla` operations so calling `apply` with `_grad_enabled = True` preserves higher-order differentiability.

- **`TanhBackward.apply(grad)`**: unpacks `(out,) = self.saved_tensors` and returns `(grad * (1.0 - out * out),)`.
- **`SigmoidBackward.apply(grad)`**: unpacks `(out,) = self.saved_tensors` and returns `(grad * out * (1.0 - out),)`.
- **`LogSumExpBackward.apply(grad)`**: unpacks `x, out = self.saved_tensors`, expands both `grad` and `out` to `self.input_shape` with `_expand_reduced_grad`, and returns `(g_exp * (x - out_exp).exp(),)`.
- **`LogSoftmaxBackward.apply(grad)`**: unpacks `(out,) = self.saved_tensors` and returns `(grad - out.exp() * grad.sum(dim=self.dim, keepdim=True),)`.
- **`CrossEntropyBackward.apply(grad)`**: unpacks `(logits,) = self.saved_tensors`, flattens `logits` to `(N, V)`, computes `probs = log_softmax(flat_logits, dim=-1).exp()`, constructs a non-differentiable one-hot `Tensor` of shape `(N, V)` on `logits.dtype` and `logits.device` from `self.targets_data`, scales `(probs - one_hot) * (grad / N)` using the upstream `grad` tensor, and returns `(g_flat.reshape(logits.shape),)`.

## Example

Every number below is computed in float64.

1. **Activations on `x = [-1.0, 0.0, 2.0]` (unit seed):**
   - Step 1 (`tanh`): forward `[-0.761594, 0.0, 0.964028]`; backward $1 - y^2$ gives `[0.419974, 1.0, 0.070651]`.
   - Step 2 (`sigmoid`): forward `[0.268941, 0.5, 0.880797]`; backward $y(1 - y)$ gives `[0.196612, 0.25, 0.104994]`.
   - Step 3 (extreme `sigmoid` on `[-1000.0, 0.0, 1000.0]`): forward `[0.0, 0.5, 1.0]`, backward `[0.0, 0.25, 0.0]` with zero overflow.
2. **Extreme logits `L = [[1000.0, 999.0, 1001.0], [-1000.0, -999.0, -1001.0]]`:**
   - Step 1 (`logsumexp(L, dim=1)`): forward `[1001.407606, -998.592394]`. With seed `[1.0, 2.0]`, `_expand_reduced_grad` restores shape `(2, 3)` and gives `[[0.244728, 0.090031, 0.665241], [0.489457, 1.330482, 0.180061]]`.
   - Step 2 (`log_softmax(L[:1], dim=1)`): forward `[[-1.407606, -2.407606, -0.407606]]`. With seed `[[0.0, 0.0, -1.0]]`, `sum(g) = -1.0`, so `g - exp(y) * (-1.0)` gives `[[0.244728, 0.090031, -0.334759]]`.
   - Step 3 (`cross_entropy(L, [2, 1])` with upstream seed `2.0`): forward loss `0.407606`; dividing by $N = 2$ and multiplying by `grad = 2.0` cancels to factor `1.0`, giving `[[0.244728, 0.090031, -0.334759], [0.244728, -0.334759, 0.090031]]`.

## Constraints

- Forward outputs and gradients are compared against PyTorch 2.15 in float64 (`rtol=1e-9, atol=1e-9`) and float32 (`rtol=1e-5, atol=1e-6`), and verified with `gradcheck` in float64.
- `sigmoid`, `logsumexp`, `log_softmax`, and `cross_entropy` must remain finite and accurate at extreme inputs (`±1000.0` in float64).
- Calling `apply` on all five backward nodes with `_grad_enabled = True` and a differentiable `grad` must return a differentiable `Tensor` (`requires_grad=True`, `grad_fn is not None`).
- No NumPy, PyTorch, JAX, MLX, Autograd, or TensorFlow in your file.

## Why this matters

Every language model and classifier ends in a cross-entropy loss over large vocabularies and stacks nonlinear activations across layers. Fusing `log_softmax` and `cross_entropy` into single stable backward nodes prevents floating-point overflow on sharp logits, avoids dividing by underflowed probabilities, and keeps the backward graph small and clean enough to differentiate a second time.

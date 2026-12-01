After this lesson your library can verify any differentiable operation numerically in float64 using central finite differences, catching wrong signs, missing factors, dropped branches, and corrupted Jacobian entries without relying on an external autodiff library. This is the first lesson of the gradcheck and arithmetic group; every later lesson uses your `gradcheck` to verify new backward nodes.

## What is already in your file

Your file already defines `Edge`, `InputMetadata`, `Node`, `AccumulateGrad`, `_make_edge`, `topo_sort`, `Engine` (`backward`, `_run_chain`, `_run_topo`), `Tensor` (`__init__`, `is_leaf`, `__add__`, `__mul__`, `backward`, and metadata forwarders such as `shape`, `dtype`, `device`, `numel`, `item`, `tolist`), `AddBackward`, `MulBackward`, and the factories (`tensor`, `zeros`, `ones`, `zeros_like`, `ones_like`). `dyad` is imported as `dd` (`dd.float64`, `dd.tensor`, `dd.zeros`).

Search the file for `# ---- nabla-gradcheck ----`: both stubs (`numerical_grad` and `gradcheck`) sit together there.

## Mental model

Hand-derived backward nodes fail silently: a dropped factor of 2, a flipped sign, or a swapped input still runs and produces finite numbers. Finite differences build an independent numerical oracle from the forward pass alone.

For a scalar-valued function $f$ and an input tensor $x$ with flat element index $k$, the **central difference** approximation to the partial derivative with respect to $x_k$ perturbs $x_k$ by $+\varepsilon$ and $-\varepsilon$ along unit vector $e_k$:

$$
\frac{\partial f}{\partial x_k} \approx \frac{f(x + \varepsilon e_k) - f(x - \varepsilon e_k)}{2 \varepsilon} .
$$

Two numerical details make this check sharp:

1. **Double precision (`dd.float64`).** In float32 ($\varepsilon_{\text{mach}} \approx 1.2 \times 10^{-7}$), subtracting two nearly equal values loses digits so fast that finite differences cannot get below roughly $10^{-4}$ relative error. In float64 ($\varepsilon_{\text{mach}} \approx 2.2 \times 10^{-16}$) at $\varepsilon = 10^{-6}$, both truncation error $O(\varepsilon^2)$ and rounding error $O(\varepsilon_{\text{mach}} / \varepsilon)$ sit near $10^{-10}$, leaving orders of magnitude of margin for `atol=1e-5, rtol=1e-3`.
2. **Checking the full Jacobian for non-scalar outputs.** A function returning a tensor of $m$ elements (or a tuple of tensors) defines $m$ scalar outputs $y_0, \dots, y_{m-1}$. Simply checking `y.sum()` would let equal-and-opposite errors on two output elements cancel out. Instead, `gradcheck` sweeps every floating-point output element $j \in \{0, \dots, m - 1\}$: analytically it seeds `backward()` with the unit basis tensor $e_j$ (a `1.0` at flat index $j$ and `0.0` elsewhere), and numerically it calls `numerical_grad` on the scalar projection returning flat element $j$. Every pass runs on fresh cloned leaf copies so caller tensors and any pre-existing `.grad` values are never mutated or mixed across passes.

> [!CHECK Why does `gradcheck` require `dd.float64` inputs instead of `dd.float32`, and why does it use central differences `(f(x + eps) - f(x - eps)) / (2 * eps)` instead of one-sided `(f(x + eps) - f(x)) / eps`?]
> Float32 has only about 7 decimal digits of precision, so subtracting `f(x + eps)` and `f(x - eps)` at `eps = 1e-6` suffers catastrophic cancellation and caps relative accuracy near `1e-4`. Central differences cancel the linear $O(\varepsilon)$ second-derivative error term of one-sided differences, leaving $O(\varepsilon^2) \approx 10^{-12}$ truncation error in float64.

## Specification

Write `numerical_grad` and `gradcheck`.

### `numerical_grad`

```python
def numerical_grad(func, inputs, eps=1e-6): ...
```

- Raises `ValueError` if `eps <= 0`.
- `inputs` is either a single `Tensor` or a tuple/list of arguments (which may mix `Tensor`s with `requires_grad=True`, `Tensor`s with `requires_grad=False`, and non-`Tensor` values such as Python floats). Normalize a single `Tensor` to a 1-tuple.
- Returns a `tuple` of the same length as the normalized inputs, with one entry per input:
  - If an input is not a `Tensor` or has `requires_grad=False`, its entry is `None`.
  - If a differentiated input has `dtype is not dd.float64`, raises `ValueError`.
  - Otherwise perturbs each element of that input in row-major flat order by `+eps` and `-eps` on fresh copies (never mutating caller tensors or `.grad`), calling `func` with the perturbed copy wrapped as a non-grad `Tensor` (`requires_grad=False`) on the input's device and shape.
  - Both `func` outputs must have `numel() == 1` (a single-element tensor, such as a 0-D scalar or shape `(1,)`). Otherwise raises `ValueError`.
  - Stores `(f_plus.item() - f_minus.item()) / (2.0 * eps)` at each flat position and returns a `dd.Tensor` of `inp.shape`, `dd.float64`, and `inp.device`.

### `gradcheck`

```python
def gradcheck(func, inputs, eps=1e-6, atol=1e-5, rtol=1e-3, raise_exception=True): ...
```

- `inputs` is a single `Tensor` or a tuple/list of arguments, normalized to a tuple as in `numerical_grad`. Caller tensors' `.data` and `.grad` attributes must never be modified, and any pre-existing `.grad` on a caller tensor must not affect the result.
- Calls `func` once on non-grad cloned copies of any `Tensor` inputs to inspect the output structure. `func` may return a single `Tensor` or a tuple/list of outputs. Any output that is not a floating-point `Tensor` is skipped.
- For every floating-point output tensor (with $m = \text{numel}$ elements) and every flat index `elem_idx` from `0` to `m - 1`:
  - **Analytical gradient.** Builds fresh leaf clones of the inputs (preserving each `Tensor`'s `requires_grad` with `.grad = None`), calls `func(*fresh)`, and selects the matching output tensor `target`:
    - If `not target.requires_grad`, every differentiated input gets a zero `dd.Tensor` of its shape (`dd.float64`). This catches broken operations that omit `grad_fn` when the output actually depends on a differentiated input, while accepting genuinely constant outputs.
    - Otherwise calls `target.backward()` when `m == 1`, or `target.backward(seed)` where `seed` is a non-grad float64 `Tensor` of `target.shape` with `1.0` at flat index `elem_idx` and `0.0` elsewhere. Reads `t.grad.data` for each differentiated input (or a zero `dd.Tensor` of `t.shape` if `t.grad is None`, covering unused inputs).
  - **Numerical gradient.** Calls `numerical_grad` with `eps` on the scalar projection returning flat element `elem_idx` of that output. (This also enforces `eps > 0` and `dd.float64` on every differentiated input.)
  - **Comparison.** For every differentiated input and every flat element, checks that $|a - n|$ is not `NaN` and satisfies $|a - n| \le \text{atol} + \text{rtol} \cdot |n|$, where $a$ is the analytical gradient and $n$ is the numerical gradient.
  - On the first failure, raises `AssertionError` (naming the input index, flat position, output index, analytical value, and numerical value) when `raise_exception=True`, or returns `False` when `raise_exception=False`.
- Returns `True` when every checked element passes (including when no input requires gradients).

## Example

### 1. Scalar `numerical_grad`

Take $f(a, b) = a^2 b + b$ at scalar leaves `a = 2.0`, `b = 3.0` (both `dd.float64`, `requires_grad=True`) with `eps = 1e-6`:

1. **Perturb `a`:** $f(2.0 + 10^{-6}, 3.0) = 15.000012000003002$ and $f(2.0 - 10^{-6}, 3.0) = 14.999988000003$. Their central difference is $12.000000000789157$ (exact $\partial f / \partial a = 2ab = 12.0$).
2. **Perturb `b`:** the central difference is $5.000000001587068$ (exact $\partial f / \partial b = a^2 + 1 = 5.0$).
3. **Result:** returns the 2-tuple of 0-D float64 `dd.Tensor`s `(12.000000000789, 5.000000001587)`.

### 2. Vector `gradcheck`

Take $g(x, y) = x \cdot y + x^2$ at `x = [2.0, -1.0]`, `y = [0.5, 3.0]` (`out = [5.0, -2.0]`, $m = 2$):

1. **Element `0` (seed `[1.0, 0.0]`):** fresh leaves run `out.backward([1.0, 0.0])`, giving analytical gradients `([4.5, 0.0], [2.0, 0.0])`. Numerical gradients of `out[0]` are `([4.500000000185, 0.0], [2.000000000280, 0.0])`. Max error is $2.8 \times 10^{-10}$, well within `atol + rtol * |n|`.
2. **Element `1` (seed `[0.0, 1.0]`):** fresh leaves run `out.backward([0.0, 1.0])`, giving analytical `([0.0, 1.0], [0.0, -1.0])` against numerical `([0.0, 0.999999999696], [0.0, -1.000000000140])`. Max error is $3.0 \times 10^{-10}$.
3. **Result:** all entries pass and caller tensors are untouched, so `gradcheck` returns `True`.

## Constraints

- Numerical gradients are checked in `dd.float64` (`rtol=1e-7, atol=1e-7` at `eps=1e-6`, and `rtol=1e-5, atol=1e-5` at `eps=1e-3` to separate central from one-sided differences).
- Caller input `.data` and pre-existing `.grad` values must remain unchanged after both `numerical_grad` and `gradcheck`.
- No NumPy, PyTorch, JAX, MLX, Autograd, or TensorFlow in your file.

## Why this matters

Every autograd engine from PyTorch to JAX validates custom backward kernels against finite differences before merging them: `torch.autograd.gradcheck` is the first line of defense in PyTorch's operator test suite. Building your own checker now turns every remaining lesson in `nabla` into a self-verifying build where you can test your backward formulas directly against numerical truth.

After this lesson your library can check any hand-derived gradient against finite differences: `numeric_grad` estimates the gradient of a scalar function by central differences, `rel_error` measures the worst-case relative discrepancy, and `check_grad` compares an analytical gradient against the numerical estimate. This is the first lesson of the checking and layers group and the smallest of the module, because here you also meet the file.

## How the course works

The file in the editor is your whole `backprop` library, and each lesson adds a few functions to it. The next lesson opens on the file that is accepted here, with empty stubs for its new pieces, and every submit also reruns the cases of earlier lessons. The module's primer has the map.

## What is already in your file

The starter holds the module docstring and three stubs under the comment line `# ---- gradient-checker ----`.

The starter does not import `numpy`. Add `import numpy as np` yourself.

## Mental model

For a scalar function $f: \mathbb{R}^{d_1 \times \cdots \times d_k} \to \mathbb{R}$, the partial derivative with respect to entry $x_{\text{idx}}$ measures how fast $f(x)$ changes when you nudge that single entry while holding all other entries fixed. Let $e_{\text{idx}}$ be the array with `1` at multi-index `idx` and `0` everywhere else. Expanding $f(x \pm h e_{\text{idx}})$ around $x$ by Taylor's theorem gives:

$$
f(x + h e_{\text{idx}}) = f(x) + h \frac{\partial f}{\partial x_{\text{idx}}} + \frac{h^2}{2} \frac{\partial^2 f}{\partial x_{\text{idx}}^2} + \frac{h^3}{6} \frac{\partial^3 f}{\partial x_{\text{idx}}^3} + O(h^4)
$$

$$
f(x - h e_{\text{idx}}) = f(x) - h \frac{\partial f}{\partial x_{\text{idx}}} + \frac{h^2}{2} \frac{\partial^2 f}{\partial x_{\text{idx}}^2} - \frac{h^3}{6} \frac{\partial^3 f}{\partial x_{\text{idx}}^3} + O(h^4)
$$

A **one-sided difference** $(f(x + h e_{\text{idx}}) - f(x)) / h$ keeps the second-derivative term, leaving $O(h)$ truncation error. Subtracting the two expansions cancels the even terms completely, giving the **central difference**:

$$
\frac{f(x + h e_{\text{idx}}) - f(x - h e_{\text{idx}})}{2h} = \frac{\partial f}{\partial x_{\text{idx}}} + \frac{h^2}{6} \frac{\partial^3 f}{\partial x_{\text{idx}}^3} + O(h^4) .
$$

Its truncation error is $O(h^2)$.

![The central secant is parallel to the tangent on a parabola, while the one-sided secant tilts steeper.](assets/central-vs-forward.svg)

Shrinking $h$ reduces truncation error, until subtraction $f(x + h e_{\text{idx}}) - f(x - h e_{\text{idx}})$ loses significant digits to floating-point cancellation. That rounding error grows like $\varepsilon_{\text{mach}} / h$, where $\varepsilon_{\text{mach}}$ is machine epsilon ($2.2 \times 10^{-16}$ in float64, $1.2 \times 10^{-7}$ in float32). On $f(x) = \sum x_i^3$ at `x = [1.0, -2.0, 0.5]`, central-difference relative error varies with $h$ as follows:

| dtype | $h = 10^{-1}$ | $h = 10^{-2}$ | $h = 10^{-4}$ | $h = 10^{-5}$ | $h = 10^{-7}$ |
|---|---|---|---|---|---|
| `float64` | `8.3e-4` | `8.3e-6` | `8.3e-10` | `1.8e-11` | `5.3e-10` |
| `float32` | `8.3e-4` | `9.7e-6` | `4.3e-4` | `1.4e-3` | `4.0e-1` |

In float32, cancellation ruins precision before truncation becomes small. In float64 at $h = 10^{-5}$, central differences reach $10^{-11}$ relative error, leaving five orders of magnitude of margin below a $10^{-6}$ check threshold.

To compare an analytical array $a$ against a numerical array $n$ of the same shape, `rel_error` takes the global $L_\infty$ (max-abs) relative error:

$$
\operatorname{rel\_error}(a, n, \varepsilon) = \frac{\max_i |a_i - n_i|}{\max\left(\max_i |a_i|,\; \max_i |n_i|,\; \varepsilon\right)} .
$$

Using the global maximum in the denominator instead of dividing element by element avoids blowing up when one true entry is `0` next to large entries. Including $\varepsilon > 0$ avoids `0 / 0` when both arrays are all zeros.

> [!CHECK For $f(x) = x^3$ at $x = 1$ with step $h = 10^{-5}$, what is the truncation error of the one-sided difference $(f(x + h) - f(x)) / h$ versus the central difference $(f(x + h) - f(x - h)) / (2h)$?]
> The exact derivative is $3x^2 = 3$. Expanding $(1 + h)^3 - 1 = 3h + 3h^2 + h^3$, the one-sided difference gives $3 + 3h + h^2 \approx 3 + 3 \times 10^{-5}$, an error of $3 \times 10^{-5}$ that fails a $10^{-6}$ tolerance. The central difference gives $((1 + h)^3 - (1 - h)^3) / (2h) = 3 + h^2 = 3 + 10^{-10}$, five orders of magnitude closer.

## Specification

Write the bodies of the three stubs in the starter. The signatures are fixed.

```python
def numeric_grad(f, x, h=1e-5): ...
def rel_error(analytic, numeric, eps=1e-8): ...
def check_grad(f, x, analytic_grad, h=1e-5, tol=1e-6, eps=1e-8): ...
```

### `numeric_grad(f, x, h=1e-5)`

- `f` is a callable mapping a float64 `np.ndarray` of shape `x.shape` to a real scalar.
- `x` is any array-like input (including 0-d scalars, 1-d/2-d/3-d arrays, integer arrays, or empty arrays such as shape `(0, 3)`). Convert `x` to a float64 array without mutating the caller's array.
- `h` is the positive step size. Raise `ValueError` when `h <= 0`.
- Return a float64 `np.ndarray` of shape `x.shape` whose entry at every multi-index `idx` is $(f(x + h e_{\text{idx}}) - f(x - h e_{\text{idx}})) / (2h)$. On an empty array, return an empty float64 array of the same shape without calling `f`.

### `rel_error(analytic, numeric, eps=1e-8)`

- Convert `analytic` and `numeric` to float64 arrays.
- Raise `ValueError` if their shapes differ or if `eps <= 0`.
- If the arrays have zero elements (`size == 0`), return `0.0` (a Python `float`).
- Otherwise return the Python `float` $\max |a - n| / \max(\max |a|, \max |n|, \varepsilon)$. If either array contains `NaN`, the result is `NaN`.

### `check_grad(f, x, analytic_grad, h=1e-5, tol=1e-6, eps=1e-8)`

- Compute `numeric = numeric_grad(f, x, h=h)` and `error = rel_error(analytic_grad, numeric, eps=eps)`.
- Return `(passed, error)` where `passed` is `bool(error <= tol)` and `error` is the Python `float` from `rel_error`. If `error` is `NaN`, `passed` is `False`.
- Raise `ValueError` on invalid `h`, invalid `eps`, or mismatched shapes between `analytic_grad` and `x`.

## Example

Compute the gradient of $f(z) = \sum_i z_i^3$ at `x = np.array([1.0, -2.0, 0.5])` with `h = 1e-5`:

1. **Perturb coordinate 0.** Evaluate $f([1 + 10^{-5}, -2, 0.5])$ and $f([1 - 10^{-5}, -2, 0.5])$. Their difference is $(1 + h)^3 - (1 - h)^3 = 6h + 2h^3$, so dividing by $2h$ yields $3 + h^2 = 3.0000000001$.
2. **Repeat for every index.** Coordinates 1 and 2 yield `12.0000000001` and `0.7500000001`, giving `numeric = [3.0, 12.0, 0.75]` to ten digits. The caller's `x` remains `[1.0, -2.0, 0.5]`.
3. **Measure relative error on the exact derivative.** For `analytic = 3 * x**2 = [3.0, 12.0, 0.75]`, the maximum absolute difference is `2.12e-10` and the scale is $\max(12.0, 12.0, 10^{-8}) = 12.0$. Thus `rel_error` returns `1.765e-11`, and `check_grad` returns `(True, 1.765e-11)`.
4. **Reject a planted bug.** Replacing `3 * x**2` with `2 * x**2 = [2.0, 8.0, 0.5]` gives maximum difference `4.0` over scale `12.0`, so `rel_error` is `0.3333` and `check_grad` returns `(False, 0.3333)`.

## Constraints

- All numerical results are computed in `numpy.float64`.
- `numeric_grad` outputs are checked against analytical derivatives and `torch.autograd` to `rtol = 1e-8`, `atol = 1e-9`; `rel_error` outputs to `rtol = 1e-10`, `atol = 1e-12`.
- Test inputs have at most a few dozen elements, so iterating over every index with `np.ndindex` finishes in milliseconds.
- Do not import or reference any autodiff library (`torch`, `jax`, `mlx`, `autograd`, `tensorflow`).

## Why this matters

Hand-derived backward passes fail in quiet ways: a missing transpose, a sum replaced by a mean, or a dropped residual branch still produces finite arrays of plausible magnitude. Running `check_grad` on a tiny float64 input exposes almost every such bug immediately, long before you run a training loop. Every layer you build in this module will be verified by this checker.

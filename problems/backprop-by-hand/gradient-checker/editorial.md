## The idea

Central finite differences approximate every partial derivative by nudging one coordinate up and down by $h$:

$$
\frac{f(x + h e_{\text{idx}}) - f(x - h e_{\text{idx}})}{2h} = \frac{\partial f}{\partial x_{\text{idx}}} + O(h^2) .
$$

Because the quadratic Taylor terms at $+h$ and $-h$ have the same sign, subtracting them cancels the $O(h)$ error that plagues the one-sided difference $(f(x + h e_{\text{idx}}) - f(x)) / h$. Running in `float64` at $h = 10^{-5}$ keeps truncation error around $10^{-10}$ while keeping floating-point cancellation error around $\varepsilon_{\text{mach}} / h \approx 10^{-11}$, giving roughly ten accurate digits.

`rel_error` summarizes the discrepancy between an analytical gradient $a$ and numerical gradient $n$ using the global $L_\infty$ relative error:

$$
\frac{\max_i |a_i - n_i|}{\max(\max_i |a_i|,\; \max_i |n_i|,\; \varepsilon)} .
$$

Taking the max over the whole array catches a single corrupted entry (which an average or L2 norm would dilute), while putting the global max in the denominator prevents a zero-valued coordinate from magnifying $10^{-12}$ rounding noise.

## Reference solution (Python)

```python
def numeric_grad(f, x, h=1e-5):
    if h <= 0:
        raise ValueError(f"h must be positive, got {h}")
    x_arr = np.array(x, dtype=np.float64, copy=True)
    grad = np.zeros_like(x_arr, dtype=np.float64)
    for idx in np.ndindex(x_arr.shape):
        orig = x_arr[idx]
        x_arr[idx] = orig + h
        f_plus = float(f(x_arr.copy()))
        x_arr[idx] = orig - h
        f_minus = float(f(x_arr.copy()))
        x_arr[idx] = orig
        grad[idx] = (f_plus - f_minus) / (2.0 * h)
    return grad


def rel_error(analytic, numeric, eps=1e-8):
    if eps <= 0:
        raise ValueError(f"eps must be positive, got {eps}")
    a = np.asarray(analytic, dtype=np.float64)
    n = np.asarray(numeric, dtype=np.float64)
    if a.shape != n.shape:
        raise ValueError(f"shape mismatch: analytic {a.shape} vs numeric {n.shape}")
    if a.size == 0:
        return 0.0
    max_diff = float(np.max(np.abs(a - n)))
    scale = max(float(np.max(np.abs(a))), float(np.max(np.abs(n))), float(eps))
    return max_diff / scale


def check_grad(f, x, analytic_grad, h=1e-5, tol=1e-6, eps=1e-8):
    numeric = numeric_grad(f, x, h=h)
    error = rel_error(analytic_grad, numeric, eps=eps)
    return bool(error <= tol), error
```

Copying `x` into `x_arr` with `dtype=np.float64` protects the caller's array and handles integer inputs cleanly. Restoring `x_arr[idx] = orig` after each coordinate avoids cumulative floating-point drift (as opposed to `x_arr[idx] += h`, `-= 2*h`, `+= h`). Passing `x_arr.copy()` into `f` ensures that even a function storing a reference to its input sees the exact perturbed array.

## Common mistakes

- **One-sided difference** (`one_sided_diff`): computing `(f(x + h) - f(x)) / h` leaves $O(h)$ truncation error. On $f(x) = \sum x_i^3$ at $h = 10^{-5}$, the relative error jumps from $1.8 \times 10^{-11}$ to $5.0 \times 10^{-6}$, failing tight tolerances.
- **Dividing by `h` instead of `2 * h`** (`missing_factor_two`): doubles every numerical derivative because the two evaluation points are $2h$ apart.
- **Mutating the caller's array** (`mutates_input`): using `np.asarray` or perturbing `x` directly corrupts the caller's input (and crashes or truncates on integer arrays).
- **Omitting `eps` in the denominator** (`ignores_eps_on_zero`): produces `0.0 / 0.0 = NaN` when both arrays are all zeros.
- **Using L2 norm instead of L-infinity norm** (`l2_norm_rel_error`): divides by $\sqrt{N}$-scaled norms, changing the reported error on multi-element arrays and diluting single-entry bugs.
- **Asymmetric denominator** (`asymmetric_denominator`): dividing only by `max(|analytic|, eps)` returns huge errors when `analytic` is zero and `numeric` is nonzero, instead of `1.0`.
- **Skipping validation on `h <= 0`** (`missing_h_validation`): produces division by zero or sign-flipped derivatives instead of raising `ValueError`.
- **Importing an autograd library** (`uses_autograd`): violates the module's no-autograd rule.

## Complexity

If `x` has $N$ elements and one call to `f` costs $C$, `numeric_grad` makes $2N$ calls to `f` and takes $O(N \cdot C)$ time and $O(N)$ memory. `rel_error` is $O(N)$ time and memory. Finite differences are far too slow for training large networks, which is why reverse-mode backpropagation exists; they are ideal for checking small test inputs.

## In the wild

PyTorch's gradient checker lives in `torch/autograd/gradcheck.py`, centered on `gradcheck(func, inputs, *, eps=1e-06, atol=1e-05, rtol=0.001, ...)` and `_compute_numerical_gradient`.

- **The same.** `_compute_numerical_gradient` uses the exact same central-difference formula `(b - a) / (2 * norm_v)` after perturbing the input by `-v` and `+v` and restoring the original values. `_check_inputs` warns whenever a differentiable input is not `torch.float64` (or `torch.complex128`) for the exact cancellation reason shown above.
- **Different.** Your checker takes a scalar function `f` and compares a single global $L_\infty$ relative error against `tol`. PyTorch's `gradcheck` handles general vector-valued functions by forming full numerical and analytical Jacobians (or, with `fast_mode=True`, random directional projections via `_make_vectors`), compares them elementwise with `torch.allclose(analytical, numerical, rtol, atol)`, and runs the analytical backward pass twice to detect non-reentrant or nondeterministic ops.

Because PyTorch checks arbitrary custom `autograd.Function` ops that may return multi-element tensors or complex numbers, Jacobian projection and elementwise `allclose` generalize the same central-difference core you wrote here.

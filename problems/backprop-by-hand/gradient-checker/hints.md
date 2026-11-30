To perturb an array of arbitrary rank (including 0-d scalars and 3-d tensors) without writing nested loops per rank, iterate over every multi-index with `np.ndindex(x_arr.shape)`. For a 0-d array, `np.ndindex(())` yields the single index `()`, and `x_arr[()]` reads and writes the scalar.

---

Make a float64 copy of `x` (`np.array(x, dtype=np.float64, copy=True)`) so you never mutate the caller's array and so integer inputs accept floating-point perturbations `orig + h`. Save `orig = x_arr[idx]` before nudging up by `h` and down by `h`, then restore `x_arr[idx] = orig` before moving to the next index.

---

In `rel_error`, validate `eps <= 0` and shape equality first, then handle `a.size == 0` by returning `0.0` before calling `np.max` (since `np.max` raises on empty arrays). Compute `max_diff = float(np.max(np.abs(a - n)))` and `scale = max(float(np.max(np.abs(a))), float(np.max(np.abs(n))), float(eps))`, then return `max_diff / scale`.

---

`check_grad` simply composes the first two functions: call `numeric_grad(f, x, h=h)` and `rel_error(analytic_grad, numeric, eps=eps)`, then return `(bool(error <= tol), error)`. Notice that in IEEE floating point, `NaN <= tol` evaluates to `False`, so any `NaN` in `analytic_grad` automatically fails the check.

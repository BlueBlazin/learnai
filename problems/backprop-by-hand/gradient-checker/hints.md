Subtracting the Taylor expansions at $+h$ and $-h$ cancels the even-order terms, dropping truncation error from $O(h)$ to $O(h^2)$. Because the two evaluation points sit $2h$ apart, remember to divide the difference by $2h$ rather than $h$, and validate that $h > 0$ up front.

---

Make a fresh float64 copy of `x` before perturbing so you never mutate the caller's input and so integer, float32, scalar, or Python list inputs all hold floating-point nudges cleanly. Walk every multi-index of the array's shape—including the single empty-tuple index of a 0-d scalar—and restore each entry's exact original value after evaluating both $+h$ and $-h$.

---

In `rel_error`, validate `eps > 0` and matching shapes first, then return `0.0` immediately for zero-element arrays (since taking a maximum over an empty array fails). Divide the largest absolute difference across all elements by the maximum of both arrays' largest absolute magnitudes and `eps`; including both arrays keeps the denominator symmetric when one array is all zeros, and letting IEEE arithmetic propagate `NaN` ensures a single corrupted entry is never ignored.

---

`check_grad` composes the first two functions directly: estimate the numerical gradient with `h`, compute the relative error with `eps`, and test whether the error is less than or equal to `tol`. In IEEE floating point, any `NaN` comparison evaluates to `False`, so `NaN` gradients fail the check automatically.

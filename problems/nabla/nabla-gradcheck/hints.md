Start with `numerical_grad`: normalize a single `Tensor` input into a 1-tuple, skip any entry that is not a `Tensor` or has `requires_grad=False` (returning `None` for that slot), and verify `eps > 0` and `dd.float64` before perturbing anything. Why does cloning and flattening the input data into a fresh flat list let you handle arbitrary shapes and non-contiguous views without mutating caller tensors?

---

To compute each central-difference entry in `numerical_grad`, create two fresh copies of the flat values with element `k` shifted by `+eps` and `-eps`, reshape each back to the input's shape inside a new `Tensor(..., requires_grad=False)`, evaluate `func` on both argument lists, verify both outputs have `numel() == 1`, and divide `(f_plus.item() - f_minus.item())` by `2.0 * eps`.

---

For `gradcheck` on multi-element outputs or tuples of outputs, think of each floating-point output element `elem_idx` as its own scalar function. Run one probe call on non-grad clones to find all floating-point output tensors and their element counts. For each `(out_idx, elem_idx)`, run `func` on fresh cloned leaves so `.grad` starts as `None` and caller tensors stay untouched, seed `backward` with a unit basis tensor (`1.0` at flat position `elem_idx`, `0.0` elsewhere, or no argument when `numel() == 1`), and compare against `numerical_grad` on a tiny wrapper that extracts flat element `elem_idx` as a scalar `Tensor`.

---

Double-check four edge cases in `gradcheck`: an output with `requires_grad=False` should produce zero analytical gradients for every differentiated input (rather than skipping the check, which would miss a dropped `grad_fn`), an unused input leaves `t.grad` as `None` and maps to zeros of `t.shape`, a `NaN` difference must always count as a failure (`math.isnan(diff)`), and the failure path must raise `AssertionError` when `raise_exception=True` or return `False` otherwise.

In `unary`, `binary`, and `where`, follow the same gather-compute-scatter pattern as `copy`: return early when any axis of `dst` has size 0, gather each input view using `_view_positions`, run the vectorized NumPy op, and scatter into the destination buffer at `_view_positions(dst)`. Gathering every input before writing automatically protects in-place and overlapping-view updates.

---

Suppress NumPy runtime warnings inside `_np_unary` and `_np_binary` using `np.errstate` so division by zero, `log(0.0)`, `sqrt(-1.0)`, float32 overflow in `exp`, and `int64` wraparound run silently. For `maximum` and `minimum`, choose `np.maximum` and `np.minimum` rather than `np.fmax` and `np.fmin` so `NaN` propagates from either operand as in PyTorch.

---

For `pow` on `int64` inputs, clamp negative exponents up to `0` before calling `np.power` so NumPy never raises on negative integer powers. Separately compute the negative-exponent result (`1` for base `1`, `1` for even exponents and `-1` for odd exponents when the base is `-1`, and `0` for all other bases), then select between the two branches based on whether the exponent is negative and ensure the output remains `np.int64`.

---

Double-check all 9 unary op names (`neg`, `abs`, `exp`, `log`, `sqrt`, `tanh`, `logical_not`, `bitwise_not`, `isnan`) and all 19 binary op names (`add`, `sub`, `mul`, `div`, `pow`, `maximum`, `minimum`, `eq`, `ne`, `lt`, `le`, `gt`, `ge`, `logical_and`, `logical_or`, `logical_xor`, `bitwise_and`, `bitwise_or`, `bitwise_xor`), and make sure both helpers raise `ValueError` for any unrecognized `op`.

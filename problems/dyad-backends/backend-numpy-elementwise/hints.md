In `unary`, `binary`, and `where`, follow the same gather-compute-scatter pattern as `copy`: return early when `0 in dst.shape`, gather each input array using `view.buffer[_view_positions(view)]`, run the vectorized NumPy op, and assign into `dst.buffer[_view_positions(dst)]`. Gathering all inputs before assigning into `dst.buffer` automatically protects in-place and overlapping-view writes.

---

Wrap the body of `_np_unary` and `_np_binary` in `with np.errstate(all="ignore"):` so NumPy does not emit runtime warnings on `0.0 / 0.0`, `log(0.0)`, `sqrt(-1.0)`, `exp(100.0)` in float32, or `int64` wraparound. For `maximum` and `minimum`, use `np.maximum` and `np.minimum` rather than `np.fmax` and `np.fmin` so `NaN` propagates from either operand as in PyTorch.

---

For `pow` when `x.dtype == np.int64`, clamp the exponent passed to `np.power` with `np.maximum(y, 0)` so NumPy never sees a negative integer exponent. Separately compute the negative-exponent branch (`1` where `x == 1`, `1` for even `y` and `-1` for odd `y` where `x == -1`, and `0` everywhere else), then combine the two branches with `np.where(y < 0, neg_pow, pos_pow)` cast to `np.int64`.

---

Double-check all 9 unary op names (`neg`, `abs`, `exp`, `log`, `sqrt`, `tanh`, `logical_not`, `bitwise_not`, `isnan`) and all 19 binary op names (`add`, `sub`, `mul`, `div`, `pow`, `maximum`, `minimum`, `eq`, `ne`, `lt`, `le`, `gt`, `ge`, `logical_and`, `logical_or`, `logical_xor`, `bitwise_and`, `bitwise_or`, `bitwise_xor`), and make sure both helpers raise `ValueError` for any unrecognized `op`.

## The idea

Because `dyad`'s front end broadcasts all elementwise operands to a common `shape` (with stride 0 on broadcast axes) and promotes dtypes before dispatching to the device, every elementwise kernel reduces to the same three-line pattern:

1. Return immediately if `0 in dst.shape`.
2. Gather each operand's elements into a flat 1-D NumPy array via `view.buffer[_view_positions(view)]`.
3. Evaluate the vectorized NumPy function and scatter the result into `dst.buffer[_view_positions(dst)]`.

Factoring the operation dispatch into `_np_unary(op, x)` and `_np_binary(op, x, y)` decouples the math from memory addressing: any array shape (flat 1-D here, or N-D strided views in `FastNumpyDevice` later) works through the exact same helpers.

## Reference solution (Python)

```python
def _np_unary(op, x):
    with np.errstate(all="ignore"):
        if op == "neg":
            return -x
        if op == "abs":
            return np.abs(x)
        if op == "exp":
            return np.exp(x)
        if op == "log":
            return np.log(x)
        if op == "sqrt":
            return np.sqrt(x)
        if op == "tanh":
            return np.tanh(x)
        if op == "logical_not":
            return np.logical_not(x)
        if op == "bitwise_not":
            return np.bitwise_not(x)
        if op == "isnan":
            return np.isnan(x)
    raise ValueError(f"unknown unary op: {op!r}")


def _np_binary(op, x, y):
    with np.errstate(all="ignore"):
        if op == "add":
            return x + y
        if op == "sub":
            return x - y
        if op == "mul":
            return x * y
        if op == "div":
            return np.divide(x, y)
        if op == "pow":
            if x.dtype == np.int64:
                pos_pow = np.power(x, np.maximum(y, 0))
                neg_pow = np.where(
                    x == 1,
                    1,
                    np.where(x == -1, np.where((y & 1) == 0, 1, -1), 0),
                )
                return np.where(y < 0, neg_pow, pos_pow).astype(np.int64)
            return np.power(x, y)
        if op == "maximum":
            return np.maximum(x, y)
        if op == "minimum":
            return np.minimum(x, y)
        if op == "eq":
            return x == y
        if op == "ne":
            return x != y
        if op == "lt":
            return x < y
        if op == "le":
            return x <= y
        if op == "gt":
            return x > y
        if op == "ge":
            return x >= y
        if op == "logical_and":
            return np.logical_and(x, y)
        if op == "logical_or":
            return np.logical_or(x, y)
        if op == "logical_xor":
            return np.logical_xor(x, y)
        if op == "bitwise_and":
            return np.bitwise_and(x, y)
        if op == "bitwise_or":
            return np.bitwise_or(x, y)
        if op == "bitwise_xor":
            return np.bitwise_xor(x, y)
    raise ValueError(f"unknown binary op: {op!r}")


class NumpyDevice(dd.Device):
    def unary(self, op, dst, src):
        if 0 in dst.shape:
            return
        vals = src.buffer[_view_positions(src)]
        dst.buffer[_view_positions(dst)] = _np_unary(op, vals)

    def binary(self, op, dst, a, b):
        if 0 in dst.shape:
            return
        x = a.buffer[_view_positions(a)]
        y = b.buffer[_view_positions(b)]
        dst.buffer[_view_positions(dst)] = _np_binary(op, x, y)

    def where(self, dst, condition, a, b):
        if 0 in dst.shape:
            return
        c = condition.buffer[_view_positions(condition)]
        x = a.buffer[_view_positions(a)]
        y = b.buffer[_view_positions(b)]
        dst.buffer[_view_positions(dst)] = np.where(c, x, y)
```

## Common mistakes

- **Calling `np.power(x, y)` directly on `int64`** (`int64_pow_uses_raw_np_power`): NumPy 2 raises `ValueError` on negative integer exponents instead of keeping `int64` with PyTorch's rules.
- **Wrong sign on `(-1) ** odd_negative`** (`int64_pow_neg_one_wrong_parity`): returning `0` or `1` when `x == -1` and `y < 0` is odd disagrees with PyTorch's `pow` kernel.
- **Using `np.fmax` or `np.fmin`** (`maximum_uses_fmax`, `minimum_uses_fmin`): ignores `NaN` instead of propagating `NaN` from either operand.
- **Swapping operands in `binary`** (`binary_swaps_operands`): breaks non-commutative ops (`sub`, `div`, `pow`, `lt`, `le`, `gt`, `ge`).
- **Swapping branches in `where`** (`where_swaps_branches`): picks `b` where `condition` is `True` and `a` where it is `False`.
- **Assuming contiguous slices in `unary`** (`unary_ignores_strides`): reads the wrong elements on transposed, stepped, or offset views.
- **Writing element-by-element in `binary` without gathering first** (`binary_clobbers_inplace_alias`): corrupts unread inputs when `dst` shares a buffer with `a` or `b` under different strides (such as adding a matrix and its transpose in place).
- **Returning `None` on an unknown op name** (`unknown_op_returns_none`): violates the `ValueError` contract of `_np_unary` and `_np_binary`.
- **Importing a forbidden library** (`uses_torch`): violates the backend constraint.

## Complexity

For a tensor with $N$ elements, each kernel runs in $O(N)$ time and $O(N)$ temporary memory (one flat index array and one flat value array per operand).

## In the wild

PyTorch 2.15 dispatches CPU elementwise kernels through `TensorIterator` (`aten/src/ATen/TensorIterator.cpp`) into per-op vectorized loops under `aten/src/ATen/native/cpu/BinaryOpsKernel.cpp`, `UnaryOpsKernel.cpp`, and `PowKernel.cpp`. In `PowKernel.cpp`, integer `pow_tensor_tensor_kernel` (calling `powi` in `aten/src/ATen/native/Pow.h`) explicitly handles negative exponents identically to our `int64` branch (`1` for base `1`, parity-dependent `+/-1` for base `-1`, and `0` otherwise).

**The same.** Both `dyad` + `NumpyDevice` and PyTorch separate view-layout iteration from per-op arithmetic functors, propagate `NaN` in `maximum`/`minimum`, wrap `int64` arithmetic modulo $2^{64}$, and define negative-exponent `int64` `pow` without upcasting to float.

**Different.** PyTorch's `cpu_kernel_vec` iterates directly over strided pointers in SIMD chunks (`Vectorized<scalar_t>`) without allocating temporary flat index or gather arrays, and `TensorIteratorBase::compute_mem_overlaps` checks memory overlap up front to materialize a temporary only when needed (while `TensorIteratorBase::compute_types` resolves devices and dtype promotion).

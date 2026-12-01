After this lesson every elementwise operation in `dyad` runs vectorized on `"numpy"`: arithmetic (`+`, `-`, `*`, `/`, `**`), transcendental math (`exp`, `log`, `sqrt`, `tanh`), `neg`, `abs`, `isnan`, all six comparisons, `maximum`, `minimum`, logical and bitwise operators, in-place updates (`add_`, `mul_`), and `dd.where`. This is the second lesson of the NumPy backend group.

## What is already in your file

Your file already holds `_NP_DTYPE`, `_DD_DTYPE`, `_view_positions(view)`, and `NumpyDevice` with its seven memory, `fill`, and `copy` methods, registered under `"numpy"`.

Search the file for `# ---- backend-numpy-elementwise ----`: your stubs sit in two places (`_np_unary` and `_np_binary` at module level, and `unary`, `binary`, and `where` inside `NumpyDevice`).

## Mental model

By the time `dyad`'s front end invokes `unary`, `binary`, or `where`, it has already checked devices, promoted dtypes, allocated `dst`, and broadcast every operand to one shared `shape` using stride 0. Your device kernel never computes broadcast shapes or casts mismatched inputs: it only gathers flat operand vectors using `_view_positions`, evaluates the NumPy vectorized operation, and scatters the result into the destination buffer positions produced by `_view_positions`.

Because all inputs are gathered into flat NumPy arrays before any write hits `dst.buffer`, in-place aliasing (such as `dst is a`, `a.add_(a)`, or overlapping views over one buffer) is safe automatically.

Three subtle NumPy vs. PyTorch edge cases require explicit care inside `_np_unary` and `_np_binary`:

1. **Negative `int64` exponents.** NumPy raises `ValueError` when raising signed 64-bit integers to negative integer exponents. PyTorch keeps the `int64` dtype: for any negative exponent, base `1` gives `1`, base `-1` gives `1` for even exponents and `-1` for odd exponents, and every other base (including `0`) gives `0`. For non-negative exponents, `np.power` wraps modulo $2^{64}$ identically to PyTorch.
2. **NaN propagation in `maximum` and `minimum`.** PyTorch propagates `NaN` when either operand is `NaN`, matching `np.maximum` and `np.minimum` (and differing from `np.fmax` and `np.fmin`, which ignore `NaN`).
3. **IEEE edge values without warnings.** Floating-point `0.0 / 0.0`, `1.0 / 0.0`, `log(0.0)`, `log(-1.0)`, `sqrt(-1.0)`, and float32 `exp(100.0)` must produce `nan`, `inf`, or `-inf` cleanly (and `int64` arithmetic such as negating $-2^{63}$ or adding `1` to $2^{63} - 1$ wraps modulo $2^{64}$) with NumPy runtime warnings suppressed via `np.errstate`.

> [!CHECK What happens if you call `np.power` directly on `int64` bases `[2, -1, 1]` and exponents `[-3, -3, -3]` in NumPy, and what exact `int64` result must `_np_binary("pow", x, y)` return instead?]
> NumPy raises `ValueError: Integers to negative integer powers are not allowed.` Instead, `_np_binary("pow", x, y)` must return `int64` values `[0, -1, 1]`: `2 ** -3` truncates to `0`, `(-1) ** -3` is `-1` because `-3` is odd, and `1 ** -3` is `1`.

## Specification

Implement `_np_unary`, `_np_binary`, and the three elementwise kernels on `NumpyDevice`. Keep the exact helper names `_np_unary` and `_np_binary`: later lessons in this chain reuse them directly.

### `_np_unary(op, x)`

- **Input:** `op` (a string key of `dd.UNARY_FUNCTIONS`) and `x` (a NumPy `ndarray`).
- **Operations (all 9):**
  - `neg`, `abs`, `exp`, `log`, `sqrt`, `tanh`, `logical_not`, `bitwise_not`, `isnan`.
- **Output:** a NumPy `ndarray` of the same shape as `x`, with `x.dtype` for arithmetic/bitwise ops and `np.bool_` for `logical_not` and `isnan`.
- **Edge cases & errors:**
  - Suppress NumPy runtime warnings (via `np.errstate`) so IEEE `inf`/`nan` results and `int64` wraparound (negation and absolute value of $-2^{63}$ both stay $-2^{63}$) produce PyTorch's values without warnings.
  - Raise `ValueError` if `op` is not one of the 9 supported names.

### `_np_binary(op, x, y)`

- **Input:** `op` (a string key of `dd.BINARY_FUNCTIONS`) and `x, y` (same-dtype NumPy `ndarray`s).
- **Operations (all 19):**
  - Arithmetic: `add`, `sub`, `mul`, `div`, `pow`, `maximum`, `minimum`.
  - Comparisons (return `np.bool_`): `eq`, `ne`, `lt`, `le`, `gt`, `ge`.
  - Logical (for `bool`, return `np.bool_`): `logical_and`, `logical_or`, `logical_xor`.
  - Bitwise (for `int64`, return `np.int64`): `bitwise_and`, `bitwise_or`, `bitwise_xor`.
- **Edge cases & errors:**
  - Suppress NumPy runtime warnings via `np.errstate`.
  - For `pow` on `int64`: clamp negative exponents to `0` before raising with `np.power`, and replace negative-exponent entries with `1` for base `1`, `1` (even exponent) or `-1` (odd exponent) for base `-1`, and `0` for every other base, keeping dtype `np.int64`.
  - `maximum` and `minimum` propagate `NaN` from either operand.
  - Raise `ValueError` if `op` is not one of the 19 supported names.

### `NumpyDevice` elementwise kernels

Each kernel returns `None` and writes into `dst.buffer`.

- `unary(self, op, dst, src)`:
  - Return immediately if any dimension of `dst` has size 0.
  - Gather `src` at `_view_positions(src)`, evaluate `_np_unary`, and write the result to the destination positions from `_view_positions(dst)`.
- `binary(self, op, dst, a, b)`:
  - Return immediately if any dimension of `dst` has size 0.
  - Gather both `a` and `b` via `_view_positions`, evaluate `_np_binary`, and write the result to the destination positions from `_view_positions(dst)`. Must be safe when `dst` shares a buffer with `a` or `b` (including in-place aliasing or transposed overlap).
- `where(self, dst, condition, a, b)`:
  - Return immediately if any dimension of `dst` has size 0.
  - Gather `condition`, `a`, and `b` via `_view_positions`, select `a` where `condition` is true and `b` elsewhere, and write the result to the destination positions from `_view_positions(dst)`. Must be safe when `dst` shares a buffer with `a` or `b`.

## Example

1. **Broadcast addition via stride 0.** Given `a = dd.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], device="numpy")` and `b = dd.tensor([10.0, 20.0, 30.0], device="numpy")`:
   - `dyad` broadcasts `b` to shape `(2, 3)` with strides `(0, 1)`.
   - `_view_positions(a)` is `[0, 1, 2, 3, 4, 5]`; `_view_positions(b)` is `[0, 1, 2, 0, 1, 2]`.
   - Gathering yields `[1, 2, 3, 4, 5, 6]` and `[10, 20, 30, 10, 20, 30]`; `_np_binary("add", x, y)` writes `[11, 22, 33, 14, 25, 36]`, giving `[[11.0, 22.0, 33.0], [14.0, 25.0, 36.0]]`.
2. **Integer power edge cases.** For `ia = [2, 1, -1, -1, 0, 5]` and `ib = [3, -5, -3, -4, -1, -2]` in `int64`:
   - `ia ** ib` produces `[8, 1, -1, 1, 0, 0]`, matching PyTorch 2.15 element for element.

## Constraints

- Keep the names and signatures `_np_unary(op, x)` and `_np_binary(op, x, y)` intact for later lessons.
- All 9 unary ops, 19 binary ops, and `where` must match both `dyad`'s `"python"` device and PyTorch 2.15 across all supported dtypes, non-contiguous/broadcast/0-D/empty views, in-place aliasing, and IEEE `NaN`/`inf`/`-0.0` edge cases.
- No PyTorch, JAX, MLX, or TensorFlow in your file.

## Why this matters

Separating pure array math (`_np_unary`, `_np_binary`) from view addressing (`_view_positions`) mirrors how real tensor libraries organize kernels: PyTorch's `TensorIterator` owns stride traversal and aliasing rules once, while per-operation functors implement only the elementwise math. In a later lesson, `FastNumpyDevice` will swap out `_view_positions` for contiguous slices and zero-copy views while calling your exact same `_np_unary` and `_np_binary` helpers untouched.

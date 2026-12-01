After this lesson your `"numpy"` backend skips position-array allocation and fancy indexing whenever operands are contiguous, coalesced, or non-overlapping strided views, making elementwise ops, copies, reductions, and `matmul` several times faster than plain `NumpyDevice` while keeping exact parity on every layout. This lesson completes the NumPy half of the backend chain.

## What is already in your file

Your file already holds `_NP_DTYPE`, `_DD_DTYPE`, `_view_positions`, `_np_unary`, `_np_binary`, `_REDUCE_UFUNCS`, and the complete `NumpyDevice` class (kept intact both as the fallback superclass via `super()` and as the speed baseline). This lesson adds two given definitions:

- `_is_non_overlapping_view(shape, strides)`: returns `True` when distinct index tuples inside `shape` map to distinct buffer cells (`False` for stride-0 axes of size greater than 1 or overlapping `unfold` windows).
- `fast_numpy_device = dd.register_device(FastNumpyDevice())`: upgrades the registered `"numpy"` device to `FastNumpyDevice`.

Search the file for `# ---- backend-fast-paths ----`: your stubs sit in one block holding three module-level helpers (`is_contiguous`, `coalesce_axes`, `as_numpy_view`) and `FastNumpyDevice` with seven kernels (`fill`, `copy`, `unary`, `binary`, `where`, `reduce`, `matmul`).

## Mental model

Plain `NumpyDevice` builds an `intp` index array via `_view_positions` for every operand and gathers or scatters through fancy indexing (`buf[pos]`). On a `(256, 256)` addition, allocating three 65,536-element index arrays moves far more memory than the addition itself, and `ufunc.at` in `reduce` runs an unbuffered scalar C loop instead of NumPy's SIMD tree reduction.

`FastNumpyDevice` replaces that indirect path with three tiers:

1. **Contiguous 1-D slices (`is_contiguous`).** Walking axes right to left while skipping size-1 axes, a view is contiguous when each axis stride equals the product of all sizes to its right (empty and 0-D views are contiguous). When every operand is contiguous, each operand is simply `buf[offset : offset + n]`.
2. **Multi-operand axis coalescing (`coalesce_axes`) and zero-copy views (`as_numpy_view`).** Drop size-1 axes, then scan adjacent pairs `(d, d + 1)` right to left and merge them whenever `st[d] == shape[d + 1] * st[d + 1]` holds in **every** operand. Wrapping each coalesced view with `np.lib.stride_tricks.as_strided` using byte strides (`s * buf.dtype.itemsize`) over `buf[offset:]` hands NumPy a zero-copy strided array directly.
3. **Overlap and aliasing guards.** Zero-copy writes are only safe when distinct indices of `dst` hit distinct cells:
   - In `fill`, collapse stride-0 axes of `dst` to size 1 before coalescing so each target cell is written once.
   - In `copy`, `unary`, `binary`, `where`, and `matmul`, fall back to `super()` when the destination fails `_is_non_overlapping_view`.
   - In `copy` and `reduce`, snapshot the source array (`.copy()`) whenever `dst.buffer is src.buffer`.
   - In `reduce`, split coalesced axes into reduced (`dst_c.strides[d] == 0 and dst_c.shape[d] > 1`) and kept axes; fall back to `super().reduce` if kept axes overlap, otherwise fold via `ufunc.reduce` and combine with existing `dst` values via `ufunc(dst_arr, folded)`.

![Coalescing axes across two operands: contiguous strides collapse to 1-D while a broadcast operand stops merging at the stride break.](assets/axis-coalescing.svg)

> [!CHECK Suppose `a` has `shape=(2, 3, 4)` and `strides=(12, 4, 1)` while `b` has `shape=(2, 3, 4)` and `strides=(0, 0, 1)`. What shape and strides does `coalesce_axes((a, b))` return, and why?]
> It returns shape `(6, 4)` with `a.strides == (4, 1)` and `b.strides == (0, 1)`. Scanning right to left, at `d = 1` the check `st[1] == 4 * st[2]` holds for `a` (`4 == 4 * 1`) but fails for `b` (`0 != 4 * 1`), stopping the merge at axis 2. At `d = 0`, `12 == 3 * 4` and `0 == 3 * 0` hold in both operands, merging axes 0 and 1 into size 6.

## Specification

Implement `is_contiguous`, `coalesce_axes`, `as_numpy_view`, and `FastNumpyDevice`.

### `is_contiguous(view)`

- Return `True` if `0 in view.shape` or `view.shape == ()`.
- Otherwise walk `(size, stride)` right to left from `expected = 1`, skipping `size == 1`, returning `False` on any `stride != expected`, and multiplying `expected *= size`.

### `coalesce_axes(views)`

- Takes a non-empty sequence of `dd.View` records sharing one `shape` and returns a tuple of coalesced `dd.View` records preserving each view's `buffer` and `offset`.
- If `0 in shape`, return `tuple(views)` unchanged.
- Drop all axes with `size == 1`; if none remain, return 0-D views with `shape=()` and `strides=()`.
- Scan adjacent pairs `(d, d + 1)` right to left: whenever `st[d] == shape[d + 1] * st[d + 1]` holds for every view, merge `shape[d] *= shape[d + 1]`, set each view's `st[d] = st[d + 1]`, and remove axis `d + 1`.

### `as_numpy_view(view)`

- If `0 in view.shape`, return `np.empty(view.shape, dtype=view.buffer.dtype)`.
- Otherwise return a writable, zero-copy NumPy view over `view.buffer[view.offset:]` with `shape=view.shape` and byte strides `tuple(s * view.buffer.dtype.itemsize for s in view.strides)`. For non-empty views, `np.shares_memory(arr, view.buffer)` must be `True`.

### `FastNumpyDevice(NumpyDevice)`

Subclasses `NumpyDevice` with `name = "numpy"` (inheriting memory ops, `take`, `put`, and `put_add`) and overrides seven kernels, each mutating `dst.buffer` and returning `None`:

- **`fill(self, dst, value)`**: return if `0 in dst.shape`; cast `value` via `_DD_DTYPE[dst.buffer.dtype].python_type` under `np.errstate(over="ignore")`; use a 1-D slice when `is_contiguous(dst)`, otherwise collapse stride-0 axes of `dst` to size 1, coalesce, and assign via `as_numpy_view`.
- **`copy(self, dst, src)`**: return if `0 in dst.shape`; use contiguous 1-D slices when both views are contiguous (copying `src` slice if `dst.buffer is src.buffer`, casting to `dst.buffer.dtype` under `np.errstate(all="ignore")`); otherwise coalesce `(dst, src)`, fall back to `super().copy` on destination overlap, snapshot `src` if same buffer, cast if dtypes differ, and write via `as_numpy_view`.
- **`unary(self, op, dst, src)`**, **`binary(self, op, dst, a, b)`**, and **`where(self, dst, condition, a, b)`**: return if `0 in dst.shape`; take contiguous 1-D slices when every operand is contiguous; otherwise coalesce all operands, fall back to `super()` if `dst_c` fails `_is_non_overlapping_view`, and evaluate `_np_unary`, `_np_binary`, or `np.where` on `as_numpy_view(...)` directly into `as_numpy_view(dst_c)`.
- **`reduce(self, op, dst, src)`**: return if `0 in src.shape`; coalesce `(dst, src)`; mark axes with `dst_c.strides[d] == 0 and dst_c.shape[d] > 1` as `reduced` and the rest as kept; fall back to `super().reduce` if kept axes fail `_is_non_overlapping_view`; snapshot `src_arr` if `dst.buffer is src.buffer`; fold with `ufunc.reduce(src_arr, axis=reduced)` (or `src_arr` when `reduced` is empty) and write `ufunc(dst_arr, folded)` under `np.errstate(all="ignore")`.
- **`matmul(self, dst, a, b)`**: return if `B == 0 or n == 0 or p == 0`; call `self.fill(dst, 0)` and return if `m == 0`; fall back to `super().matmul` if `dst` fails `_is_non_overlapping_view`; otherwise write `np.matmul(as_numpy_view(a), as_numpy_view(b))` into `as_numpy_view(dst)` under `np.errstate(all="ignore")`.

### Verification summary

| what is verified | how the suite checks it |
|---|---|
| `is_contiguous`, `coalesce_axes`, `as_numpy_view` | Contiguous, size-1, broadcast, transposed, 0-D, empty, byte-stride, and `np.shares_memory` checks |
| All 7 `FastNumpyDevice` kernels | Parity vs plain `NumpyDevice` and PyTorch 2.15 on all 4 dtypes, offset, strided, broadcast, overlapping `unfold`, in-place, 0-D, and empty views |
| Speedup vs plain `NumpyDevice` | Median speedup >= 3.0x on `(256, 256)` `add`, `sum(dim=1)`, `clone()`; >= 2.5x on broadcast `(256, 256) + (1, 256)` `add` and `(16, 64, 64)` `matmul` |

## Example

1. **`is_contiguous`:** `(2, 3, 4)/(12, 4, 1)` -> `True`; `(2, 1, 4)/(4, 99, 1)` -> `True`; `(2, 0, 4)/(99, 99, 99)` -> `True`; `()/()` -> `True`; `(3, 2, 4)/(4, 12, 1)` -> `False`; `(2, 3)/(0, 1)` -> `False`.
2. **`coalesce_axes`:** `(2, 3, 4)` with `(12, 4, 1)` and offsets `0`, `5` -> `(24,)` with strides `(1,)` and offsets `0`, `5`; with `(12, 4, 1)` and `(0, 0, 1)` -> `(6, 4)` with strides `(4, 1)` and `(0, 1)`; `(1, 1, 1)` -> `()` with strides `()`.
3. **`as_numpy_view`:** `dd.View(np.arange(24, dtype=np.float32), 2, (2, 3), (6, 2))` returns `[[2.0, 4.0, 6.0], [8.0, 10.0, 12.0]]` sharing memory with the buffer.
4. **Check yourself:** Why must `FastNumpyDevice.reduce` fall back to `super().reduce` when `dst` has shape `(3, 2, 2)` and strides `(1, 1, 0)` over a 5-element buffer?

## Constraints

- `as_numpy_view` must return a zero-copy view sharing memory with `view.buffer` for non-empty views.
- Every `FastNumpyDevice` kernel must match plain `NumpyDevice` and PyTorch 2.15 across all four dtypes and layouts, and meet the median speedup thresholds in the verification table above.
- No PyTorch, JAX, MLX, or TensorFlow in your file.

## Why this matters

Every high-performance tensor engine pairs a general fallback with layout-aware fast paths. PyTorch's `TensorIterator` runs `coalesce_dimensions()` before launching CPU and CUDA kernels so contiguous dimensions collapse into one inner loop while broadcast and transposed axes stay explicit only where strides actually break. You just built the same optimization pipeline for `dyad` and measured a multi-fold speedup without modifying `dyad`.

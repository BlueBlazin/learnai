After this lesson `dyad` has a second registered backend, `"numpy"`, backed by flat 1-D NumPy storage buffers, supporting tensor creation, element reads and writes, cross-device `.to("numpy")` transfers, fills, strided copies, dtype casts, `cat`, and `stack` without changing `dyad` itself. This is the first lesson of the NumPy backend group.

## What is already in your file

Your file imports `dyad as dd` and `numpy as np` and provides three given definitions:

- `_NP_DTYPE`: maps each `dyad` dtype (`dd.float32`, `dd.float64`, `dd.int64`, `dd.bool`) to its `np.dtype`.
- `_DD_DTYPE`: the reverse mapping from `np.dtype` back to `dd.DType`.
- `numpy_device = dd.register_device(NumpyDevice())`: registers your `NumpyDevice` instance under `"numpy"` at module import time.

`NumpyDevice` subclasses `dd.Device` with `name = "numpy"` and `dtypes = (dd.float32, dd.float64, dd.int64, dd.bool)`. Every `dd.DType` carries `dtype.python_type` (`float`, `int`, or `bool`). Every kernel receives `dd.View(buffer, offset, shape, strides)` operands.

Search the file for `# ---- backend-numpy-memory ----`: your stubs sit in three places (`_view_positions` at module level, the `NumpyDevice` class header, and the seven memory and copy methods inside `NumpyDevice`).

## Mental model

In `dyad`, the front end owns metadata (offset, shape, strides, broadcasting, dtype rules) and never touches a buffer directly. A `Device` owns storage buffers and kernels.

`PythonDevice` walked each strided `View` one element at a time using a Python generator (`dd.strided_positions`). A vectorized NumPy backend replaces that per-element Python loop with two steps:

1. **Flat typed storage.** Each buffer is a 1-D `np.ndarray` of length `n` whose dtype is `_NP_DTYPE[dtype]`. Because the buffer itself stores its NumPy dtype, `download`, `read`, `write`, `fill`, and `copy` can recover the `dyad` dtype through `_DD_DTYPE[buffer.dtype]`.
2. **Vectorized address expansion (`_view_positions`).** Every element of a view at index $(i_0, \ldots, i_{k-1})$ lives at flat position $\text{offset} + \sum_{d=0}^{k-1} i_d \cdot \text{strides}[d]$. Instead of looping over every element in Python, start with a length-1 array holding `[offset]` and loop only over the axes (`len(shape)` iterations, typically 1 to 4): for each `(size, stride)`, form the 1-D axis offset vector `[0, stride, ..., (size - 1) * stride]`, outer-add it to the current positions, and flatten. The resulting 1-D integer index array `pos` lets NumPy gather (`src.buffer[pos]`) or scatter (`dst.buffer[pos] = ...`) every element of an arbitrary strided, transposed, offset, or stride-0 broadcast view in compiled C loops.

![Vectorized expansion of a 2x3 strided view into six flat storage positions via outer addition over axes.](assets/view-positions.svg)

> [!CHECK Suppose `v = dd.View(buf, offset=2, shape=(3, 2), strides=(0, 4))`. What flat position array does `_view_positions(v)` produce, and why does `copy` still behave safely when `src` and `dst` share the same buffer with overlapping slices?]
> Axis 0 has stride 0, so `[2]` outer-added with `[0, 0, 0]` gives `[2, 2, 2]`; axis 1 adds `[0, 4]` to produce `[2, 6, 2, 6, 2, 6]` in row-major order. Reading `src.buffer[_view_positions(src)]` materializes a fresh 1-D temporary array of source values before any write hits `dst.buffer`, so overlapping slices never overwrite unread source cells.

## Specification

Implement `_view_positions` and the seven memory and copy methods on `NumpyDevice`. Keep the exact helper name `_view_positions`: later lessons in this chain import and call it directly.

### `_view_positions(view)`

- **Input:** `view`, a `dd.View(buffer, offset, shape, strides)`. Its `buffer` is not accessed.
- **Output:** a flat 1-D `np.ndarray` of dtype `np.intp` containing every storage position of `view` in row-major order (last axis varies fastest).
- **Edge cases:**
  - If `0 in shape`, return an empty 1-D `np.intp` array of shape `(0,)`.
  - If `shape == ()` (a 0-D view), return a 1-element 1-D `np.intp` array containing `[offset]`.
  - Stride-0 (broadcast) axes repeat the same storage position across that axis.

### `NumpyDevice` memory methods

- `allocate(self, n, dtype)`: return a fresh, zero-filled 1-D `np.ndarray` of length `n` (including `n == 0`) with dtype `_NP_DTYPE[dtype]`.
- `upload(self, values, dtype)`: return a 1-D `np.ndarray` of dtype `_NP_DTYPE[dtype]` holding `values` cast through `dtype.python_type` (truncation toward zero for `int64`, truthiness `!= 0` including `NaN -> True` and `-0.0 -> False` for `bool`, float32 rounding for `float32`). Empty `values` returns a length-0 1-D array of that dtype. Values outside signed 64-bit integer range raise `OverflowError` for `int64`; finite floats exceeding float32 range store `inf` without raising.
- `download(self, buffer)`: return a flat Python `list` of **native Python** values (`float`, `int`, or `bool`, never NumPy scalar instances).
- `read(self, buffer, position)`: return the element at `position` as a **native Python** `float`, `int`, or `bool` (never a NumPy scalar).
- `write(self, buffer, position, value)`: cast `value` through `_DD_DTYPE[buffer.dtype].python_type` and store it at `buffer[position]`, matching `upload`'s overflow rules.

### `NumpyDevice` copy and fill kernels

Both kernels return `None` and never allocate a new tensor.

- `fill(self, dst, value)`:
  - If `0 in dst.shape`, return immediately without modifying `dst.buffer`.
  - Cast `value` using `_DD_DTYPE[dst.buffer.dtype].python_type` and write it to every cell addressed by `dst` (including 0-D, strided, offset, and stride-0 expanded views), leaving all other cells of `dst.buffer` untouched.
- `copy(self, dst, src)`:
  - If `0 in dst.shape`, return immediately without modifying `dst.buffer`.
  - Gather all elements of `src` before writing to `dst`, cast to `dst.buffer.dtype` across all 16 dtype pairs (truncating floats toward zero for `int64`, nonzero including `NaN` to `True` for `bool`, rounding `float64` to `float32`), and store at `dst`'s positions.
  - Same-buffer overlapping views (where `dst.buffer is src.buffer`) must read the original source values before overwriting `dst`.

## Example

1. **Vectorized position expansion.** Take a 12-element float32 buffer holding `[0.0, 1.0, ..., 11.0]` and `v = dd.View(buf, offset=1, shape=(2, 3), strides=(5, 2))`:
   - Start with `pos = [1]`.
   - Axis 0 (`size=2, stride=5`): outer-add `[0, 5]` to get `[1, 6]`.
   - Axis 1 (`size=3, stride=2`): outer-add `[0, 2, 4]` to get rows `[1, 3, 5]` and `[6, 8, 10]`, then flatten to `[1, 3, 5, 6, 8, 10]`.
   - Indexing `buf[pos]` gathers `[1.0, 3.0, 5.0, 6.0, 8.0, 10.0]` in one vectorized read.
2. **Typed casts and native scalars.**
   - `upload([-2.9, 2.9, 0.0], dd.int64)` stores `[-2, 2, 0]` (truncated toward zero).
   - `upload([0.1], dd.float32)` rounds on store so `read(buf, 0)` returns Python `float` `0.10000000149011612` (`type(...) is float`).
   - `copy` from `float64` `[0.0, -0.0, 2.5, float("nan")]` into `bool` writes `[False, False, True, True]`.

## Constraints

- Buffers must be flat 1-D `np.ndarray` objects matching `_NP_DTYPE[dtype]`.
- `read` and `download` must return native Python `bool`, `int`, and `float` values, not NumPy scalars.
- Keep the name and signature `_view_positions(view)` intact for later lessons.
- No PyTorch, JAX, MLX, or TensorFlow in your file.

## Why this matters

Every array engine separates metadata from execution through a device interface. PyTorch's ATen dispatcher routes the same high-level tensor code to CPU, CUDA, MPS, and XLA backends without changing front-end view or shape logic, while its `TensorIterator` converts arbitrary strided layouts into linear memory addresses before dispatching to vectorized loops. Building `_view_positions` and `NumpyDevice` lets every tensor operation in `dyad` run on compiled C buffers with zero changes to `dyad`.

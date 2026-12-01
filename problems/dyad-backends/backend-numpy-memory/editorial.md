## The idea

`dyad` keeps every shape and view calculation in the front end and passes `dd.View(buffer, offset, shape, strides)` records to the active `Device`. To back `dyad` with NumPy without modifying `dyad`, `NumpyDevice` stores each `Storage` as a flat 1-D typed `np.ndarray` and computes all storage indices for a view at once via outer addition over axes:

- **Flat typed buffers.** Storing elements in a 1-D array of dtype `_NP_DTYPE[dtype]` enforces exact float32 rounding, 64-bit signed integer width, and 1-byte booleans while carrying the buffer's dtype directly on `buffer.dtype`.
- **Axis-by-axis vectorized addressing.** Expanding `pos = (pos[:, None] + step[None, :]).ravel()` over `zip(shape, strides)` runs only `len(shape)` Python iterations instead of `numel` iterations. Because `pos` forms the rows and `step` forms the columns, flattening in C order guarantees the last axis varies fastest, matching `dd.strided_positions(view)` for every layout, offset, and stride-0 broadcast axis.
- **Gather-before-write copy.** Reading `src.buffer[_view_positions(src)]` produces a fresh 1-D array before casting and assigning to `dst.buffer[_view_positions(dst)]`, so overlapping same-buffer copies never overwrite unread source cells.

## Reference solution (Python)

```python
def _view_positions(view):
    _, offset, shape, strides = view
    if 0 in shape:
        return np.empty(0, dtype=np.intp)
    pos = np.array([offset], dtype=np.intp)
    for size, stride in zip(shape, strides):
        step = np.arange(size, dtype=np.intp) * stride
        pos = (pos[:, None] + step[None, :]).ravel()
    return pos


class NumpyDevice(dd.Device):
    name = "numpy"
    dtypes = (dd.float32, dd.float64, dd.int64, dd.bool)

    def allocate(self, n, dtype):
        return np.zeros(n, dtype=_NP_DTYPE[dtype])

    def upload(self, values, dtype):
        cast = dtype.python_type
        with np.errstate(over="ignore"):
            return np.array([cast(v) for v in values], dtype=_NP_DTYPE[dtype])

    def download(self, buffer):
        return buffer.tolist()

    def read(self, buffer, position):
        return buffer[position].item()

    def write(self, buffer, position, value):
        dtype = _DD_DTYPE[buffer.dtype]
        with np.errstate(over="ignore"):
            buffer[position] = dtype.python_type(value)

    def fill(self, dst, value):
        if 0 in dst.shape:
            return
        dtype = _DD_DTYPE[dst.buffer.dtype]
        with np.errstate(over="ignore"):
            dst.buffer[_view_positions(dst)] = dtype.python_type(value)

    def copy(self, dst, src):
        if 0 in dst.shape:
            return
        vals = src.buffer[_view_positions(src)]
        with np.errstate(all="ignore"):
            dst.buffer[_view_positions(dst)] = vals.astype(dst.buffer.dtype, copy=False)
```

## Common mistakes

- **Returning NumPy scalars from `read`** (`read_returns_numpy_scalar`): `buffer[position]` yields `np.float32`, `np.int64`, or `np.bool_`, failing strict native Python type checks (`type(v) is float`). Calling `.item()` (and `.tolist()` in `download`) converts to native Python scalars.
- **Allocating `float64` for `float32`** (`allocate_uses_float64_for_float32`): fails to round values like `0.1` to 32-bit IEEE precision and violates buffer dtype expectations.
- **Rounding instead of truncating on `int64` upload** (`upload_rounds_int64`): PyTorch and `dyad` truncate toward zero (`int(-2.9) == -2`), whereas `round(-2.9) == -3`.
- **Dropping `view.offset` in `_view_positions`** (`positions_ignores_offset`): shifts every sliced or offset view back to index 0.
- **Assuming contiguous strides in `_view_positions`** (`positions_ignores_strides`): breaks transposed, stepped, and stride-0 broadcast views.
- **Expanding axes in reverse order** (`positions_wrong_axis_order`): produces column-major positions instead of row-major order, scrambling `copy` across mismatched layouts.
- **Returning an empty array for a 0-D view** (`positions_0d_empty`): a 0-D tensor has 1 element at `offset`, not 0 elements.
- **Writing a contiguous slice in `fill`** (`fill_ignores_strides`): corrupts elements outside a strided slice.
- **Element-by-element in-place `copy` without buffering** (`copy_clobbers_overlap`): overwrites unread elements when `dst` and `src` overlap inside the same buffer.
- **Importing a forbidden library** (`uses_torch`): violates the backend constraint.

## Complexity

For a view with $N = \prod_d \text{shape}[d]$ elements and rank $r$, `_view_positions` runs $r$ vectorized outer additions taking $O(N)$ time and $O(N)$ temporary `intp` memory. `fill` and `copy` run in $O(N)$ time and $O(N)$ temporary memory (later eliminated on contiguous and coalesced views in `backend-fast-paths`).

## In the wild

PyTorch 2.15 separates storage allocation and strided copy execution across `c10/core/Allocator.h` (`Allocator::allocate`) and `aten/src/ATen/native/Copy.cpp` (`copy_kernel`, driven by `TensorIterator` in `aten/src/ATen/TensorIterator.cpp`).

**The same.** Both `dyad` + `NumpyDevice` and PyTorch keep a flat untyped or 1-D typed allocation behind every `Storage`, pass strided view metadata to device-specific `fill` and `copy` kernels, handle all cross-dtype casts inside `copy`, and protect overlapping same-buffer copies from clobbering unread cells.

**Different.** PyTorch's `TensorIterator` avoids materializing an explicit $O(N)$ index array: it coalesces contiguous dimensions, reorders axes by stride, and emits inner C++/SIMD loops that step pointers directly by byte strides, plus uses `memmove` for overlapping 1-D contiguous self-copies. We build those contiguous and coalesced fast paths in `backend-fast-paths`.

## The idea

Three flat-position kernels finish the entire `dyad.Device` contract on `NumpyDevice`:

1. **`take(dst, src_buffer, positions)`** resolves `positions` via `_view_positions(positions)` to obtain a flat array of target indices into the raw 1-D `src_buffer`, gathers `src_buffer[idx]`, and writes into `dst.buffer[_view_positions(dst)]`.
2. **`put(dst_buffer, positions, src)`** resolves both `positions` and `src` via `_view_positions` and scatters `vals` into `dst_buffer[idx]`. Under the device contract (matching PyTorch), repeated indices in `put` leave one of the written values without fixing which one, so direct fancy-indexed assignment is exact.
3. **`put_add(dst_buffer, positions, src)`** resolves `positions` and `src` via `_view_positions` and performs **unbuffered** in-place accumulation under `np.errstate(over="ignore")`: `np.logical_or.at` for `np.bool_` buffers (logical OR semantics) and `np.add.at` for `float32`, `float64`, and `int64` (wrapping on `int64` overflow without warnings).

With all ten kernels implemented, `dyad`'s entire front end (including `gather`, `scatter_`, `scatter_add_`, `index_put_`, `index_add_`, boolean mask indexing, and `rnn_language_model_loss`) runs identically on `"numpy"` and `"python"`.

## Reference solution (Python)

```python
class NumpyDevice(dd.Device):
    def take(self, dst, src_buffer, positions):
        if 0 in dst.shape:
            return
        idx = positions.buffer[_view_positions(positions)]
        dst.buffer[_view_positions(dst)] = src_buffer[idx]

    def put(self, dst_buffer, positions, src):
        if 0 in positions.shape:
            return
        idx = positions.buffer[_view_positions(positions)]
        vals = src.buffer[_view_positions(src)]
        dst_buffer[idx] = vals

    def put_add(self, dst_buffer, positions, src):
        if 0 in positions.shape:
            return
        idx = positions.buffer[_view_positions(positions)]
        vals = src.buffer[_view_positions(src)]
        with np.errstate(over="ignore"):
            if dst_buffer.dtype == np.bool_:
                np.logical_or.at(dst_buffer, idx, vals)
            else:
                np.add.at(dst_buffer, idx, vals)
```

## Common mistakes

- **Ignoring strides or offset on `positions` in `take` or `put`** (`take_ignores_positions_strides`, `put_ignores_positions_strides`): reading `positions.buffer` contiguously produces wrong indices whenever the index view is transposed, sliced, offset, or broadcast.
- **Ignoring strides or offset on `dst` in `take`** (`take_ignores_dst_strides`): writing contiguously into `dst.buffer` corrupts neighboring elements or scrambles cells when `dst` is non-contiguous.
- **Ignoring strides or offset on `src` in `put` or `put_add`** (`put_ignores_src_strides`, `put_add_ignores_src_strides`): fails when scattering from a transposed, stepped, or broadcast source tensor (such as scalar-expanded writes `x[idx] = 5.0`).
- **Using buffered fancy indexing in `put_add`** (`put_add_buffered_indexing`): `dst_buffer[idx] += vals` reads `dst_buffer[idx]` once before writing, dropping earlier contributions when an index repeats in `index_add_`, `scatter_add_`, or `index_put_(..., accumulate=True)`.
- **Overwriting instead of accumulating in `put_add`** (`put_add_overwrites_instead_of_adding`): discards both existing buffer values and repeated updates.
- **Using XOR or buffered OR on `bool` in `put_add`** (`put_add_bool_xor_instead_of_or`, `put_add_bool_buffered_or`): `np.logical_xor.at` turns `True + True` into `False`, while buffered `dst_buffer[idx] |= vals` loses a `True` write whenever a later repeated write to the same cell sends `False`.
- **Importing a forbidden library** (`uses_torch`): violates the backend constraint.

## Complexity

For $N$ elements in `positions`, `_view_positions` and the flat gather/scatter take $O(N)$ time and $O(N)$ temporary memory. `np.add.at` and `np.logical_or.at` execute an unbuffered scalar loop in C in $O(N)$ time with no extra hash table or sorting pass.

## In the wild

PyTorch 2.15 implements general tensor indexing and `index_put_` through `aten/src/ATen/native/TensorAdvancedIndexing.cpp` (`make_info`, `index_put_impl_`, and `index_kernel` / `index_put_kernel` in `aten/src/ATen/native/cpu/IndexKernel.cpp`), while `gather`, `scatter_`, and `scatter_add_` dispatch through `aten/src/ATen/native/ScatterGatherUtils.h` and `aten/src/ATen/native/cpu/ScatterGatherKernel.cpp`.

**The same.** Both `dyad` + `NumpyDevice` and PyTorch compute linear element offsets from shapes, strides, and index tensors, leave duplicate-index plain writes unspecified, and require accumulating writes (`accumulate=True`, `scatter_add_`, `index_add_`) to preserve every contribution.

**Different.** PyTorch avoids materializing a full flat-index array by walking the index tensors inside `TensorIterator` loops (and uses atomic read-modify-write instructions on GPU or thread-local privatization on multi-threaded CPU for `accumulate=True`), whereas `NumpyDevice` materializes the 1-D `idx` array once in NumPy and delegates unbuffered updates to `ufunc.at`.

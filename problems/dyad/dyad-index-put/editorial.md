## The idea

A read with index tensors computes the storage positions of the selected elements and hands them to `take`. A write computes the same positions and hands them to a kernel that goes the other way: `put(dst_buffer, positions, src)` stores `src[i]` in the cell `positions[i]`. Nothing about positions is new. `x[index] = value` uses the positions of `x[index]`, `scatter_` and `scatter_add_` those of `gather`, and `index_add_` those of `index_select`.

What is new is that a position can come twice. Reading the same cell twice is harmless. Writing it twice forces a choice, and there are two honest ones. A plain write keeps one of the values, and which one depends on the order of the loop, so PyTorch promises nothing about it. An accumulating write adds each value to the cell, and addition gives the same total in every order (for floats, up to rounding).

The invariant of every function here: `positions` and the values have one shape when the kernel is called, element `i` of the values goes to the cell `positions[i]`, and no other cell is touched.

## Reference solution (Python)

```python
def put(self, dst_buffer, positions, src):
    index, data = positions.buffer, src.buffer
    for pp, ps in zip(strided_positions(positions), strided_positions(src)):
        dst_buffer[index[pp]] = data[ps]

def put_add(self, dst_buffer, positions, src):
    index, data = positions.buffer, src.buffer
    for pp, ps in zip(strided_positions(positions), strided_positions(src)):
        value = dst_buffer[index[pp]] + data[ps]
        try:
            dst_buffer[index[pp]] = value
        except OverflowError:
            dst_buffer[index[pp]] = _wrap_int64(value)
```

Both walk `positions` and `src` side by side, each by its own record. `put_add` reads the cell again for every value, which is why a repeated position accumulates.

```python
def _setitem_tensors(self, index, value):
    device = self._storage.device
    source, indices = _split_index(self, index)
    positions = _index_positions(source, indices)
    if not isinstance(value, Tensor):
        value = tensor(value, dtype=self.dtype, device=device)
    elif value.dtype is not self.dtype:
        raise RuntimeError(...)
    try:
        value = value.expand(positions.shape)
    except RuntimeError:
        raise RuntimeError(...) from None
    _common_device(self, value).put(self._storage.buffer, positions._operand(), value._operand())
    self._storage._version += 1
```

The first three lines are the read. A number becomes a 0-d tensor of the dtype of `self`, and `expand` gives it and any broadcastable tensor the shape of the positions with stride 0, so no value is copied before the kernel runs.

```python
def _scatter(kernel, t, dim, index, src):
    device = _common_device(t, index)
    dim = _normalize_dim(dim, t.ndim)
    if not isinstance(src, Tensor):
        src = tensor(src, dtype=t.dtype, device=device).expand(index.shape)
    elif src.dtype is not t.dtype:
        raise RuntimeError(...)
    if src.ndim != index.ndim or any(i > s for i, s in zip(index.shape, src.shape)):
        raise RuntimeError(...)
    positions = _positions_along(t, dim, index, "index")
    src = src[tuple(slice(0, n) for n in index.shape)]
    _check_no_internal_overlap(t)
    getattr(_common_device(t, src), kernel)(t._storage.buffer, positions._operand(), src._operand())
    t._storage._version += 1
    return t
```

`scatter_` and `scatter_add_` differ in one word, the name of the kernel. The slice cuts `src` to the corner that has the shape of `index`.

```python
def index_add_(self, dim, index, source):
    device = _common_device(self, index, source)
    dim = _normalize_dim(dim, self.ndim)
    ...                                      # the three checks on index and source
    along = [1] * self.ndim
    along[dim] = index.shape[0]
    index = index.reshape(along).expand(source.shape)
    positions = _positions_along(self, dim, index, "source")
    _check_no_internal_overlap(self)
    device.put_add(self._storage.buffer, positions._operand(), source._operand())
    self._storage._version += 1
    return self
```

The 1-D index is laid along `dim` and stretched over the shape of `source`. From there it is an index for `_positions_along`, with one element for each value.

## Common mistakes

- **Writing into a copy** (`setitem_writes_a_copy`). `x[index]` with a tensor is a copy, so `x[index].fill_(v)` changes nothing in `x`. Assignment never goes through `__getitem__`.
- **An accumulating write that writes once** (`index_add_writes_once`, `put_add_overwrites`, `scatter_add_overwrites`). Read, add, and write back looks right and passes every test without a repeated index. With one, each cell gets its old value plus one of the values.
- **A kernel that assumes row-major operands** (`put_ignores_src_strides`, `put_ignores_position_strides`). The values are often stretched views with stride 0.
- **`put` keeping the first value** (`put_keeps_the_first`). No method of this lesson depends on the choice, and the device contract still fixes it.
- **No wrap in `put_add`** (`put_add_does_not_wrap`). A Python int grows without limit and the buffer refuses it.
- **All of `src` used** (`scatter_uses_all_of_src`). The kernel then pairs the positions with the first elements of a larger `src` in row-major order.
- **Values of the wrong shape or dtype** (`setitem_value_not_broadcast`, `setitem_casts_a_tensor`). PyTorch expands a value and refuses to cast one.
- **Checks after the write** (`checks_after_writing`), and **no overlap check** (`scatter_into_expanded_accepted`).
- **The index along the wrong axis** (`index_add_along_axis_zero`), and **a `source` of another shape accepted** (`index_add_shape_not_checked`).
- **The bookkeeping of an in-place operation** (`version_not_raised`, `scatter_returns_none`).
- **Writing from the host** (`writes_on_the_host`). One device write per element.

## Complexity

One kernel call over the values that are written. The positions tensor has their number of elements and costs what it costs in the matching read. Values are never copied on the way to the kernel: `expand` and the corner slice are views.

## In the wild

**The gradient of a read is an accumulating write.** `y = x[index]` copies element `p` of `x` into every place of `y` whose position is `p`. If the loss changes by `g[i]` per unit of `y[i]`, it changes by the sum of those `g[i]` per unit of `x[p]`. So the gradient for `x` starts as zeros and takes `g` through the positions with addition. PyTorch does exactly that: `index_backward` in `torch/csrc/autograd/FunctionsManual.cpp` returns `at::_index_put_impl_(zeros_like_self, indices, grad, true, true)`, an index put with accumulation switched on. A plain write there would give an embedding row the contribution of only one of the positions that used it, and raise no error.

For an embedding the same sum is written as a loop. `embedding_dense_backward_cpu` in `aten/src/ATen/native/Embedding.cpp` visits every index `k = indices_data[i]` and adds row `i` of the gradient to row `k` of the result. Its comment reads `grad_weight[k].add_(grad[i], scale)`. That is your `index_add_` on axis 0.

**One kernel, two functors.** In `aten/src/ATen/native/cpu/ScatterGatherKernel.cpp`, `scatter_add_cpu_kernel` calls the function that `gather_cpu_kernel` calls, `cpu_scatter_gather_base_kernel`. The loop is the same and the functor differs: `tensor_assign` for a plain copy, `reduce_add` for the sum. In your library that difference is the name of a kernel. PyTorch also returns early for an index without elements: `scatter_shape_check` in `aten/src/ATen/native/ScatterGatherChecks.h` begins with `if (index.sym_numel() == 0) return;`.

**What PyTorch says about repeats.** The documentation of `Tensor.index_put_` states that with `accumulate=False` "the behavior is undefined if indices contain duplicate elements". Run on the CPU for this lesson, PyTorch 2.15 kept the last value, as your `put` does. Nothing promises that it will.

## The idea

`gather` has an index tensor with the shape of the result and one axis for each axis of `x`. The element of the result at $(i_0, \dots, i_k)$ is the element of `x` at the same coordinates, except on axis `dim`, where the coordinate is `index[i0, ..., ik]`. Put that into the address formula and one term changes:

$$p = \text{offset} + \text{index}[i_0, \dots, i_k] \cdot \text{strides}[dim] + \sum_{d \ne dim} i_d \cdot \text{strides}[d]$$

As tensor arithmetic the first term is the index times a number, and each other term is `_axis_positions`: `arange` times the stride, lying along its own axis. Their broadcast sum is every position at once, and `take` does the reading. Indexing with tensors needed a rule for where the index axes land. `gather` needs none, because the index says where every element goes.

The invariant: `positions` has the shape of `index`, and its element at an index is the storage position of the element of `x` that the result has there. The coordinates $i_d$ are coordinates of the result, so they run over the axes of `index`.

`index_select` is the other way to index along one axis: one list of numbers for the whole axis. That is `x[:, i]`, which Indexing with Tensors built.

## Reference solution (Python)

```python
def _positions_along(t, dim, index, name, error=RuntimeError):
    shape = index.shape
    t = t.reshape(1) if t.ndim == 0 else t
    index = index.reshape(1) if index.ndim == 0 else index
    if index.ndim != t.ndim:
        raise RuntimeError(...)
    for d in range(t.ndim):
        if d != dim and index.shape[d] > t.shape[d]:
            raise RuntimeError(...)
    index = _checked_index(index, t.shape[dim], dim, error)
    device = t._storage.device
    positions = index * t._strides[dim] + t._offset
    for d in range(t.ndim):
        if d != dim:
            positions = positions + _axis_positions(
                index.shape[d], t._strides[d], d, t.ndim, device
            )
    return positions.reshape(shape)
```

The size passed to `_axis_positions` is `index.shape[d]`. With `t.shape[d]` the terms would not broadcast with an index that has fewer rows than `t`. The size check before it guarantees that $i_d$ never passes the end of `t` on axis `d`. The two `reshape(1)` lines give a 0-d tensor its one axis, and the last line gives the result the shape the index came with.

```python
def gather(self, dim, index):
    _check_tensor(index, "gather(): argument 'index'")
    device = _common_device(self, index)
    dim = _normalize_dim(dim, self.ndim)
    out = zeros(index.shape, dtype=self.dtype, device=device)
    if index.numel() > 0:
        positions = _positions_along(self, dim, index, "index")
        device.take(out._operand(), self._storage.buffer, positions._operand())
    return out
```

`_common_device` is called for its check as much as for its result. For a `self` with one axis the positions are `index * stride + offset`, arithmetic on the index alone, so nothing else would notice an index on another device.

```python
def index_select(self, dim, index):
    _check_tensor(index, "index_select(): argument 'index'")
    _common_device(self, index)
    dim = _normalize_dim(dim, self.ndim)
    if index.ndim > 1:
        raise IndexError(...)
    if index.dtype is not int64:
        raise RuntimeError(...)
    index = index.reshape(-1)
    if self.ndim == 0:
        if index.numel() != 1:
            raise RuntimeError(...)
        _checked_index(index, 1, 0, IndexError)
        return self.clone()
    special = self.ndim > 1 and (dim == 1 or self.numel() == 0)
    index = _checked_index(index, self.shape[dim], dim, RuntimeError if special else IndexError)
    return self[(slice(None),) * dim + (index,)]
```

`index_select` checks the index itself, because `x[:, i]` would wrap a negative element. After the check every element is in `[0, size)`, and the indexing of the lesson Indexing with Tensors finds nothing to wrap. `reshape(-1)` turns a 0-d index into one element.

## Common mistakes

- **The wrong axis** (`gather_reads_along_the_last_axis`, `index_select_along_axis_zero`), and **a negative `dim` passed on** (`negative_dim_not_wrapped`). With `dim = -1` no axis `d` equals `dim`, so every axis adds its own coordinate and nothing is replaced.
- **Other axes sized like `x`** (`other_axes_sized_like_x`). Right while `index` has the shape of `x` off `dim`, which is the common use, and a broadcasting error for a smaller index.
- **Positions of another layout** (`positions_ignore_the_offset`, `positions_of_a_contiguous_tensor`). Right until `x` is a row, a transpose, or a stepped slice.
- **Wrapping** (`negative_index_wraps`, `index_select_is_x_index`). `x[i]` wraps and these two do not. A loss that gathers at target $-1$ should fail and not read the last class.
- **No bounds check** (`index_not_checked`). An index one past the end of a row is the first cell of the next row, and nothing raises.
- **An index larger than `x`** (`larger_index_not_refused`), and **the number of axes not compared** (`rank_not_checked`). The arithmetic goes through for some of these inputs and reads cells of other rows.
- **A grid for `index_select`** (`index_select_takes_a_grid`). PyTorch wants a vector.
- **A view when every slice is selected** (`index_select_returns_a_view`). The elements are those of `x`, and the storage must not be.
- **Gathering on the host** (`gathers_on_the_host`). One device read and one write per element.
- **The devices not compared** (`devices_not_compared`). With two axes the sum of the terms raises for you. With one axis nothing does.
- **An empty index checked** (`empty_index_checked`), and **a 0-d tensor refused** (`zero_d_refused`). PyTorch returns early for the first and counts the second as one element.
- **One exception class for every index out of range** (`index_select_always_index_error`, `error_argument_ignored`). The class is part of the contract, and `index_add_` will pass its own to `_positions_along`.

## Complexity

One `take` call over the elements of the result and a positions tensor of that size. Building it costs two `binary` calls for the index term and two for every other axis. The bounds check is two reductions over `index` and two reads. `index_select` checks twice, once itself and once inside the indexing it calls.

## In the wild

PyTorch computes the same `index * stride`, inside its kernel. In `aten/src/ATen/native/cpu/ScatterGatherKernel.cpp`, `gather_cpu_kernel` calls `cpu_scatter_gather_base_kernel`. That function builds an iterator over the shape of `index` with axis `dim` left out, so the iterator walks the other axes of all three tensors with their own strides: your `_axis_positions` terms. Along `dim` the kernel loops itself, in the struct `_cpu_scatter_gather_dim_loop`. For each `i` it reads `idx_dim = index_data[i * index_dim_stride]`, checks `idx_dim >= 0 && idx_dim < index_upper_bound`, and reads the source at `idx_dim * src_dim_stride`. No positions tensor is stored, and the bounds check runs once per element inside the loop, where yours is two reductions before it.

The same kernel serves `scatter_`, two lessons from here. A template flag, `is_scatter_like`, says whether `idx_dim` is applied to the source (gather) or to the destination (scatter), which is the reason `_positions_along` is a function of its own in your file.

The shape rules are in `gather_shape_check` in `aten/src/ATen/native/ScatterGatherChecks.h`, whose comment lists them: `index.size(d) <= self.size(d)` for all `d != dim`, and `index.dim() == self.dim()`. The caller, the meta function `TORCH_META_FUNC(gather)` in `aten/src/ATen/native/TensorAdvancedIndexing.cpp`, runs the dtype check and this one only under `if (!is_index_empty)`, with `is_index_empty = index.numel() == 0`. That is why an empty index is not checked.

The two exception classes of `index_select` come from its code paths. In `index_select_out_cpu_` in `aten/src/ATen/native/TensorAdvancedIndexing.cpp`, the general loop checks each element with `TORCH_CHECK_INDEX(..., "index out of range in self")`, an `IndexError`. A `self` with two or more axes takes two other paths: one for a `self` with no elements, and a fast one, `index_select_out_cpu_dim1_`, for `dim == 1`. Both check the bounds with `TORCH_CHECK`, which raises `RuntimeError`.

The embedding layer is `embedding_symint` in `aten/src/ATen/native/Embedding.cpp`. For a 1-D tensor of token ids it returns `weight.index_select(0, indices)`. For any other shape it flattens the ids, selects, and views the result back.

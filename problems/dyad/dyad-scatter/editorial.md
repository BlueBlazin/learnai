## The idea

`scatter_` and `scatter_add_` are `gather` with the data moving in the opposite direction. In `gather`, `_positions_along(t, dim, index, "index")` computes the flat storage position in `t` for every coordinate of `index`, and `take` reads from those cells. In `_scatter`, the exact same `_positions_along` call computes the destination cells in `t`, `src` is narrowed to the corner of `index`'s shape, and `put` or `put_add` writes into those cells in one kernel call.

`index_add_` is the accumulating write twin of `index_select`. Because `index` is 1-D and every other axis of `source` matches `self` verbatim (with no broadcasting), reshaping `index` to size `index.numel()` along `dim` and `1` elsewhere and calling `expand(source.shape)` turns `index` into a full-rank index tensor with stride 0 off `dim`. From there `_positions_along` produces every destination cell, and `put_add` adds all slices in one call.

The invariant: every argument, device, dtype, shape, and overlap check runs before any cell or `_version` changes; `positions` and the source view handed to the kernel have the same shape; plain `scatter_` leaves one of the sent values at any repeated cell, while `scatter_add_` and `index_add_` accumulate every value.

## Reference solution (Python)

```python
def _scatter(kernel, t, dim, index, src):
    _check_tensor(index, "scatter(): argument 'index'")
    tensors = [t, index]
    if isinstance(src, Tensor):
        tensors.append(src)
    elif kernel == "put_add":
        raise TypeError(f"scatter_add_(): argument 'src' must be Tensor, not {type(src).__name__}")
    else:
        _check_number(src, t.dtype)
    device = _common_device(*tensors)
    dim = _normalize_dim(dim, t.ndim)
    if isinstance(src, Tensor) and src.dtype is not t.dtype:
        raise RuntimeError("scatter(): Expected self.dtype to be equal to src.dtype")
    _check_no_internal_overlap(t)
    _check_no_overlap(t, *tensors[1:])
    if index.numel() > 0:
        index = index.reshape(1) if index.ndim == 0 else index
        if not isinstance(src, Tensor):
            src = tensor(src, dtype=t.dtype, device=device).expand(index.shape)
        _check_scatter_shapes(t, dim, index, src)
        positions = _positions_along(t, dim, index, "index")
        src = src.reshape(1) if src.ndim == 0 else src
        src = src[tuple(slice(0, n) for n in index.shape)]
        getattr(device, kernel)(t._storage.buffer, positions._operand(), src._operand())
    t._storage._version += 1
    return t
```

`scatter_` and `scatter_add_` each forward to `_scatter` with `"put"` or `"put_add"`. Checking `index.numel() > 0` before `_check_scatter_shapes` and `_positions_along` matches PyTorch's early return on empty indices while still checking `dim`, devices, `src` dtype, and overlap, and still bumping `_version`. For a scalar `src`, `expand(index.shape)` creates a stride-0 view with no copy, and for a larger tensor `src`, the corner slice `tuple(slice(0, n) for n in index.shape)` is also a view.

```python
def index_add_(self, dim, index, source):
    dim = _check_index_add(self, dim, index, source)
    device = _common_device(self, index, source)
    _check_no_internal_overlap(self)
    _check_no_overlap(self, index, source)
    target = self.reshape(1) if self.ndim == 0 else self
    source = source.reshape(1) if source.ndim == 0 else source
    along = [1] * target.ndim
    along[dim] = index.numel()
    index = index.reshape(along).expand(source.shape)
    ends = target.ndim > 1 and dim in (0, target.ndim - 1)
    positions = _positions_along(
        target, dim, index, "source", RuntimeError if ends else IndexError
    )
    device.put_add(self._storage.buffer, positions._operand(), source._operand())
    self._storage._version += 1
    return self
```

`_check_index_add` enforces PyTorch's strict shape rule (no broadcasting of size-1 axes off `dim`). After verifying device and overlap, reshaping `index` to `along` and expanding to `source.shape` lets `_positions_along` compute all destination positions in one pass, with the exact error class PyTorch's kernels raise for out-of-range indices.

## Common mistakes

- **Passing all of `src` without corner slicing** (`scatter_uses_all_of_src`). When `src` is larger than `index` on any axis, `put` pairs positions with elements from the wrong coordinates.
- **Using `put` for accumulating ops** (`scatter_add_overwrites`, `index_add_writes_once`). Any repeated index drops all but one contribution.
- **Broadcasting `source` in `index_add_`** (`index_add_broadcasts_source`). Unlike `x[index] = value`, PyTorch's `index_add_` requires exact shape match off `dim` and refuses a size-1 axis where `self` is larger.
- **Missing overlap or expanded-target checks** (`scatter_into_expanded_accepted`, `scatter_overlap_not_checked`, `index_add_into_expanded_accepted`, `index_add_overlap_not_checked`). Expanded destinations and views sharing storage with the target must raise `RuntimeError` before anything is written.
- **Wrong empty-index or 0-d handling** (`scatter_empty_index_checked`, `zero_d_scatter_refused`). Empty `index` in `scatter_`/`scatter_add_` skips shape and index-dtype checks; 0-d tensors act as one axis of one element.
- **Wrong `src` type or dtype handling** (`scatter_scalar_accepted_in_add`, `scatter_casts_src`). `scatter_add_` refuses Python numbers with `TypeError`, and both methods refuse mismatched tensor dtypes with `RuntimeError`.
- **Wrong `dim` or wrong out-of-range error class in `index_add_`** (`index_add_along_axis_zero`, `index_add_always_runtime_error`). Shaping `index` along axis 0 fails whenever `dim != 0`, and always passing `RuntimeError` disagrees with PyTorch on 1-D tensors and interior axes.
- **Missing version bump or return value** (`scatter_version_not_raised`, `scatter_returns_none`, `index_add_returns_none`). In-place methods bump `_version` by 1 and return `self`.
- **Writing on the host** (`scatters_on_the_host`). Looping with `device.read` and `device.write` issues per-element host calls instead of one `put` or `put_add` kernel call.

## Complexity

One `put` or `put_add` kernel call over `index.numel()` elements for `scatter_`/`scatter_add_` and `source.numel()` elements for `index_add_`. Computing `positions` via `_positions_along` allocates one int64 tensor of that size and reads at most two elements on the host for the bounds check. Neither the scalar expansion nor the corner slice copies `src`.

## In the wild

**One kernel, two functors.** In PyTorch's `aten/src/ATen/native/cpu/ScatterGatherKernel.cpp`, `scatter_cpu_kernel` and `scatter_add_cpu_kernel` both delegate to `cpu_scatter_gather_base_kernel`, the same template that powers `gather_cpu_kernel`. The traversal is identical and only the element functor changes: `tensor_assign` for `scatter_` and `reduce_add` for `scatter_add_`. In your library, that same split is the `kernel` string (`"put"` vs `"put_add"`).

**Empty-index short-circuit.** In `aten/src/ATen/native/ScatterGatherChecks.h`, `scatter_shape_check` starts by returning early when `index.numel() == 0`. That is why PyTorch skips the index dtype, rank, and shape checks in `scatter_` and `scatter_add_` when `index` has no elements, while `index_add_` (in `aten/src/ATen/native/TensorAdvancedIndexing.cpp`, `index_add_cpu_`) runs its own validation and still checks `source` against `self` even when `index` is empty.

**Embedding gradients.** In `aten/src/ATen/native/Embedding.cpp`, `embedding_dense_backward_cpu` accumulates each upstream gradient row into row `indices[i]` of the weight gradient matrix, which is the exact operation your `index_add_` performs along axis 0.

## The idea

A tensor is one record over one storage. The elements of two tensors lie in two storages, so no record can stand for both: a join needs a new storage, and the work is to copy each input into its place. Its place is a block of the result along `dim`, and a block is a slice, which is a view. The strided `copy` kernel moves any record into any record of the same shape, so one call per input does the whole job, and the cast to the promoted dtype happens inside it.

Cutting goes the other way and needs no storage. A piece of `x` along `dim` is a slice of `x`: the same storage and strides, and an offset moved by `start * strides[dim]`. Nothing is read.

The invariant of `cat`: the blocks are disjoint, they are in the order of the inputs, and together they cover the result, so every cell of the new storage is written exactly once.

## Reference solution (Python)

```python
def cat(tensors, dim=0):
    _check_tensor_list(tensors, "cat(): argument 'tensors'")
    if not _is_int(dim):
        raise TypeError(...)
    if not tensors:
        raise ValueError(...)
    for position, t in enumerate(tensors):
        if t.ndim == 0:
            raise RuntimeError(...)
    device = _common_device(*tensors)
    dtype = result_type(*tensors)
    parts = [t for t in tensors if t.shape != (0,)]
    if not parts:
        return zeros(0, dtype=dtype, device=device)
    first = parts[0]
    dim = _normalize_dim(dim, first.ndim)
    for position, t in enumerate(parts):
        if t.ndim != first.ndim:
            raise RuntimeError(...)
        for d in range(first.ndim):
            if d != dim and t.shape[d] != first.shape[d]:
                raise RuntimeError(...)
    shape = list(first.shape)
    shape[dim] = sum(t.shape[dim] for t in parts)
    out = zeros(shape, dtype=dtype, device=device)
    start = 0
    for t in parts:
        stop = start + t.shape[dim]
        piece = out[(slice(None),) * dim + (slice(start, stop),)]
        device.copy(piece._operand(), t._operand())
        start = stop
    return out
```

The dtype is taken from all the inputs and the filter comes after it, which is how a tensor of shape `(0,)` still counts for the dtype. When nothing is left after filtering out `(0,)` tensors, `cat` returns `zeros(0, ...)` without range-checking `dim`. Otherwise `dim` is checked against the first participating tensor, and every non-`dim` axis is compared individually (never just by product of sizes). The kernel is called directly, not through `copy_`: the result is a new tensor, with nothing to check for overlap and no version to raise.

```python
def stack(tensors, dim=0):
    _check_tensor_list(tensors, "stack(): argument 'tensors'")
    if not tensors:
        raise RuntimeError(...)
    first = tensors[0]
    for position, t in enumerate(tensors):
        if t.shape != first.shape:
            raise RuntimeError(...)
    dim = _normalize_dim(dim, first.ndim + 1)
    return cat([t.unsqueeze(dim) for t in tensors], dim)
```

`unsqueeze` is a view, so `stack` costs what `cat` costs. A 1-D input of shape `(0,)` becomes `(1, 0)` or `(0, 1)` here, so the rule for `(0,)` never applies to `stack`.

```python
def split(self, split_size, dim=0):
    ...                                        # 0-d, dim
    length = self.shape[dim]
    if _is_int(split_size):
        size = operator.index(split_size)
        ...                                    # size < 0, or 0 for an axis with elements
        sizes = [min(size, length - start) for start in range(0, length, max(size, 1))]
        sizes = sizes or [0]
    elif isinstance(split_size, (list, tuple)):
        if not all(_is_int(size) for size in split_size):
            raise TypeError(...)
        sizes = [operator.index(size) for size in split_size]
        ...                                    # any negative size, or sum(sizes) != length
    else:
        raise TypeError(...)
    pieces, start = [], 0
    for size in sizes:
        pieces.append(self[(slice(None),) * dim + (slice(start, start + size),)])
        start += size
    return tuple(pieces)

def chunk(self, chunks, dim=0):
    ...                                        # _is_int(chunks), 0-d, chunks <= 0
    length = self.shape[_normalize_dim(dim, self.ndim)]
    if length == 0:
        return self.split([0] * chunks, dim)
    return self.split(-(-length // chunks), dim)

def unbind(self, dim=0):
    ...                                        # 0-d, dim
    return tuple(self[(slice(None),) * dim + (i,)] for i in range(self.shape[dim]))
```

`-(-length // chunks)` is the ceiling of the division in integers.

## Common mistakes

- **`stack` without the new axis** (`stack_is_cat`), and **`dim` counted on the inputs** (`stack_dim_like_cat`). The result has one axis more, so `dim` has one more place and $-1$ means the last axis of the result.
- **The dtype of the first input** (`cat_dtype_of_the_first`). Floats joined after integers are truncated.
- **A conversion before the copy** (`cat_converts_first`). Right, and one kernel call too many for each input of another dtype.
- **Storage order** (`cat_ignores_input_strides`). Right for contiguous inputs only.
- **The rule for `(0,)` too narrow or too wide** (`legacy_empty_not_skipped`, `every_empty_skipped`, `cat_checks_dim_on_all_empty`). Only that shape is left out. A tensor of shape `(0, 3)` has a block of size 0 along axis 0 and must match the others along axis 1. When every input has shape `(0,)`, `cat` returns `(0,)` without range-checking `dim`.
- **Off-`dim` sizes compared by product only** (`cat_checks_off_dim_product_only`). Two shapes like `(2, 6, 3)` and `(3, 4, 3)` have equal off-`dim` products (12) on `dim = 2`, so comparing products accepts a join that PyTorch refuses.
- **One input returned as it is** (`cat_of_one_returns_it`), and **one piece returned as `x`** (`split_piece_is_x`). A join always copies, and a view is always a new object.
- **The rest dropped** (`split_drops_the_rest`), **sizes not added up** (`split_sizes_not_checked`), and **negative section sizes accepted** (`split_negative_section_accepted`).
- **The wrong size in `chunk`** (`chunk_floor_size`, `chunk_exactly_k_pieces`). The size is the ceiling, and the count is whatever that size gives.
- **Pieces that are copies** (`split_copies`), and **slices that keep the axis in `unbind`** (`unbind_keeps_the_axis`).

## Complexity

`cat` and `stack`: one allocation and one `copy` call per input, so one visit of every element. `split`, `chunk`, and `unbind`: one record per piece and no device call.

## In the wild

Put your `cat` beside `cat_out_cpu` in `aten/src/ATen/native/TensorShape.cpp`.

- **A fast path and yours.** On a fast path for `dim == 0` and contiguous memory, PyTorch's `fastCatOutDim0` copies each input with one `std::memcpy`. Otherwise it does what you do: `result.narrow(dim, offset, slice_dim_size)` is the block as a view, and a copy kernel fills it through an iterator built with `promote_inputs_to_common_dtype(true)`, so the cast is in the loop there too.
- **The dtype** is computed before any output exists, in the meta function of `cat`: `at::native::result_type(tensors)`.
- **The shape `(0,)`.** The inputs to leave out are found by `cat_should_skip_tensor`. A comment in the file explains that size `[0]` tensors were once the only possible empty tensors, and that the behavior is kept for backwards compatibility, for that size only.
- **`stack`** has `get_stack_inputs`, which calls `unsqueeze(dim)` on every input before `at::cat`. When `dim` is not the last place PyTorch takes a shortcut: it concatenates the inputs as they are and reshapes the output tensor's sizes directly.
- **The cuts** are views there for the same reason: `split` calls `self.narrow(dim, i * split_size, length)`, `unbind` calls `self.select(dim, i)`, and `chunk` computes `(dim_size + chunks - 1) / chunks` and calls `split`.

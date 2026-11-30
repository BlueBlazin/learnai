## The idea

A reduction over some axes sends each source index to a result index by forgetting the reduced coordinates. `expand` built records that do exactly that forgetting: an axis with stride 0 contributes nothing to the address. So the result, viewed with the source's shape and stride 0 on the reduced axes, is a record whose index `(i, j, k)` is the result cell that source element `(i, j, k)` belongs to.

With that record in hand there is nothing left to design. Source and destination have one shape, and the kernel walks them together like any elementwise kernel, folding as it goes. Which axes were reduced, in what order, and whether `keepdim` was set are all in two tuples of strides. One loop serves a sum over the last axis of a contiguous tensor and an `any` over axes 0 and 2 of a permuted one.

The invariant: after the walk has visited a set of source elements, each result cell holds the start value folded with those of them that map to it. It holds before the first step because the front end stored the start value, and each step keeps it.

The destination has internal overlap, which the lesson When Views Overlap taught you to refuse for a write. The refusal was about operations where each element should be written once. Here writing a cell many times is the operation.

## Reference solution (Python)

```python
def reduce(self, op, dst, src):
    f = BINARY_FUNCTIONS[op]
    out, data = dst.buffer, src.buffer
    for po, ps in zip(strided_positions(dst), strided_positions(src)):
        value = f(out[po], data[ps])
        try:
            out[po] = value
        except OverflowError:
            out[po] = _wrap_int64(value)
```

`out[po]` is read inside the loop, every time. On a reduced axis `po` repeats, and the value read is the one stored a step earlier. The `try` is the one of the `binary` kernel: a sum of int64 values can leave int64, and PyTorch's wraps around.

```python
def _reduction_dims(dim, ndim):
    if dim is None or dim is _NO_DIM:
        return tuple(range(ndim))
    dims = [_normalize_dim(d, ndim) for d in _unpack((dim,))]
    if not dims:
        return tuple(range(ndim))
    for d in dims:
        if dims.count(d) > 1:
            raise RuntimeError(...)
    return tuple(sorted(dims)) if ndim else ()

def _reduce(op, t, dim, keepdim, initial=None):
    if keepdim is _NO_DIM:
        keepdim = False
    elif dim is _NO_DIM:
        raise TypeError(...)
    dims = _reduction_dims(dim, t.ndim)
    device = t._storage.device
    if initial is None:
        if any(t.shape[d] == 0 for d in dims):
            if dim is None or (isinstance(dim, (tuple, list)) and not dim):
                raise RuntimeError(...)
            raise IndexError(...)
        first = slice(0, 1) if keepdim else 0
        out = t[tuple(first if d in dims else slice(None) for d in range(t.ndim))].clone()
    else:
        shape = [1 if d in dims else n for d, n in enumerate(t.shape) if keepdim or d not in dims]
        out = full(shape, initial, dtype=t.dtype, device=device)
    dst = out
    if not keepdim:
        for d in dims:
            dst = dst.unsqueeze(d)
    device.reduce(op, dst.expand(t.shape)._operand(), t._operand())
    return out
```

`_unpack`, the given helper behind `permute(1, 0)` and `permute((1, 0))`, turns an int and a tuple of ints into one tuple, and refuses an entry that is not an integer. `out` is created with the shape it is returned with. `dst` is a view of it and is thrown away. Because `dims` is sorted, each `unsqueeze(d)` puts an axis back where the source has it. For max and min, indexing with `0` or `0:1` on the reduced axes selects the first element of every fold, already in the result's shape, and `clone` gives it cells of its own. The kernel then folds those elements in once more, which a maximum does not notice.

```python
def sum(self, dim=_NO_DIM, keepdim=_NO_DIM):
    source = self if self.dtype.is_floating_point else self.to(int64)
    return _reduce("add", source, dim, keepdim, initial=0)

def mean(self, dim=_NO_DIM, keepdim=_NO_DIM):
    if not self.dtype.is_floating_point:
        raise NotImplementedError("mean(): could not infer output dtype. ...")
    count = math.prod(self.shape[d] for d in _reduction_dims(dim, self.ndim))
    return self.sum(dim, keepdim) / count

def all(self, dim=None, keepdim=False):
    if isinstance(dim, (tuple, list)) and not dim:
        return self != 0
    return _reduce("logical_and", self.to(bool), dim, keepdim, initial=True)
```

`prod` is `sum` with `mul` and 1. `amax` is `_reduce("maximum", self, dim, keepdim)`. `any` is `all` with `logical_or` and `False`. A mean over no elements divides 0.0 by 0 in the `div` kernel, which gives nan.

`sum`, `prod`, and `mean` take `keepdim` only together with a `dim`, which is what `_NO_DIM` is for: `x.sum(keepdim=True)` and `x.sum(keepdim=False)` raise `TypeError`, and `x.sum(None, True)` does not. Some other lines of the reference are there only to follow PyTorch on inputs the tests leave out, where its reductions do not agree with each other. `prod` raises `TypeError` for `None`, a tuple, or a list. `all` and `any` with an empty tuple reduce nothing and return `self != 0`. `amax` of a tensor with no elements raises `RuntimeError` without a `dim` and `IndexError` with one.

## Common mistakes

- **Storing and not folding** (`kernel_overwrites`). Each cell ends up with the last element that maps to it.
- **A source read in storage order** (`kernel_reads_row_major`). The old mistake of every kernel. `x.mT.sum(dim=0)` returns the column sums of `x`.
- **A fold that restarts** (`kernel_ignores_start_value`). Treating the first visit of a cell as an assignment is invisible for a sum from 0 and loses any other start value. The start value is the front end's business and the kernel must keep it.
- **Axes not put back** (`wrong_axis_when_sizes_agree`). Expanding the result directly lets broadcasting align it from the right. On most shapes that fails loudly. On a square tensor it silently sums over the wrong axis, which is why the tests include shapes with two equal sizes.
- **`squeeze()` for `keepdim=False`** (`keepdim_squeezes_every_one`). It also drops axes of size 1 that were never reduced.
- **A view for `keepdim=True`** (`keepdim_returns_a_view`). Returning the destination view, or the small result with axes put back, gives the right shape and values over a storage the result does not own. Allocate the result in its final shape.
- **Negative axes kept** (`negative_dim_not_wrapped`), and **an axis named twice accepted** (`repeated_dim_accepted`).
- **`mean` over the wrong count** (`mean_divides_by_numel`), and **`mean` of integers** (`mean_of_integers`).
- **A bool sum that stays bool** (`sum_keeps_bool`). The sum of a mask is a count.
- **A maximum that starts at 0** (`amax_starts_at_zero`). Right until every element is negative.
- **A maximum through float32** (`amax_through_float32`). Casting an int64 tensor to float32 for the fold and back rounds every value above $2^{24}$.
- **A kernel that lets the buffer refuse** (`kernel_does_not_wrap`). Three times $2^{62}$ is not an int64, and the sum raises `OverflowError` where PyTorch returns $-2^{62}$.
- **Returning a 0-d tensor itself** (`zero_d_returns_self`). The value is right and the result aliases its input.
- **Folding on the host** (`reduces_on_the_host`). One device read per element.

## Complexity

One `reduce` call of $O(n)$ over the source, and a result of as many cells as it has elements. `sum` and `prod` of a bool or int64 tensor, and `all` and `any` of a tensor that is not bool, add one `copy` for the cast. `amax` and `amin` add one `copy` for the first elements. `mean` adds one `binary` call over the result.

## In the wild

Put `_reduce` beside `make_reduction` and `review_reduce_result` in PyTorch's `aten/src/ATen/native/ReduceOpsUtils.h`.

- **The same record.** `review_reduce_result` returns the result as it is when `keepdim` is set. Otherwise it inserts, for each reduced axis, a size of 1 and a stride of 0, and returns `result.as_strided(shape, stride)`. `make_reduction` passes that view and the input to `TensorIterator::reduce_op`. The iterator broadcasts the size-1 axes as it does for any operand, which is your `expand`.
- **The overlap check, switched off.** `reduce_op` in `aten/src/ATen/TensorIterator.cpp` builds its configuration with `set_check_mem_overlap(false)` and `is_reduction(true)`.
- **A different loop order.** The iterator reorders axes before it loops, and for a reduction a comment says "move reduced dimensions to the front", so that the reduced axes run innermost and a whole run of source elements goes into one output cell. Your walk is row-major whatever is reduced.
- **A different sum.** For floats the inner loop is `cascade_sum` in `aten/src/ATen/native/cpu/SumKernel.cpp`: it accumulates partial sums on four levels (`num_levels = 4`) and not into one running total, which loses less to rounding than adding in order. That is why a float32 sum of yours and PyTorch's can differ in the last bits, and why the tests use values whose sums are exact.
- **The empty tuple.** A comment in `make_reduction` reads "dim={} performs an all-reduce, same as dim=None". `all` and `any` pass `allow_empty_dims=true` (`aten/src/ATen/native/ReduceOps.cpp`), and for them an empty tuple names no axis. The errors for an empty maximum are `zero_numel_check_dims` in the same header.

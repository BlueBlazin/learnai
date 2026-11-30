## The idea

A kernel that folds values cannot return a position, but a position can be turned into a value. Write, into every element that equals the extreme of its slice, that element's own index along the axis, and into every other element a number larger than any index. The minimum of that tensor along the axis is the first index that holds the extreme.

The invariant is in the filler. Indices run from 0 to $n - 1$ and the filler is $n$, so a slice with at least one hit returns a real index, and the lowest one. Every slice has a hit as long as the marking is complete, which is what the nan rule is about: equality marks nothing in a slice whose extreme is nan, so the nans are marked by a second test.

## Reference solution (Python)

```python
def _arg_reduce(op, t, dim, keepdim):
    if dim is None:
        if t.numel() == 0:
            raise IndexError(...)
        flat = _arg_reduce(op, t.reshape(-1), 0, False)
        return Tensor(flat._storage, (1,) * t.ndim) if keepdim else flat
    if t.ndim == 0:
        _normalize_dim(dim, 0)
        return zeros((), dtype=int64, device=t._storage.device)
    dim = _normalize_dim(dim, t.ndim)
    length = t.shape[dim]
    if length == 0:
        raise IndexError(...)
    best = t.amax(dim, True) if op == "maximum" else t.amin(dim, True)
    hits = t == best
    if t.dtype.is_floating_point:
        hits = hits.logical_or(t.isnan())
    along = [1] * t.ndim
    along[dim] = length
    steps = arange(length, device=t._storage.device).view(along)
    return where(hits, steps, length).amin(dim, keepdim)
```

The three steps of the statement are the last six lines. `best` keeps the axis so that it broadcasts. `steps` has the axis length on `dim` and 1 elsewhere, and `where` broadcasts all three operands and promotes the Python int `length` to int64. `amin` applies `keepdim` and allocates the result, so the result is new and owns its storage without further work.

A nan needs one line. For a slice with a nan, `best` is nan and `t == best` is false everywhere in it. `t.isnan()` marks its nans, and the minimum picks the first. In a slice without a nan the second test adds nothing.

Without `dim`, `reshape(-1)` gives the elements in row-major order as one axis: a view when the tensor allows it, a copy otherwise. That is the whole difference between an index and a storage position. With `keepdim` the 0-d result is given `ndim` axes of size 1 by a new record over its storage, with `_base` left at `None`. `flat.view(...)` would have the same elements and `_base` set.

```python
def _check_arg_reduce(name, t, dim):
    if dim is not None and not _is_int(dim):
        raise TypeError(...)
    if t.dtype is bool:
        raise NotImplementedError(f"{name}(): does not support bool input")

def argmax(self, dim=None, keepdim=False):
    _check_arg_reduce("argmax", self, dim)
    return _arg_reduce("maximum", self, dim, keepdim)

def max(self, other=_NO_DIM, keepdim=_NO_DIM, *, dim=_NO_DIM):
    if other is _NO_DIM and keepdim is _NO_DIM and dim is _NO_DIM:
        return self.amax()
    if isinstance(other, Tensor) and keepdim is _NO_DIM and dim is _NO_DIM:
        return maximum(self, other)
    if (other is _NO_DIM) == (dim is _NO_DIM):
        raise TypeError(...)
    dim = other if dim is _NO_DIM else dim
    if not _is_int(dim):
        raise TypeError(...)
    keepdim = False if keepdim is _NO_DIM else keepdim
    return MaxResult(self.amax(dim, keepdim), _arg_reduce("maximum", self, dim, keepdim))
```

`max` sorts its three calls by what was passed. Nothing passed is the reduction over everything. One tensor and nothing else is the elementwise maximum, before any question about axes is asked, which is why `x.max(dd.tensor(1))` is elementwise and `x.max(dd.tensor(1), False)` reduces along axis 1. What is left must name exactly one axis.

`argmin` and `min` are the mirrors. `max(dim)` calls `_arg_reduce` directly and so skips the bool refusal. A bool tensor works with no extra code: `==` compares bools, and `True` is the larger.

## Common mistakes

- **The last index for a tie** (`ties_take_the_last_index`). Filling with $-1$ and taking the maximum is the same idea turned over, and it returns the last hit. `[2, 2, 2, 2]` gives 3.
- **A nan that is never a hit** (`nan_is_never_a_hit`). The slice has no hit and the result is $n$, an index one past the end. Nothing raises.
- **A storage position for a flat index** (`flat_index_is_a_storage_position`). Laying a 1-D record over the storage is right for a contiguous tensor. `x.mT.argmax()` of the example returns 1, the answer for `x`.
- **`keepdim` dropped without `dim`** (`keepdim_without_dim_stays_0d`). PyTorch keeps every axis at size 1.
- **`argmax` of a bool tensor accepted** (`argmax_accepts_bool`). The code works, and PyTorch refuses.
- **`min` with the indices of `max`** (`min_returns_the_indices_of_max`). A copied method with one word unchanged. The values are right.
- **A plain tuple** (`max_returns_a_plain_tuple`). Unpacking works and `.indices` does not.
- **Indices that ignore `keepdim`** (`max_indices_ignore_keepdim`). The two tensors of the pair then differ in shape.
- **`max(keepdim=True)` accepted** (`max_keepdim_without_dim_accepted`). PyTorch's `max` takes `keepdim` only with a `dim`.
- **A tensor argument read as an axis** (`max_of_a_tensor_is_an_axis`). Without the second branch `x.max(other)` raises for most tensors and reduces along an axis for a 0-d int64 one.
- **`isinstance(dim, int)` for the axis** (`dim_by_isinstance_int`). A Python bool is an `int`, so `x.argmax(True)` reduces along axis 1, and a 0-d int64 tensor is refused. PyTorch does the opposite on both, and so does the given `_is_int`.
- **Comparing in float32** (`indices_through_float32`). Casting an int64 tensor first makes $2^{53}$ and $2^{53} + 1$ equal, and the first of them is reported.
- **Scanning on the host** (`finds_the_index_on_the_host`). A loop over `tolist()` gives right answers and reads every element through the device.

## Complexity

For a float tensor of $n$ elements, `argmax(dim)` runs two `reduce` kernels, two `binary` kernels (`==`, `logical_or`), one `unary` kernel (`isnan`), one `where`, and two `copy` kernels (the first elements of `amax` and of `amin`). That is about six passes over $n$ elements and three temporaries of that size. An int64 tensor saves the `unary` pass and one `binary` pass. `max(dim)` computes `amax` twice.

## In the wild

Put `_arg_reduce` beside `argmax_kernel_impl` in PyTorch's `aten/src/ATen/native/cpu/ReduceOpsKernel.cpp` and `ArgMaxOps` in `aten/src/ATen/native/SharedReduceOps.h`.

- **One pass, a pair as the running value.** PyTorch folds pairs `(value, index)`. The kernel calls `binary_kernel_reduce` with `ArgMaxOps` and the start `(lower_bound, 0)`, and at the end keeps the second member of the pair. Your library has a fixed set of kernel operations, none of which carries two numbers, so it pays several passes for the same answer.
- **The same two rules, in the comparison.** `ArgMaxOps` compares with `GreaterOrNan`, whose comment reads "If (a == b), then choose the one with lower idx, else max(a, b)". When the running value is a nan it is kept, and of two nans the one with the lower index is kept. Ties and nans are settled element by element there, and by the minimum over marked indices here.
- **Bool.** The dispatch macro of `argmax_kernel_impl` (`AT_DISPATCH_ALL_TYPES_AND2` with half and bfloat16) lists the numeric dtypes and leaves bool out. `max(dim)` of a bool tensor works in PyTorch 2.15.

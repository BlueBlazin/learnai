After this lesson your library reduces: `sum`, `prod`, `mean`, `amax`, `amin`, `all`, and `any`, over one axis, several, or all of them, with `keepdim`. You write one kernel, `reduce`, and the one function that prepares its destination. Everything else is a line or two on top. This lesson is in the computing group.

## What is already in your file

- `strided_positions`, the kernel table `BINARY_FUNCTIONS`, and the docstring of `reduce(op, dst, src)` in `Device`.
- `unsqueeze`, `expand`, `full(shape, value, dtype=..., device=...)`, `clone`, `to`, `/`, and `!=`.
- `_normalize_dim(dim, ndim)`, which wraps a negative axis, raises `IndexError` for one out of range, and for `ndim` 0 accepts 0 and -1.

`amin` is given: it is `_reduce("minimum", self, dim, keepdim)`, the mirror of the `amax` you write. `_NO_DIM` is given too: the default of `dim` in `sum`, `prod`, and `mean`, which stands for a call without `dim`.

Search the file for the comment line `# ---- dyad-reductions ----`: the stubs sit under it in three places.

## Mental model

A reduction folds many elements into one. `x.sum(dim=0)` on shape `(2, 3)` produces three elements, adding `x[i, j]` into result element `j`.

**The destination is a broadcast run backward.** `expand` exposes one cell at many indices via stride 0; a reduction reverses this. Allocate the 3-cell result, put the reduced axis back at size 1, and expand to `(2, 3)` with strides `(0, 1)`. Index `(i, j)` now maps to cell `j` for every `i`.

With equal shapes, one walk over both views folds every source cell into its destination cell:

$$
\text{dst}[i] \leftarrow f(\text{dst}[i],\ \text{src}[i]) .
$$

On reduced axes the destination stays put while the source advances. The kernel knows nothing about axes or `keepdim`: it is in-place `binary` with intentional internal overlap, so no overlap check runs.

![For `x.sum(dim=0)` the destination has strides `(0, 1)`: steps 1 and 4 of the walk land on its first cell.](assets/reduce-walk.svg)

**The start value.** The front end initializes the result before calling the kernel: 0 for `sum`, 1 for `prod`, `True` for `all`, `False` for `any`. Since `amax` has no universal identity across dtypes, it starts from index 0 along each reduced axis (folding those elements in a second time is a no-op).

**`keepdim`** only controls output shape: reduced axes stay at size 1 or are dropped. Other size-1 axes are untouched.

> [!CHECK For `x` of shape `(2, 3)`, which destination record does the kernel get for `x.sum(dim=1)`, and which result cell does `x[1, 0]` go into?]
> Shape `(2, 3)` with strides `(1, 0)` over a 2-cell result; `x[1, 0]` goes into cell $1 \cdot 1 + 0 \cdot 0 = 1$. Stride 0 belongs on the reduced axis (axis 1); `(0, 1)` would need three cells and sum axis 0.

## Specification

```python
class PythonDevice(Device):
    def reduce(self, op, dst, src): ...

def _reduction_dims(dim, ndim): ...
def _reduce(op, t, dim, keepdim, initial=None): ...

class Tensor:
    def sum(self, dim=_NO_DIM, keepdim=_NO_DIM): ...
    def prod(self, dim=_NO_DIM, keepdim=_NO_DIM): ...
    def mean(self, dim=_NO_DIM, keepdim=_NO_DIM): ...
    def amax(self, dim=(), keepdim=False): ...
    def all(self, dim=None, keepdim=False): ...
    def any(self, dim=None, keepdim=False): ...
```

**`reduce(op, dst, src)`** sets `dst[i] = BINARY_FUNCTIONS[op](dst[i], src[i])` for every index `i`, walking both equal-shape views by their own offsets and strides. Stride-0 cells are re-read on every visit. Only cells covered by `dst` change, int64 overflow wraps with `_wrap_int64`, and the kernel returns `None`.

**`_reduction_dims(dim, ndim)`** returns a sorted tuple of ints in `[0, ndim)`. `dim` is an int, tuple/list of ints, `None`, or `_NO_DIM`; `None`, `_NO_DIM`, and empty tuple/list mean all axes. Out-of-range raises `IndexError`; duplicates (like `(0, -2)` for 2 axes) raise `RuntimeError`. For `ndim` 0, 0 and -1 are valid and return `()`.

**`_reduce(op, t, dim, keepdim, initial=None)`** returns a new contiguous tensor owning its storage with `t`'s dtype and device (keep the name and signature for the given `amin`). Reduced axes are dropped or kept at size 1 (`keepdim`). One `reduce` kernel call folds everything with no host reads. With `initial=None`, a reduced size-0 axis raises `IndexError`. `keepdim=_NO_DIM` means false; passing `keepdim` while `dim` is `_NO_DIM` raises `TypeError` (PyTorch's `sum`, `prod`, and `mean` require `dim` when `keepdim` is passed).

The six methods:

| method | kernel `op` | starts from | dtype of the result | over no elements |
|---|---|---|---|---|
| `sum` | `add` | 0 | float stays, bool and int64 give int64 | 0 |
| `prod` | `mul` | 1 | as `sum` | 1 |
| `mean` | the sum, divided | | float stays, bool and int64 raise `NotImplementedError` with a message | nan |
| `amax` | `maximum` | index 0 | the dtype of `self` | raises |
| `all` | `logical_and` | `True` | bool | `True` |
| `any` | `logical_or` | `False` | bool | `False` |

- `sum` and `prod` cast a bool or int64 tensor to int64 first. `all` and `any` cast to bool first, so every nonzero element, a nan included, counts as true.
- `mean` is the sum divided by the number of elements folded into each result element: the product of the reduced sizes.
- A nan among the elements folded by `amax` or `amin` is the result.

## Example

```python
x = dd.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
x.sum(dim=0)
```

1. **The axes.** `_reduction_dims(0, 2)` is `(0,)`.
2. **The result.** Shape `(3,)`, filled with 0: cells `[0, 0, 0]`.
3. **The destination.** `unsqueeze(0)` gives shape `(1, 3)`, and `expand(2, 3)` gives strides `(0, 1)`.
4. **The walk.** The source visits its cells 0 to 5. The destination visits 0, 1, 2, 0, 1, 2. After three steps the result holds `[1, 2, 3]`, and after six `[5, 7, 9]`.

| expression | result |
|---|---|
| `x.sum(dim=1, keepdim=True)` | `[[6.0], [15.0]]`, shape `(2, 1)` |
| `x.mT.sum(dim=0)` | `[6.0, 15.0]` |
| `x.mean(dim=0)` | `[2.5, 3.5, 4.5]` |
| `x.amax(dim=1)` | `[3.0, 6.0]` |
| `(x > 2).sum(dim=0)` | `[1, 1, 2]`, int64 |
| `(x > 2).all(dim=1)` | `[False, True]` |
| `x[:0].amax(dim=1)` | shape `(0,)`: axis 1 has size 3 |
| `x[:0].amax(dim=0)` | `IndexError` |
| `x.prod(dim=1)` | ? |
| `x.sum()`, and the strides of its destination | ? |
| `x[:0].mean(dim=0)` | ? |

## Constraints

- Results are compared with PyTorch 2.15 on shape, dtype, and values, on strided and expanded tensors of every dtype. The kernel is also called directly, with destinations that have offsets, strides of 0, and start values that are not 0.
- Float test values are multiples of 0.125, so a float32 sum is exact in any order, and `sum`, `amax`, `amin`, `all`, and `any` are compared exactly. PyTorch adds in blocks, not in the order of a simple loop, and on other values the two would differ in the last bits. `mean` and `prod` are compared within $2 \cdot 10^{-6}$ (float32) and $10^{-12}$ (float64), relative.
- On a device that counts calls, each reduction is one `reduce` call and reads no element. The tests also run on a device with opaque buffers.
- The tests leave out inputs that PyTorch's reductions each treat in their own way: `prod` gets an int or no `dim`; `all` and `any` get no empty tuple or list; `amax` and `amin` of a tensor with no elements get an int or a tuple that names axes.
- No NumPy and no PyTorch in your file.

## Why this matters

PyTorch builds a reduction this way. It allocates the result, views it with the input's shape and a stride of 0 on each reduced axis, and hands both to the iterator that runs every elementwise operation. Nothing in the loop is special to reductions.

When autograd differentiates through an `expand`, the gradient of the one stored cell is the sum over all the indices that showed it, and the gradient of a `sum` is an `expand`. The `nabla` module uses both directions.

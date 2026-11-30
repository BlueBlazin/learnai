After this lesson your library says where an extreme value is: `argmax` and `argmin` return positions, and `max(dim)` and `min(dim)` return the values together with their positions. No new kernel is needed. The index comes out of operations you already have. This lesson is in the computing group.

## What is already in your file

- `amax(dim, keepdim)` and `amin(dim, keepdim)` from the lesson Reductions, with `_NO_DIM`, its marker for an argument that was not passed.
- `_normalize_dim`, and `_is_int(value)`: true for a Python int that is not a bool and for a 0-d int64 tensor.
- `==`, `logical_or`, `dd.where(condition, input, other)`, and `dd.maximum` and `dd.minimum`.
- `arange`, `view`, `reshape`, and `zeros`.

New and complete in the starter: `MaxResult` and `MinResult`, named tuples with the fields `values` and `indices`, which is what PyTorch's `max(dim)` and `min(dim)` return; and `x.isnan()`, a bool tensor that is true at each nan, made by one `unary` kernel call.

Search the file for the comment line `# ---- dyad-argmax ----`: the stubs sit under it in two places.

## Mental model

`x.argmax(dim=1)` has the shape of `x.amax(dim=1)`. Each result element is an index along axis 1: where, among the elements that `amax` folds into that element, the largest one is.

The `reduce` kernel folds values and cannot carry a position along. But a position can be made into a value. Three steps do it, for an axis of length $n$:

1. **Mark the hits.** `x.amax(dim, keepdim=True)` keeps the axis with size 1, so it broadcasts against `x`, and comparing the two gives a bool tensor that is true wherever an element equals the largest of its slice.
2. **Write each hit's own index into it.** The indices along the axis are `arange(n)`, viewed with size `n` on axis `dim` and size 1 on every other axis. `where` takes that index at a hit and $n$ everywhere else.
3. **Take the smallest.** `amin` over `dim` returns the lowest index that is a hit. No hit can be $n$, so the filler never wins.

Step 3 is also the rule for ties: **among equal extremes the first index wins.**

**A nan.** `amax` and `amin` return nan for a slice that holds one, and PyTorch's `argmax` and `argmin` both point at it: a nan is the extreme of its slice, and the first nan wins. Equality cannot find it, because a nan is equal to nothing, itself included. The given `isnan()` can.

**Without `dim`** the result is one index into all the elements, counted in row-major order: the position of the element in the flattened tensor. It is not a storage position. For a tensor that is not contiguous the two differ.

> [!CHECK With only `x == best` as the hits, what does `dd.tensor([[1.0, float("nan"), 3.0]]).argmax(dim=1)` return?]
> `[3]`, an index that does not exist. `best` is nan and nothing equals nan, so the slice has no hit and the minimum is the filler $n = 3$. PyTorch returns `[1]`. The hits must also include every element that is a nan.

## Specification

```python
def _check_arg_reduce(name, t, dim): ...
def _arg_reduce(op, t, dim, keepdim): ...

class Tensor:
    def argmax(self, dim=None, keepdim=False): ...
    def argmin(self, dim=None, keepdim=False): ...
    def max(self, other=_NO_DIM, keepdim=_NO_DIM, *, dim=_NO_DIM): ...
    def min(self, other=_NO_DIM, keepdim=_NO_DIM, *, dim=_NO_DIM): ...
```

The two functions are a suggested split, described by their docstrings: the tests call only the four methods.

**`argmax(dim=None, keepdim=False)`** returns an int64 tensor.

- With an int `dim` (as `_is_int` reads it, so a 0-d int64 tensor too), it has the shape of `self` without that axis, or with the axis at size 1 when `keepdim` is true. Each element is the index along `dim` of the largest of the elements folded into it. A negative `dim` counts from the end.
- Without `dim`, or with `dim=None`, it is 0-d and holds the row-major index of the largest element. With `keepdim=True` it has `ndim` axes of size 1.
- Among equal elements the first index wins. A nan counts as the largest, and the first nan wins.
- A 0-d tensor gives 0, for a `dim` of `None`, 0, or -1.

Errors:

| input | raises |
|---|---|
| a `dim` that is a tuple, a list, a float, a Python bool, or a tensor that is not 0-d int64 | `TypeError` |
| a bool tensor | `NotImplementedError` with a message |
| a `dim` out of range | `IndexError` |
| an axis `dim` of size 0 | `IndexError` |
| no `dim`, and a tensor with no elements | `IndexError` |

The error for a bool tensor is PyTorch's, `argmax(): does not support bool input`. It is a kind of `RuntimeError`, and the tests accept any `RuntimeError`. A `NotImplementedError` with no message is a stub to the judge.

**`argmin`** is the same with the smallest element. A nan counts as the smallest too.

**`max(other=_NO_DIM, keepdim=_NO_DIM, *, dim=_NO_DIM)`** is three calls in PyTorch, told apart by which arguments were passed.

- `x.max()`, with no argument, is `x.amax()`.
- `x.max(other)`, with a tensor and nothing else, is the elementwise `dd.maximum(x, other)`. A 0-d int64 `other` is no exception.
- Every other call names one axis, as the first argument or as `dim=`, with or without `keepdim`, and returns `MaxResult(values, indices)`. `values` is `x.amax(dim, keepdim)`. `indices` is what `x.argmax(dim, keepdim)` gives, with one difference: a bool tensor is accepted. `x.max(t, False)` with a 0-d int64 tensor `t` is this call.
- `TypeError`: `keepdim` without an axis, an axis given both ways, and an axis that is not an int as `_is_int` reads it (`None`, a Python bool, a float, a tuple, a list, any other tensor). An axis out of range or of size 0 raises `IndexError`, and `x.max()` of a tensor with no elements raises `RuntimeError`, as `amax` does.

**`min`** is the same with `amin`, `dd.minimum`, `argmin`, and `MinResult`.

Every tensor returned is new and contiguous and owns its storage (`_base` is `None`, with `keepdim=True` as well), on the device of `self`. `values` and `indices` are two tensors with a storage each.

## Example

```python
x = dd.tensor([[1, 3, 3, 0],
               [2, 2, 2, 2],
               [0, -1, -1, 0]])
x.argmax(dim=1)          # [1, 0, 0]
```

1. **The hits.** `x.amax(1, keepdim=True)` is `[[3], [2], [0]]`, and `x == best` is

   ```
   [[False, True,  True,  False],
    [True,  True,  True,  True ],
    [True,  False, False, True ]]
   ```

2. **The indices.** `arange(4)` viewed as shape `(1, 4)` is `[[0, 1, 2, 3]]`. With 4 where there is no hit:

   ```
   [[4, 1, 2, 4],
    [0, 1, 2, 3],
    [0, 4, 4, 3]]
   ```

3. **The smallest along axis 1:** `[1, 0, 0]`.

| expression | result |
|---|---|
| `x.argmin(dim=1)` | `[3, 0, 1]` |
| `x.argmax()` | `1` |
| `x.argmax(keepdim=True)` | `[[1]]` |
| `x.mT.argmax()` | `3`: `x.mT` in row-major order is `1, 2, 0, 3, ...` |
| `x.max(dim=1)` | `values` `[3, 2, 0]`, `indices` `[1, 0, 0]` |
| `x.max(dd.tensor(2))` | `[[2, 3, 3, 2], [2, 2, 2, 2], [2, 2, 2, 2]]` |
| `x.argmax(dim=0)` | ? |
| `x.argmin()` | ? |
| `x.min(dim=0)` | ? |

## Constraints

- Results are compared with PyTorch 2.15 exactly, on shape, dtype, and values, on strided and expanded tensors. `argmax` and `argmin` get float32, float64, and int64 tensors, with int64 values up to $2^{62}$. `max` and `min` also get bool.
- On a device that counts calls, no element is read on the host: no `read` and no `download`. The tests also run on a device with opaque buffers.
- No NumPy and no PyTorch in your file.

## Why this matters

A classifier's prediction is `logits.argmax(dim=-1)`, and greedy decoding picks each next token the same way. The tie rule decides what a model outputs when two logits are equal, as they all are after an output layer initialized to zero. Two libraries that break ties differently disagree on such outputs.

`max(dim)` returns the indices because the gradient needs them. Each value came from one input element, and PyTorch's backward pass for `max(dim)` sends the gradient to that element alone.

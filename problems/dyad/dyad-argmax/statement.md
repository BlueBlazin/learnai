After this lesson your library says where an extreme value is: `argmax` and `argmin` return positions, and `max(dim)` and `min(dim)` return the values together with their positions. No new kernel is needed. The index comes out of operations you already have. This lesson is in the computing group.

## What is already in your file

- `amax(dim, keepdim)` and `amin(dim, keepdim)` from the lesson Reductions, and `_normalize_dim`.
- `==`, `!=`, `logical_or`, and `dd.where(condition, input, other)`.
- `arange`, `view`, `reshape`, and `zeros`.

`MaxResult` and `MinResult` are given: named tuples with the fields `values` and `indices`, which is what PyTorch's `max(dim)` and `min(dim)` return.

Search the file for the comment line `# ---- dyad-argmax ----`: the stubs sit under it in two places.

## Mental model

`x.argmax(dim=1)` has the shape of `x.amax(dim=1)`. Each result element is an index along axis 1: where, among the elements that `amax` folds into that element, the largest one is.

The `reduce` kernel folds values and cannot carry a position along. But a position can be made into a value. Three steps do it, for an axis of length $n$:

1. **Mark the hits.** `x.amax(dim, keepdim=True)` keeps the axis with size 1, so it broadcasts against `x`, and comparing the two gives a bool tensor that is true wherever an element equals the largest of its slice.
2. **Write each hit's own index into it.** The indices along the axis are `arange(n)`, viewed with size `n` on axis `dim` and size 1 on every other axis. `where` takes that index at a hit and $n$ everywhere else.
3. **Take the smallest.** `amin` over `dim` returns the lowest index that is a hit. No hit can be $n$, so the filler never wins.

Step 3 is also the rule for ties: **among equal extremes the first index wins.**

**A nan.** `amax` and `amin` return nan for a slice that holds one, and PyTorch's `argmax` and `argmin` both point at it: a nan is the extreme of its slice, and the first nan wins. Equality cannot find it, because a nan is equal to nothing, itself included. That is also the test for one: `t != t` is true only at a nan.

**Without `dim`** the result is one index into all the elements, counted in row-major order: the position of the element in the flattened tensor. It is not a storage position. For a tensor that is not contiguous the two differ.

> [!CHECK With only `x == best` as the hits, what does `dd.tensor([[1.0, float("nan"), 3.0]]).argmax(dim=1)` return?]
> `[3]`, an index that does not exist. `best` is nan and nothing equals nan, so the slice has no hit and the minimum is the filler $n = 3$. PyTorch returns `[1]`. The hits must also include every element that is a nan.

## Specification

```python
def _check_arg_reduce(t, dim): ...
def _arg_reduce(op, t, dim, keepdim): ...

class Tensor:
    def argmax(self, dim=None, keepdim=False): ...
    def argmin(self, dim=None, keepdim=False): ...
    def max(self, dim=None, keepdim=False): ...
    def min(self, dim=None, keepdim=False): ...
```

The two functions are a suggested split, described by their docstrings: the tests call only the four methods.

**`argmax(dim=None, keepdim=False)`** returns an int64 tensor.

- With an int `dim`, it has the shape of `self` without that axis, or with the axis at size 1 when `keepdim` is true. Each element is the index along `dim` of the largest of the elements folded into it. A negative `dim` counts from the end.
- Without `dim`, or with `dim=None`, it is 0-d and holds the row-major index of the largest element. With `keepdim=True` it has `ndim` axes of size 1.
- Among equal elements the first index wins. A nan counts as the largest, and the first nan wins.
- A 0-d tensor gives 0, for a `dim` of `None`, 0, or -1.

Errors:

| input | raises |
|---|---|
| a `dim` that is a tuple, a list, or a float | `TypeError` |
| a bool tensor | `RuntimeError` |
| a `dim` out of range | `IndexError` |
| an axis `dim` of size 0 | `IndexError` |
| no `dim`, and a tensor with no elements | `IndexError` |

PyTorch raises `NotImplementedError` for a bool tensor, which is a `RuntimeError`. Raise a plain `RuntimeError`: in this course `NotImplementedError` marks a stub.

**`argmin`** is the same with the smallest element. A nan counts as the smallest too.

**`max(dim=None, keepdim=False)`** has two forms.

- `x.max()`, with no argument, is `x.amax()`.
- With an int `dim` it returns `MaxResult(values, indices)`. `values` is `x.amax(dim, keepdim)`. `indices` is what `x.argmax(dim, keepdim)` gives, with one difference: a bool tensor is accepted.
- `keepdim=True` without a `dim` raises `TypeError`, and so does a `dim` that is a tuple, a list, or a float. An axis out of range or of size 0 raises `IndexError`, and `x.max()` of a tensor with no elements raises `RuntimeError`, as `amax` does.

**`min`** is the same with `amin`, `argmin`, and `MinResult`.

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
| `x.argmax(dim=0)` | ? |
| `x.argmin()` | ? |
| `x.min(dim=0)` | ? |

## Constraints

- Results are compared with PyTorch 2.15 exactly, on shape, dtype, and values, on strided and expanded tensors. `argmax` and `argmin` get float32, float64, and int64 tensors, with int64 values up to $2^{62}$. `max` and `min` also get bool.
- On a device that counts calls, no element is read on the host: no `read` and no `download`. The tests also run on a device with opaque buffers.
- The tests pass `dim` as an int, as `None` (to `argmax` and `argmin` only), or not at all, and never a Python bool.
- No NumPy and no PyTorch in your file.

## Why this matters

A classifier's prediction is `logits.argmax(dim=-1)`, and greedy decoding picks each next token the same way. The tie rule decides what a model outputs when two logits are equal, as they all are after an output layer initialized to zero. Two libraries that break ties differently disagree on such outputs.

`max(dim)` returns the indices because the gradient needs them. Each value came from one input element, and PyTorch's backward pass for `max(dim)` sends the gradient to that element alone.

After this lesson your library can reorder the axes of a tensor with `permute`, `transpose`, and `mT`, and remove or add axes of size 1 with `squeeze` and `unsqueeze`. Each returns a view. This lesson is in the memory group.

## What is already in your file

The five stubs of this lesson are at the end of your `Tensor` class, under the comment line `# ---- dyad-permute-squeeze ----`. They use:

- `Tensor._make_view(shape, strides, offset)`, which you wrote for indexing. It returns a tensor over the same storage and sets `_base` to the root. Every function of this lesson ends in one call of it.
- The record of a tensor: `shape`, `_strides`, `_offset`.

Two helpers arrive complete with this lesson, under `# ---- dyad-permute-squeeze (given) ----` above the `Tensor` class:

- `_normalize_dim(dim, ndim)` wraps a negative axis number and raises PyTorch's `IndexError` when it is outside `[-ndim, ndim - 1]`. For `ndim = 0` it accepts 0 and -1.
- `_unpack(args)` lets a method take its numbers as separate arguments or as one sequence: it turns both `(2, 0, 1)` and `((2, 0, 1),)` into `(2, 0, 1)`, and raises `TypeError` for an entry that is not an integer.

Search the file for the comment line `# ---- dyad-permute-squeeze ----`: the stubs sit under it in one place.

## Mental model

In the address formula each axis contributes one term, `index * stride`, and the terms are added. A sum does not care about the order of its terms. So an axis is fully described by a pair, its size and its stride, and the axes of a tensor can be listed in any order as long as each size stays with its stride. The offset is not involved.

![Two records over one storage: the second lists the axes of the first in the opposite order.](assets/two-records.svg)

That is all a transpose is. `x.permute(1, 0)` in Figure 1 has the same six cells as `x` and the same two axes, one of size 2 with stride 3 and one of size 3 with stride 1, listed in the other order. Its element `[j, i]` is at $0 + j \cdot 1 + i \cdot 3$, which is where `x[i, j]` is. No element moved, and no element was read.

An axis of size 1 only ever has index 0, so its term is always 0. Removing such an axis, or inserting one anywhere, changes no address.

> [!CHECK `x` has shape `(2, 3, 4)`. What is the shape of `x.permute(2, 0, 1)`?]
> `(4, 2, 3)`. `dims[k]` names the axis of `x` that becomes axis `k` of the result: axis 0 of the result is axis 2 of `x`, with size 4. The other reading, "axis `k` of `x` goes to position `dims[k]`", gives `(3, 4, 2)`, which is `x.permute(1, 2, 0)`, the inverse. For a swap of two axes the two readings agree, so only a rotation of three or more axes tells them apart.

## Specification

```python
class Tensor:
    def permute(self, *dims): ...
    def transpose(self, dim0, dim1): ...
    @property
    def mT(self): ...
    def squeeze(self, dim=None): ...
    def unsqueeze(self, dim): ...
```

Every result is a view made with `_make_view`: same storage, same offset, `_base` the root. That holds also when the record does not change: `x.transpose(1, 1)`, `x.permute(0, 1, 2)`, and a `squeeze` that removes nothing return a new tensor object, as in PyTorch, and never `x` itself. In every argument a negative axis number counts from the end.

**`permute(*dims)`**. Axis `k` of the result is axis `dims[k]` of `self`: it has that axis's size and that axis's stride. `dims` is given as separate arguments or as one tuple or list, and must name every axis exactly once. A 0-d tensor has no axis to name, and its permutation is written `permute(())`.

- A wrong number of entries raises `RuntimeError`.
- An entry out of range raises `IndexError`.
- A repeated axis raises `RuntimeError`. `-1` and `ndim - 1` are the same axis.

**`transpose(dim0, dim1)`** swaps two axes and keeps the others. `transpose(d, d)` returns a new view with the record unchanged. An axis out of range raises `IndexError`. On a 0-d tensor, where both arguments can only be 0 or -1, it returns a 0-d view.

**`mT`** is a property: the view with the last two axes swapped. A tensor with one axis raises `RuntimeError`. A 0-d tensor returns itself, which PyTorch also does, with a deprecation warning.

**`squeeze(dim=None)`** removes axes of size 1, each with its stride.

- `squeeze()` removes all of them.
- `squeeze(dim)` removes that axis if its size is 1. If its size is not 1, the result is a new view with the record unchanged. That is not an error.
- `squeeze((d0, d1, ...))` with a tuple or list does the same for each named axis. Naming an axis twice raises `RuntimeError`.
- An axis out of range raises `IndexError`.

**`unsqueeze(dim)`** inserts an axis of size 1 so that it is axis `dim` of the result. The result has `ndim + 1` axes, so `dim` runs over `[-(ndim + 1), ndim]`, and a negative `dim` counts from the end of the result: `unsqueeze(-1)` appends an axis. Out of range raises `IndexError`.

The address formula never uses the stride of the new axis, so any number would read correctly. PyTorch stores a definite one, and so does `dyad`:

$$
\text{stride of the new axis} =
\begin{cases}
\text{shape}[\text{dim}] \cdot \text{strides}[\text{dim}] & \text{if } \text{dim} < \text{ndim}, \\
1 & \text{if } \text{dim} = \text{ndim},
\end{cases}
$$

with `shape` and `strides` those of `self` and `dim` already made non-negative. This is the number of cells that the axis now following the new one spans. It is the stride the new axis would have if the tensor had been built with that shape in row-major order: a contiguous `(2, 3, 4)` tensor has strides `(12, 4, 1)`, `unsqueeze(1)` gives `(12, 12, 4, 1)`, and those are the contiguous strides of `(2, 1, 3, 4)`. Indexing with `None` uses the same rule.

## Example

`x` is the int64 tensor of shape `(2, 3, 4)` whose elements are `0` to `23` in row-major order: offset 0, strides `(12, 4, 1)`, and each element equals its storage position.

Take `p = x.permute(2, 0, 1)`.

1. **Shape.** Axis `k` of `p` is axis `dims[k]` of `x`, so the sizes are `(shape[2], shape[0], shape[1]) = (4, 2, 3)`.
2. **One element.** The index `(a, b, c)` of `p` gives `a` to axis 2 of `x`, `b` to axis 0, and `c` to axis 1. So `p[3, 1, 2]` is `x[1, 2, 3]`, the element at position $1 \cdot 12 + 2 \cdot 4 + 3 \cdot 1 = 23$.
3. **Strides.** These are yours to find. `p` has offset 0, and its address formula must give 23 for index `(3, 1, 2)` and the right cell for every other index. Write down the three strides of `p`, then the strides of the inverse rotation `x.permute(1, 2, 0)`, whose shape is `(3, 4, 2)`. The first public case checks both.

The rest of the lesson on the same `x`, with the strides again left to you:

| expression | shape |
|---|---|
| `x.transpose(0, 2)` | `(4, 3, 2)` |
| `x.mT` | `(2, 4, 3)` |
| `x.unsqueeze(0)` | `(1, 2, 3, 4)` |
| `x.unsqueeze(-1)` | `(2, 3, 4, 1)` |
| `x[:, :1].squeeze()` | `(2, 4)` |
| `x[:, :1].squeeze(1)` | `(2, 4)` |
| `x[:, :1].squeeze(0)` | `(2, 1, 4)` |

`x[:, :1]` has shape `(2, 1, 4)`. Its `squeeze(0)` names an axis of size 2, so nothing is removed.

A write shows that the view and `x` are one storage:

```python
p = x.permute(2, 0, 1)
p[3, 1, 2] = -1
x[1, 2, 3].item()   # -1
```

## Constraints

- Views are compared with PyTorch 2.15 exactly: shape, strides, offset, values, shared storage, and `_base`.
- Tests apply these operations to views, to tensors built with unusual strides and offsets, and in chains with indexing.
- Tensors have at most 6 axes and a few hundred elements.
- No NumPy and no PyTorch in your file.

## Why this matters

Model code permutes constantly. Attention turns `(B, T, H, D)` into `(B, H, T, D)` with one `transpose`. A linear layer multiplies by `W.mT`. Image code moves channels between the second and the last axis. In PyTorch each of these is free, a new record of a few integers, and the bill arrives later: the result is no longer in row-major order, so `view` may refuse it and a kernel that wants dense memory has to copy it first. The lessons on contiguity and on `view` are about that bill.

`unsqueeze` and `squeeze` are how shapes are lined up for broadcasting, and a bare `squeeze()` is a classic source of bugs: it also removes a batch axis that happens to have size 1.

After this lesson your library can change the shape of a tensor. `view` shows the same elements under a new shape without copying, by PyTorch's rule for when that is possible, and `reshape` copies only when it has to. `flatten` and `unflatten` are built on them. This lesson closes the shape group.

## What is already in your file

Four stubs are at the end of `Tensor`, and two helper stubs, `_infer_size` and `_view_strides`, at the end of the file. The helpers are a suggested split: the tests call only the methods. They use:

- `Tensor._make_view(shape, strides, offset)` and `clone()`, which returns a contiguous copy that owns its storage.
- `_contiguous_strides(shape)`, the row-major strides of a shape, in which a size of 0 counts as 1.
- `_unpack(args)`, `_normalize_dim(dim, ndim)`, and the constructor `Tensor(storage, shape)`.

Search the file for the comment line `# ---- dyad-view-reshape ----`: the stubs sit under it in two places.

## Mental model

A view under a new shape keeps the offset and needs strides for which the new shape, read in row-major order, visits the same cells in the same order as the old record. No cell moves, so such strides do not always exist.

- **Splitting an axis is always free.** An axis of size `n` and stride `s` is `n` positions `s` apart. Cut into axes of sizes `a` and `b` with `a * b == n`, it has strides `(b * s, s)`.
- **Merging two axes needs even spacing.** One axis has one stride, so its elements are evenly spaced in storage. Adjacent axes with sizes `(n0, n1)` and strides `(s0, s1)` merge only when the step from the end of one row to the start of the next equals the step inside a row: `s0 == n1 * s1`.
- **An axis of size 1 takes any stride.** Its only index is 0, so its stride is never used. That is why an old axis of size 1 never ends a chunk, and why, for a new one, the procedure below only fixes the number PyTorch gives it.

![Two views of a 3 by 4 tensor that are not contiguous: the cells of `x[:, ::2]` are evenly spaced, and those of `x[:, :2]` are not.](assets/chunks.svg)

The old axes therefore fall into **chunks**: runs of adjacent axes that could be merged into one. A chunk is `count` elements that lie `base` cells apart. A view exists when every chunk is used up exactly by new axes: a new axis may split a chunk and may not span two. A contiguous tensor is one chunk with base 1 and can always be viewed.

> [!CHECK `m = dd.tensor([[0, 1, 2], [3, 4, 5]]).permute(1, 0)` has shape `(3, 2)` and strides `(1, 3)`. It is not contiguous. Which of `m.view(3, 2, 1)`, `m.view(6)`, and `m.view(1, 3, 2)` raise?]
> Only `m.view(6)`. The axes of `m` are two chunks, because $1 \ne 2 \cdot 3$, and one axis of 6 would span both. The other two keep each chunk whole and add an axis of size 1, with strides `(1, 3, 3)` and `(3, 1, 3)`. The answer "all three, `m` is not contiguous" takes contiguity as required for a view. It is only sufficient.

## Specification

```python
class Tensor:
    def view(self, *shape): ...
    def reshape(self, *shape): ...
    def flatten(self, start_dim=0, end_dim=-1): ...
    def unflatten(self, dim, sizes): ...
```

### The shape argument

`view` and `reshape` take the new shape as separate ints or as one tuple or list. One entry may be `-1`. It is replaced by `numel()` divided by the product of the other entries. These raise `RuntimeError`:

- two entries of `-1`, or an entry below `-1`;
- a `-1` when the product of the others is 0 or does not divide `numel()`;
- no `-1` and a product that is not `numel()`.

### `view(*shape)`

Returns a view at the offset of `self`, made with `_make_view`: a new tensor object, also when the shape does not change. Its strides come from PyTorch's procedure, below. When it fails, `view` raises `RuntimeError`.

1. **No elements.** A tensor with `numel() == 0` can always be viewed. With the shape it already has, it keeps its strides. With another shape it gets `_contiguous_strides(shape)`.
2. **A 0-d tensor.** Every new axis has size 1 and gets stride 1.
3. **Otherwise** walk the old axes from the last to the first and collect chunks. Each finished chunk takes new axes, also from the last to the first.
   - A chunk starts at an old axis `d` with `base = strides[d]` and `count = shape[d]`.
   - It grows to the axis at its left, `d - 1`, when that axis has size 1 or when `strides[d - 1] == count * base`. `count` is then multiplied by the size of that axis. Otherwise the chunk is finished, and axis `d - 1` starts the next one.
   - A finished chunk starts with `covered = 1`. While a new axis is left, and `covered < count` or that axis has size 1, the axis gets the stride `covered * base` and `covered` is multiplied by its size. Afterwards `covered` must equal `count`, or there is no view.

### `reshape(*shape)`

Returns what `view(shape)` returns when a view exists. Otherwise it returns a copy: a tensor of the new shape over the storage of `self.clone()`, with `_base` `None`, offset 0, and contiguous strides. The shape errors are those of `view`.

### `flatten(start_dim=0, end_dim=-1)`

Merges the axes from `start_dim` through `end_dim` into one. Both go through `_normalize_dim`.

- When both name one axis, the result is `self` itself.
- Otherwise it is `reshape` to the shape with those axes replaced by the product of their sizes.
- `start_dim` after `end_dim` raises `RuntimeError`.
- A 0-d tensor returns `reshape(1)`. Its `start_dim` and `end_dim` are 0 or -1.

### `unflatten(dim, sizes)`

Returns `view` to the shape with axis `dim` replaced by `sizes`, a tuple or a list in which one entry may be `-1`. Sizes that cannot multiply to the size of the axis raise `RuntimeError`, as does a 0-d tensor. So do empty `sizes`, also on an axis of size 1. `dim` goes through `_normalize_dim`.

## Example

`x = dd.arange(24).view(2, 3, 4)` has strides `(12, 4, 1)`, and each element equals its storage position. `t = x.transpose(0, 1)` has shape `(3, 2, 4)` and strides `(4, 12, 1)`.

**The chunks of `t`**, from the last axis:

1. **Axis 2** starts a chunk: base 1, count 4. Axis 1 has stride 12, not $4 \cdot 1$, so the chunk is finished.
2. **Axis 1** starts the next: base 12, count 2. Axis 0 has stride 4, not $2 \cdot 12$. Finished.
3. **Axis 0** is the last chunk: 3 elements, 4 apart.

**`t.view(3, 2, 2, 2)`.** The first chunk takes the last new axis, with stride $1 \cdot 1 = 1$ and `covered` 2, and then the one before it, with stride $2 \cdot 1 = 2$ and `covered` 4, which is its count. The second chunk takes the new axis of size 2 with stride 12, and the third takes the axis of size 3 with stride 4. The view has strides `(4, 12, 2, 1)`.

**`t.view(3, 8)`.** The first chunk takes the last new axis, of size 8, with stride 1. `covered` is 8 and its count is 4, so there is no view.

**`t.reshape(3, 8)`** copies: strides `(8, 1)` over a new storage, and a first row of `[0, 1, 2, 3, 12, 13, 14, 15]`. `t.reshape(3, 2, 2, 2)` is the view above.

**Yours to work out** before the first public case compares them with PyTorch's.

| tensor | shape | strides | call | result |
|---|---|---|---|---|
| `x[:, :, ::2]` | `(2, 3, 2)` | `(12, 4, 2)` | `view(6, 2)` | strides `(4, 2)` |
| `x[:, :, ::2]` | | | `view(12)` | ? |
| `x[:, ::2]` | `(2, 2, 4)` | `(12, 8, 1)` | `view(2, 8)` | ? |
| `x[:, ::2]` | | | `view(2, 2, 2, 2)` | ? |
| `t` | `(3, 2, 4)` | `(4, 12, 1)` | `flatten(1, 2)` | ? |

## Constraints

- Results are compared with PyTorch 2.15 exactly: shape, strides, offset, contiguity, values, shared storage, and `_base`. `view` raises where PyTorch's does, and `reshape` returns a view where PyTorch's does.
- Tests view tensors laid directly over a storage with unusual strides, strides of 0, and axes of size 1 in every position.
- On a device that counts calls, a view runs no kernel and a `reshape` that copies is one `copy` call.
- Sizes are ints. Tensors have at most 6 axes and a few hundred elements.
- No NumPy and no PyTorch in your file.

## Why this matters

Attention code splits the last axis of a `(B, T, H * D)` tensor into `H` heads of size `D` with `x.view(B, T, H, D)` and moves the heads forward with `transpose(1, 2)`. Both are free. Merging the heads back is not: the two axes to merge are now separate chunks, `view` raises, and the code says `contiguous().view(...)` or `reshape(...)`. Either one copies.

`reshape` hides that cost, and with it whether a write through its result reaches its input.

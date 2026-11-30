After this lesson your library joins tensors and cuts them apart. `dd.cat` and `dd.stack` build one tensor from several, and `split`, `chunk`, and `unbind` return the parts of one tensor. Joining has to copy, because the inputs lie in different storages. Cutting copies nothing. This lesson is in the computing group.

## What is already in your file

- Basic indexing: `x[:, a:b]` and `x[:, i]` are views. `unsqueeze(dim)` is a view with a new axis of size 1.
- `zeros(shape, dtype=..., device=...)`, the kernel `copy(dst, src)`, which casts to the dtype of `dst`, and `_operand()`.
- `result_type(*tensors)`, `_common_device(*tensors)`, and the given `_normalize_dim(dim, ndim)`, `_is_int(value)`, and `_check_tensor_list(tensors, name)`.
- Python's `operator.index`, already imported in the file, to extract an integer from an entry that `_is_int` accepts or from a list of split sizes.

Search the file for the comment line `# ---- dyad-join-split ----`: the stubs sit under it in two places.

## Mental model

**Joining copies, once per input.** A view is one offset and one set of strides over one storage. Two inputs have two storages, so no record covers the elements of both, and the result gets a storage of its own. Along `dim` each input has its block of the result, `out[:, start:stop]` for `dim = 1`, and that block is a view of the result. One `copy` kernel call with the block as `dst` and the input as `src` fills it. The kernel walks both records by their strides, so neither has to be contiguous.

**The dtype is promoted.** The result has the dtype `result_type` gives for all the inputs, as if they were added. `copy` casts while it copies, so no input is converted beforehand.

**`stack` is `cat` along an axis that does not exist yet.** Give every input the new axis with size 1, which `unsqueeze(dim)` does as a view, and join along it. Inputs with `n` axes have `n + 1` places for the new axis.

**Cutting is slicing.** A piece along `dim` is `x[:, start:stop]`: the storage of `x`, a larger offset, the same strides. `split`, `chunk`, and `unbind` return a tuple of such views, and a write to a piece is a write to `x`.

![`cat` copies each input into its block of a new storage. The pieces of `split` are ranges of the storage of `x`, and nothing is copied.](assets/copy-and-views.svg)

**`chunk` fixes the size of a piece, not the count.** `x.chunk(k)` on an axis of `n` elements cuts pieces of size $\lceil n / k \rceil$ until the axis is used up.

> [!CHECK `x` has 7 rows. How many pieces does `x.chunk(5)` return, and how many rows has each?]
> Four, with 2, 2, 2, and 1 rows. The size is $\lceil 7 / 5 \rceil = 2$, and four pieces of that size use up the axis. Five pieces with 2, 2, 1, 1, and 1 rows would also cover it, but that is not the rule.

## Specification

```python
def cat(tensors, dim=0): ...
def stack(tensors, dim=0): ...

class Tensor:
    def split(self, split_size, dim=0): ...
    def chunk(self, chunks, dim=0): ...
    def unbind(self, dim=0): ...
```

In all five, `dim` may be negative, a `dim` that `_is_int` refuses raises `TypeError`, and a `dim` out of range raises `IndexError`.

**`cat(tensors, dim=0)`** joins the tensors of a list or a tuple along axis `dim`. They have the same number of axes, at least one, and the same size on every axis other than `dim`. The result has the sum of their sizes on `dim`, the dtype `result_type(*tensors)`, and their device. It is a new contiguous tensor that owns its storage, with `_version` 0, also when there is one input. Each input is copied into its block by one `copy` call.

PyTorch keeps one rule from the time when its only empty tensor had the shape `(0,)`: an input of that shape is left out, whatever the shapes of the others. It still counts for the dtype. When every input has that shape, the result has shape `(0,)` and `dim` is not checked against a range: `cat([e, e], 5)` returns shape `(0,)`.

`cat` raises `TypeError` when `tensors` is not a list or a tuple of tensors (`_check_tensor_list`) or `dim` is not an int, `ValueError` for an empty list, and `RuntimeError` for a 0-d tensor, for inputs that differ in the number of axes or in any size off `dim`, and for inputs on different devices.

**`stack(tensors, dim=0)`** joins tensors of one shape, 0-d included, along a new axis. The result has one axis more than the inputs, of size `len(tensors)` at `dim`, and input `i` is slice `i` along it. `dim` is in `[-(n + 1), n]` for inputs with `n` axes. The dtype, the device, and the copying are those of `cat`. It raises `TypeError` for bad `tensors` or `dim`, and `RuntimeError` for an empty list and for inputs whose shapes differ.

**`split(split_size, dim=0)`** returns a tuple of views that cover axis `dim` in order.

- With an int `s` (accepted by `_is_int`), every piece has size `s` on `dim`, except the last, which holds what is left. An axis of size 0 gives one empty piece.
- With a list or a tuple of ints (each converted with `operator.index`), piece `i` has the size given at `i`, every entry is non-negative, and the sizes sum to the size of the axis.

Each piece is a new tensor object over the storage of `self`, with the root as `_base`, also when one piece covers the whole axis. `split` raises `TypeError` when `split_size` is neither an int nor a list or tuple of ints, and `RuntimeError` for a 0-d tensor, for an int below 0, for 0 when the axis has elements, for a negative entry in a list, and for sizes with another sum.

**`chunk(chunks, dim=0)`** returns the pieces of `split` with the size $\lceil n / \text{chunks} \rceil$, where `n` is the size of the axis. An axis of size 0 gives `chunks` empty pieces. It raises `TypeError` when `_is_int` refuses `chunks`, and `RuntimeError` for a 0-d tensor and for `chunks` below 1.

**`unbind(dim=0)`** returns a tuple of `shape[dim]` views with axis `dim` removed: `x.unbind(1)[j]` is `x[:, j]`. A 0-d tensor raises `IndexError`.

## Example

```python
a = dd.arange(6).view(2, 3)              # int64
b = dd.tensor([[6.5, 7.5, 8.5]])         # float32, shape (1, 3)
c = dd.cat([a, b])
```

`result_type(a, b)` is float32, and the result has 2 + 1 rows: `out = dd.zeros(3, 3)`. The block of `a` is `out[0:2]`, with offset 0, and the block of `b` is `out[2:3]`, with offset 6. Two `copy` calls fill them, and the first casts integers to floats. `c` is `[[0.0, 1.0, 2.0], [3.0, 4.0, 5.0], [6.5, 7.5, 8.5]]`.

In `dd.cat([a, a], 1)` the result has shape `(2, 6)`, and the block of the second input is `out[:, 3:6]`: offset 3, shape `(2, 3)`, strides `(6, 1)`. That view is not contiguous, and the kernel fills it all the same.

With `x = dd.arange(14).view(7, 2)`:

| expression | result |
|---|---|
| `dd.stack([a, a + 10])` | shape `(2, 2, 3)`: `[[[0, 1, 2], [3, 4, 5]], [[10, 11, 12], [13, 14, 15]]]` |
| `dd.stack([a, a + 10], 2)` | shape `(2, 3, 2)`: `[[[0, 10], [1, 11], [2, 12]], [[3, 13], [4, 14], [5, 15]]]` |
| `x.split(3)` | shapes `(3, 2)`, `(3, 2)`, `(1, 2)` at offsets 0, 6, 12 |
| `x.split([1, 6])` | shapes `(1, 2)`, `(6, 2)` at offsets 0, 2 |
| `x.unbind(1)` | two views of shape `(7,)` with strides `(2,)`, at offsets 0 and 1 |
| `x.chunk(3)` | ? |
| `x.split(1, 1)` | ? |
| `dd.stack([a, a + 10], 1)` | ? |
| `dd.cat([a, dd.zeros(0), a])` | ? |

## Constraints

- A joined result is compared with PyTorch 2.15 exactly, on shape, dtype, and values, and must own a contiguous storage of exactly its elements. Each piece is compared on shape, strides, offset, values, shared storage, and `_base`.
- The inputs have every dtype, are strided, expanded, and offset, and some have a size of 0.
- On a device that counts calls, joining inputs that have elements makes one `copy` call per input, no other kernel call, and no single-element read or write. `split`, `chunk`, and `unbind` make no call to the device at all. The tests also run on a device with opaque buffers.
- No NumPy and no PyTorch in your file.

## Why this matters

A recurrent network produces one tensor per time step, and `stack` along a new time axis makes one tensor of them. The last lesson of this module does that with its logits. PyTorch's data loader builds a batch the same way: its `collate_tensor_fn` returns `torch.stack(batch, 0, out=out)`.

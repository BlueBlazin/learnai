After this lesson your library can tell when writing through a tensor is unsafe: when two of the tensor's own elements are one cell, and when the input of an operation shares cells with its output. You write the three checks PyTorch runs before it writes in place. The next lesson, In-Place Operations, calls them. This lesson is in the computing group.

## What is already in your file

- The record of a tensor: `shape`, `_strides`, `_offset`, `_storage`, and `numel()`.
- `expand`, which gives a broadcast axis the stride 0, and `x[i, j] = number`, which writes one cell.

The three stubs are module functions under the comment line `# ---- dyad-overlap ----`, after `where`.

## Mental model

Your library can already show both hazards, one cell at a time.

**One cell under two elements.** An expanded tensor has more elements than cells:

```python
e = dd.tensor([1.0, 2.0, 3.0]).expand(2, 3)    # strides (0, 1)
e[0, 1] = 9.0
e.tolist()                                     # [[1.0, 9.0, 3.0], [1.0, 9.0, 3.0]]
```

A kernel that adds 1 to every element of `e` would add 2 to every cell. This is **internal overlap**.

**An input under the output.** Add `src` to `dst` element by element, where both are views of one storage:

```python
v = dd.tensor([1.0, 2.0, 3.0, 4.0])
dst, src = v[1:], v[:-1]
for i in range(3):
    dst[i] = dst[i].item() + src[i].item()
v.tolist()                                     # [1.0, 3.0, 6.0, 10.0]
```

The sums of the original values are `[3.0, 5.0, 7.0]`. The loop wrote cell 1 and then read it as `src[1]`. This is **partial overlap**.

![Left: the six elements of `e` are three cells. Right: `v[1:]` and `v[:-1]` share cells 1 and 2.](assets/overlap-cases.svg)

Whether two records share a cell is, in general, a question about every cell they cover. PyTorch does not visit cells before an operation. It reads the records, decides the cases that the records settle, and lets the rest through as too hard.

**Non-overlapping and dense.** The case the records settle is a tensor whose elements are exactly the `numel()` cells from its offset on, each cell under one element. Then the tensor is a block, and two blocks overlap when their ranges do.

The test reads the shape and the strides. Leave out every axis of size 1. Take the other axes in order of their strides, smallest first. The first stride must be 1, and each later stride must be the previous stride times the previous size. It is the contiguity test with the axes sorted by stride and not taken from the right, so a permuted contiguous tensor passes.

For `x = dd.arange(12).view(3, 4)`:

- `x.mT` has shape `(4, 3)` and strides `(1, 4)`. The smallest stride is 1, on the axis of size 4. The next is 4, which is $1 \cdot 4$. The tensor is dense and covers cells 0 to 11.
- `x[:, 1:3]` has shape `(3, 2)` and strides `(4, 1)`. The smallest stride is 1, on the axis of size 2. The next is 4, which is not $1 \cdot 2$. The tensor is not dense: after every two cells comes a gap of two.

> [!CHECK Which of `x[1]`, `x[:, 0]`, `x[:1]`, and `x[0].expand(2, 4)` are non-overlapping and dense?]
> `x[1]` and `x[:1]`. `x[1]` is the cells 4 to 7 with stride 1. `x[:1]` has shape `(1, 4)` and strides `(4, 1)`: the axis of size 1 is left out, and its stride of 4 is never used. `x[:, 0]` has one axis with stride 4, so it skips cells. The expanded tensor has stride 0 on an axis of size 2. Dense asks for more than "no cell twice", which `x[:, 0]` satisfies, and for less than contiguous: `x.mT` is dense.

**Internal overlap** has three answers. A dense tensor has none. A tensor with stride 0 on an axis of size 2 or more has it for certain, and the check raises. Everything else is too hard and passes: `dd.arange(6).unfold(0, 3, 1)` has strides `(1, 1)` and its windows share cells, and PyTorch writes into it without complaint.

**Partial overlap** of an output `dst` and an input `src` is decided in this order:

1. The two are over different storages, or one of them has no elements. There is no overlap.
2. One of them is not dense. The question is too hard, and the pair passes.
3. Both are blocks, each the `numel()` cells from its `_offset` on.
   - When the two blocks are equal, the pair passes if the two strides tuples are equal: element `i` of each is then the same cell, and it is read before it is written. It is refused if they differ, as for `x` and `x.mT`.
   - When the blocks differ, the pair is refused if they share a cell.

Step 2 lets real overlap through: `v[2::2]` and `v[:-2:2]` share cells and pass. Step 3 compares strides tuples and nothing else, so it also refuses a harmless pair: `row = dd.arange(3.0).view(1, 3)` has strides `(3, 1)`, `row[0]` has `(1,)`, and the two are refused although element `i` of each is cell `i`.

## Specification

```python
def _is_non_overlapping_and_dense(t): ...
def _check_no_internal_overlap(t): ...
def _check_no_partial_overlap(dst, src): ...
```

Keep the three names. The lessons In-Place Operations and Writing with Index Tensors call the two checks.

**`_is_non_overlapping_and_dense(t)`** returns `True` or `False` by the test above. A 0-d tensor is dense. For a tensor with no elements PyTorch answers `True` whatever the strides are, and the tests pass no such tensor to this function or to `_check_no_internal_overlap`.

**`_check_no_internal_overlap(t)`** raises `RuntimeError` when an axis of size 2 or more has stride 0, and returns `None` for every other tensor. PyTorch's message is "unsupported operation: more than one element of the written-to tensor refers to a single memory location. Please clone() the tensor before performing the operation."

**`_check_no_partial_overlap(dst, src)`** raises `RuntimeError` when the three steps above refuse the pair, and returns `None` otherwise. Passing one tensor as both arguments is fine. PyTorch's message is "unsupported operation: some elements of the input tensor and the written-to tensor refer to a single memory location. Please clone() the tensor before performing the operation."

The checks read records and nothing else. They change nothing, call no device function, and take the same time for a tensor of a million elements as for one of four.

## Example

With `x` as above, `v = dd.arange(6.0)`, and `row = dd.arange(3.0).view(1, 3)`:

| tensor | strides | dense | internal check |
|---|---|---|---|
| `x.mT` | `(1, 4)` | `True` | passes |
| `x[::2]` | `(8, 1)` | `False` | passes |
| `x[0].expand(2, 4)` | `(0, 1)` | `False` | raises |
| `x[0].unfold(0, 2, 1)` | `(1, 1)` | `False` | passes |

| `dst`, `src` | blocks | partial check |
|---|---|---|
| `v[1:]`, `v[:-1]` | cells 1 to 5, cells 0 to 4 | raises |
| `v[:3]`, `v[3:]` | cells 0 to 2, cells 3 to 5 | passes |
| `x`, `x.mT` | both cells 0 to 11, strides `(4, 1)` and `(1, 4)` | raises |
| `x`, `x[:]` | both cells 0 to 11, both strides `(4, 1)` | passes |
| `v`, `v[2]` | cells 0 to 5, cell 2 | raises |
| `v[::2]`, `v[1::2]` | neither is dense | passes |
| `x[1:]`, `x[:2]` | ? | ? |
| `x[1]`, `x[:, 1]` | ? | ? |

## Constraints

- Each answer is compared with what PyTorch 2.15 decides for a tensor with the same shape, strides, and offset: whether the tensor counts as dense, whether an in-place add to it is refused, and whether `dst.copy_(src)` is refused. Only the exception type is checked.
- The tensors are views of every kind, records built directly with unusual strides and offsets, and tensors on a device whose buffers cannot be indexed.
- One case passes records of $10^{12}$ elements laid over a small storage. A check that visits cells does not finish it. For those records, and for pairs of two shapes, PyTorch cannot be asked, and the expected answer is the rule above.
- No NumPy and no PyTorch in your file.

## Why this matters

PyTorch's elementwise iterator runs these checks before every operation that writes into an existing tensor: the in-place methods, and any function called with `out=`. For each output it asserts no internal overlap, and for each output and input pair it asserts no partial overlap.

The limits are part of the design. A dense tensor's flag is computed once, when its shape and strides are set, so the checks cost a few comparisons per call. The price is the "too hard" answer. PyTorch's documentation of `as_strided` says of a view whose elements share memory that in-place operations on it are "undefined (and might not throw runtime errors)", and the remedy is left to the caller: `clone()` first.

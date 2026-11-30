After this lesson your library can tell when writing through a tensor is unsafe: when two of the tensor's own elements are one cell, and when the input of an operation shares cells with its output. You write the three checks PyTorch runs before it writes in place. The next lesson, In-Place Operations, calls them. This lesson is in the computing group.

## What is already in your file

- The record of a tensor: `shape`, `_strides`, `_offset`, `_storage`, and `numel()`.
- `expand`, which gives a broadcast axis the stride 0, and `x[i, j] = number`, which writes one cell.

Search the file for the comment line `# ---- dyad-overlap ----`: the stubs sit under it in one place.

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

**A record does not list its cells.** Whether two records share a cell is a question about every cell they cover, and answering it that way costs as much as the operation it guards. PyTorch reads the records, decides the cases that the records settle, and lets the rest through as too hard.

**The layout a record settles is a block.** A tensor is *non-overlapping and dense* when its elements are exactly the `numel()` cells from its offset on, each cell under one element. The order in which the elements visit the cells plays no part. For `x = dd.arange(12).view(3, 4)`, `x.mT` covers the cells 0 to 11, each once: it is dense, and it is not contiguous. `x[:, 1:3]` covers the cells 1, 2, 5, 6, 9, 10. After every two cells comes a gap, and it is not dense.

> [!CHECK Which of `x[1]`, `x[:, 0]`, `x[:1]`, and `x[0].expand(2, 4)` are non-overlapping and dense?]
> `x[1]` and `x[:1]`. `x[1]` is the cells 4 to 7. `x[:1]` is the cells 0 to 3: its axis of size 1 has the stride 4, which is never used. `x[:, 0]` is the cells 0, 4, 8, with gaps between them. The expanded tensor shows the cells 0 to 3 twice. Dense asks for more than "no cell twice", which `x[:, 0]` satisfies, and for less than contiguous.

**Internal overlap asks whether two elements of the output are one cell.** A block answers no. A stride of 0 on an axis of two or more elements answers yes, and it is the one proof of sharing that a record shows at no cost. Every other tensor is too hard and passes: `dd.arange(6).unfold(0, 3, 1)` has strides `(1, 1)`, its windows share cells, and PyTorch writes into it without complaint.

**Partial overlap asks whether an input lies under the output.** It is decided only for two blocks of one storage, because two blocks are two ranges of cells, and ranges are compared with four numbers. Blocks that share some of their cells are refused. Blocks that are the same range are harmless when element `i` of each is the same cell: a kernel reads a cell before it writes it. PyTorch takes that from the strides. Equal strides tuples pass, and different ones are refused, as for `x` and `x.mT`.

**The checks err in both directions, for one reason: they must cost a few comparisons.** They are permissive where a record does not decide. For `v = dd.arange(6.0)`, `v[2::2]` and `v[:-2:2]` are not blocks, share cell 2, and pass. They are conservative where a shortcut decides. `row = dd.arange(3.0).view(1, 3)` has strides `(3, 1)` and `row[0]` has `(1,)`, so the pair is refused although element `i` of each is cell `i`. A refusal costs the caller a `clone()`, and a pass promises nothing.

## Specification

```python
def _is_non_overlapping_and_dense(t): ...
def _check_no_internal_overlap(t): ...
def _check_no_partial_overlap(dst, src): ...
```

Keep the three names. The lessons In-Place Operations and Writing with Index Tensors call the two checks.

**`_is_non_overlapping_and_dense(t)`** returns `True` or `False` from the shape and the strides:

- A tensor with no elements is dense whatever its strides are, as in PyTorch.
- Otherwise leave out every axis of size 1 and take the others in order of their strides, smallest first. The first stride must be 1, and each later stride must be the previous stride times the previous size. When no axis is left, as for a 0-d tensor, the answer is `True`.

**`_check_no_internal_overlap(t)`** raises `RuntimeError` when `t` has elements and an axis of size 2 or more has stride 0. For every other tensor it returns `None`.

**`_check_no_partial_overlap(dst, src)`** decides in this order, and returns `None` where it does not raise `RuntimeError`:

1. The two are over different storages, or one of them has no elements: the pair passes.
2. One of them is not dense: the pair passes.
3. Both are blocks, each the `numel()` cells from its `_offset` on. Equal blocks pass when the two strides tuples are equal and are refused when they differ, whatever the shapes are. Different blocks are refused when they share a cell.

Passing one tensor as both arguments is fine. PyTorch's two messages end "Please clone() the tensor before performing the operation."

The checks read records and nothing else. They change nothing, call no device function, and take the same time for a tensor of a million elements as for one of four.

## Example

The dense test on `x.mT`, with shape `(4, 3)` and strides `(1, 4)`: in order of stride the axes are (stride 1, size 4) and (stride 4, size 3). The first stride is 1, and the next must be $1 \cdot 4$: dense. On `x[:, 1:3]`, with shape `(3, 2)` and strides `(4, 1)`: (stride 1, size 2), then (stride 4, size 3). The next stride must be $1 \cdot 2$ and is 4: not dense.

With `x`, `v`, and `row` as above:

| tensor | strides | dense | internal check |
|---|---|---|---|
| `x.mT` | `(1, 4)` | `True` | passes |
| `x[::2]` | `(8, 1)` | `False` | passes |
| `x[0].expand(2, 4)` | `(0, 1)` | `False` | raises |
| `x[0].unfold(0, 2, 1)` | `(1, 1)` | `False` | passes |
| `x[:1].expand(0, 4)` | `(0, 1)` | `True` | passes |

| `dst`, `src` | blocks | partial check |
|---|---|---|
| `v[1:]`, `v[:-1]` | cells 1 to 5, cells 0 to 4 | raises |
| `v[:3]`, `v[3:]` | cells 0 to 2, cells 3 to 5 | passes |
| `x`, `x.mT` | both cells 0 to 11, strides `(4, 1)` and `(1, 4)` | raises |
| `x`, `x[:]` | both cells 0 to 11, both strides `(4, 1)` | passes |
| `v`, `v[2]` | cells 0 to 5, cell 2 | raises |
| `v[::2]`, `v[1::2]` | neither is dense | passes |
| `v.view(6, 1)`, `v.view(6, 1).mT` | both cells 0 to 5, both strides `(1, 1)` | passes |
| `x[1:]`, `x[:2]` | ? | ? |
| `x[1]`, `x[:, 1]` | ? | ? |

## Constraints

- Each answer is compared with what PyTorch 2.15 decides for a tensor with the same shape, strides, and offset: whether the tensor counts as dense, whether an in-place add to it is refused, and whether `dst.copy_(src)` is refused. Only the exception type is checked.
- The tensors are views of every kind, records built directly with unusual strides and offsets, and tensors on a device whose buffers cannot be indexed.
- One case passes records of $10^{12}$ elements over a small storage and stops a check after 20,000 executed lines of Python. For those records, and for pairs of two shapes, PyTorch cannot be asked, and the expected answer is the rule above.
- No NumPy and no PyTorch in your file.

## Why this matters

PyTorch's elementwise iterator runs these checks before every operation that writes into an existing tensor: the in-place methods, and any function called with `out=`. For each output it asserts no internal overlap, and for each output and input pair it asserts no partial overlap.

PyTorch's documentation of `as_strided` says of a view whose elements share memory that in-place operations on it are "undefined (and might not throw runtime errors)". The remedy is left to the caller: `clone()` first.

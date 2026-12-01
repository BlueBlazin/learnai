After this lesson your device has its first kernel, `fill`, and the loop that every kernel of the library runs on: `strided_positions(view)`, which yields the storage positions of a view's elements in row-major order. This lesson is in the memory group.

## What is already in your file

This lesson uses the kernel half of the device contract, which the first lesson told you to skip. Read it now:

- **`View`**, a named tuple `(buffer, offset, shape, strides)`. It is what a kernel receives for each operand: a buffer of the device and the record that says which of its cells the operand covers.
- **The docstring of `Device`** and of its kernel `fill(dst, value)`. A kernel is one loop over storage. It writes into the destination it was given, allocates nothing, and returns nothing. The other kernels belong to later lessons.
- **`_PYTHON_TYPE`**, the cast by typecode that your `write` applies.

Nothing in your front end calls `fill` yet. The next lesson's `full` is its first caller, and the tests of this lesson call both stubs directly.

Search the file for the comment line `# ---- dyad-strided-loop ----`: the stubs sit under it in two places.

## Mental model

A view that is not contiguous still has a row-major order: `v[0, 0]`, `v[0, 1]`, and so on, with the last index fastest. A kernel has to visit the cells of its operands in that order. Evaluating the address formula for every index costs one multiplication per axis per element. The standard loop is cheaper, and it is the loop of an **odometer**.

Keep one index per axis, all zero, and one running position that starts at the offset. To move to the next element:

1. **Advance** the last axis: add 1 to its index and add its stride to the position.
2. If the index is below the size of its axis, the position is the next element.
3. Otherwise the wheel has gone all the way round. **Reset** it: set the index to 0 and subtract `size * stride` from the position, which takes back every step this axis made since it was last 0. Then **carry**: advance the axis to its left the same way, and test that axis the same way.
4. When the carry leaves axis 0, every element has been visited.

Between moves the position always equals `offset + sum(index[d] * strides[d])`. Each move changes one index by 1 and the position by one stride, so the address formula is maintained without being evaluated.

![The odometer walks a view `v` with offset 1, shape `(2, 3)`, and strides `(2, 4)` over a storage of twelve cells.](assets/odometer.svg)

![Step the coordinate odometer across contiguous, transposed, sliced, and broadcast views to trace each advance, reset, and carry.](interactive:odometer-loop)

Three kinds of record are worth holding against this description. A stride of 0 needs no special case: the wheel turns and the position stays. An axis of size 1 needs none either: it resets every time it is advanced. A shape with a 0 in it has no elements at all, and the walk above would visit the offset before looking at any size, so that case is tested first.

> [!CHECK A view has offset 2, shape `(2, 2, 3)`, and strides `(1, 6, 2)`. The odometer is at index `(0, 1, 2)`, position 12. What is the next position?]
> 3, at index `(1, 0, 0)`. The last axis advances to 14 and is at its size, so it resets, $14 - 3 \cdot 2 = 8$, and carries. Axis 1 advances to $8 + 6 = 14$ and is at its size too, so it resets, $14 - 2 \cdot 6 = 2$, and carries. Axis 0 advances to $2 + 1 = 3$. A reset takes back the stride of the axis that overflowed, times that axis's own size. Using the neighbor's size or stride gives the right answer whenever two adjacent axes happen to match, which is why the tests use a different size on every axis.

## Specification

### The positions of a view

```python
def strided_positions(view): ...
```

`strided_positions(view)` returns an iterable, in practice a generator, of the storage position of every element of `view` in row-major order. `view` is a `View` whose shape and strides are tuples, and its buffer is not used. Strides are 0 or more.

- A shape with a 0 in it yields nothing.
- A 0-d view yields its offset, once.
- With a stride of 0 the same position is yielded more than once: one position per index, whatever the strides.

The tests compare the positions and their order with the address formula. They do not look at how you produce them. Write the odometer. The kernels of every later lesson call this function for each of their operands, so keep its name and meaning.

### The first kernel

```python
class PythonDevice(Device):
    def fill(self, dst, value): ...
```

`fill(dst, value)` sets every element of the view `dst` to the Python scalar `value`, cast to the dtype of the buffer the way `write` casts: `2.7` fills an int64 buffer with `2`, and `0.1` fills a bool buffer with `True`. It changes only the cells that `dst` covers, changes nothing when `dst` has no elements, and returns `None`. A buffer of the python device is an `array.array`, and a kernel is the one place that may index it.

## Example

`x` is the int64 tensor of shape `(3, 4)` whose elements are `0` to `11` in row-major order, so each element equals its storage position.

```python
x = dd.tensor([[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]])
v = x[:, 1::2].permute(1, 0)
v.shape, v.stride(), v.storage_offset()   # (2, 3), (2, 4), 1
v.tolist()                                # [[1, 5, 9], [3, 7, 11]]
```

**The positions of `v`**, with the odometer. This `v` is the view of Figure 1, which shows each move:

1. **Start.** Index `(0, 0)`, position 1, the offset.
2. **Advance the last axis** twice: positions $1 + 4 = 5$ and $5 + 4 = 9$, at indices `(0, 1)` and `(0, 2)`.
3. **Overflow.** The next advance gives index 3, the size of the axis, and position 13. That is not an element, and the storage has no cell 13.
4. **Reset and carry.** The reset takes back three steps of 4: $13 - 3 \cdot 4 = 1$. The carry advances axis 0 by its stride: $1 + 2 = 3$. Axis 0 is at index 1, below its size 2, so position 3 is the next element, `v[1, 0]`.
5. **Advance the last axis** twice: positions 7 and 11.
6. **End.** The next advance overflows again. The reset gives $15 - 12 = 3$, and the carry takes axis 0 to position 5 and index 2, its size. Axis 0 resets, and there is no axis left to carry into.

```python
record = dd.View(x._storage.buffer, 1, (2, 3), (2, 4))    # the View of v
list(dd.strided_positions(record))                        # [1, 5, 9, 3, 7, 11]
```

**The kernel.** `fill` walks those positions and writes each one:

```python
x._storage.device.fill(record, -1)
x.tolist()      # [[0, -1, 2, -1], [4, -1, 6, -1], [8, -1, 10, -1]]
```

Six of the twelve cells changed, and `x` reads them at once, because the kernel wrote the storage that `x` and `v` share.

More records, without the steps:

| offset | shape | strides | positions |
|---|---|---|---|
| 4 | `(2, 3)` | `(0, 1)` | `4, 5, 6, 4, 5, 6` |
| 2 | `(3, 1, 2)` | `(4, 9, 1)` | `2, 3, 6, 7, 10, 11` |
| 7 | `()` | `()` | `7` |
| 3 | `(2, 0)` | `(4, 1)` | none |

In the first row axis 0 has stride 0, so its two indices are the same three cells. In the second the axis of size 1 has a stride of 9 that never moves the position.

## Constraints

- Tests call `strided_positions` and `fill` directly with `View` records that have unusual strides and offsets, strides of 0, sizes of 1 and 0, and no axes. Views have at most 4 axes and a few hundred elements.
- After a `fill` the whole buffer is compared with PyTorch 2.15, cell for cell, so a write outside the view shows.
- Fill values are Python bools, ints, and finite floats.
- No NumPy and no PyTorch in your file.

## Why this matters

The loop you write here is the loop under every operator. PyTorch's elementwise operators, reductions, and copies all walk their operands by strides through one shared iterator, which also reorders and merges axes to make the inner loop long and dense. That iterator is why `x.transpose(0, 1) + y` works without first copying the transposed tensor into row-major order.

In `dyad`, each later kernel (the copy, the elementwise operators, the reductions) is `strided_positions` over two or three views at once.

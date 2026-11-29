After this lesson your library can tell whether a tensor is laid out in row-major order, copy any view into a new storage with `clone()` and `contiguous()`, and make tensors with `zeros`, `ones`, `full`, and `arange`. The copy is the first loop over storage in the library, and it runs inside the device. This is lesson 4 of 16, in the memory group.

## What is already in your file

This is the lesson that uses the kernel half of the device contract, which lesson 1 told you to skip. Read it now:

- **`View`**, a named tuple `(buffer, offset, shape, strides)`. It is what a kernel receives for each operand: a buffer of the device and the record that says which of its cells the operand covers.
- **The docstring of `Device`** and the docstrings of its kernels `fill(dst, value)` and `copy(dst, src)`. A kernel is one loop over storage. It writes into the destination it was given, allocates nothing, and returns nothing. Every `View` passed to one kernel call has the same shape. The other kernels belong to later lessons.
- **`Tensor._operand()`**, given with this lesson, returns the `View` of a tensor: its storage's buffer and its own offset, shape, and strides.
- **`_PYTHON_TYPE`**, the cast by typecode that your `write` of lesson 1 applies.

Also used: `_unpack(args)`, `_scalar_dtype(value)`, `_find_device(spec)`, `Storage(device, dtype, size=n)`, which allocates `n` zeros, and `dd.tensor`.

Two more factories are given complete, `rand(*size, generator=g)` and `randn(*size, generator=g)`. They draw their elements in row-major order from `g`, a seeded `random.Random` that the caller passes, and later lessons use them.

The stubs stand under comment lines `# ---- dyad-contiguity ----`: `fill` and `copy` in `PythonDevice`, three methods at the end of `Tensor`, and `strided_positions` and the four factories among the module functions.

## Mental model

### Contiguity

A tensor is **contiguous** when walking its elements in row-major order, last index fastest, visits the storage positions offset, offset + 1, offset + 2, and so on. Its elements then fill one unbroken block of `numel()` cells in order. A device can treat such a tensor as a plain array, and that is why the property has a name and a test.

The test follows from the address formula. Going from one element to the next along the last axis must move 1 cell, so the last stride is 1. Going one step along any other axis must skip exactly the block of elements that the axes to its right span, so its stride is the product of their sizes. Those are the contiguous strides of lesson 1, with two refinements that PyTorch makes and `dyad` copies:

- An **axis of size 1** is skipped. Its index is always 0, its stride is never used, and no value of that stride changes which cells are visited.
- A tensor with **no elements** is contiguous, whatever its strides.

The offset plays no part. `x[1:]` starts at cell 4 of a 3 by 4 tensor and is contiguous.

### The strided loop

A view that is not contiguous still has a row-major order, and a kernel has to produce it: the copy of a view `v` must receive the elements of `v` in the order `v[0, 0]`, `v[0, 1]`, and so on. Evaluating the address formula for every index costs one multiplication per axis per element. The standard loop is cheaper, and it is the loop of an **odometer**.

Keep one index per axis, all zero, and one running position that starts at the offset. To move to the next element:

1. **Advance** the last axis: add 1 to its index and add its stride to the position.
2. If the index is below the size of its axis, the position is the next element.
3. Otherwise the wheel has gone all the way round. **Reset** it: set the index to 0 and subtract `size * stride` from the position, which takes back every step this axis made since it was last 0. Then **carry**: advance the axis to its left the same way, and test that axis the same way.
4. When the carry leaves axis 0, every element has been visited.

Between moves the position always equals `offset + sum(index[d] * strides[d])`. Each move changes one index by 1 and the position by one stride, so the address formula is maintained without being evaluated.

![The odometer walks a view `v` with offset 1, shape `(2, 3)`, and strides `(2, 4)`, and the copy kernel writes each visited cell into the next cell of a new storage.](assets/odometer.svg)

Three kinds of record are worth holding against this description. A stride of 0 needs no special case: the wheel turns and the position stays. An axis of size 1 needs none either: it resets every time it is advanced. A shape with a 0 in it has no elements at all, and the walk above would visit the offset before looking at any size, so that case is tested first.

> [!CHECK A view has offset 2, shape `(2, 2, 3)`, and strides `(1, 6, 2)`. The odometer is at index `(0, 1, 2)`, position 12. What is the next position?]
> 3, at index `(1, 0, 0)`. The last axis advances to 14 and is at its size, so it resets, $14 - 3 \cdot 2 = 8$, and carries. Axis 1 advances to $8 + 6 = 14$ and is at its size too, so it resets, $14 - 2 \cdot 6 = 2$, and carries. Axis 0 advances to $2 + 1 = 3$. A reset takes back the stride of the axis that overflowed, times that axis's own size. Using the neighbor's size or stride gives the right answer whenever two adjacent axes happen to match, which is why the tests use a different size on every axis.

## Specification

### The positions of a view

```python
def strided_positions(view): ...
```

`strided_positions(view)` yields the storage position of every element of `view` in row-major order. `view` is a `View` whose shape and strides are tuples, and its buffer is not used. Strides are 0 or more.

- A shape with a 0 in it yields nothing.
- A 0-d view yields its offset, once.
- With a stride of 0 the same position is yielded more than once.

The tests compare the positions and their order with the address formula. They do not look at how you produce them. Write the odometer. The kernels of every later lesson call this function for each of their operands, so keep its name and meaning.

### Two kernels of the python device

```python
class PythonDevice(Device):
    def fill(self, dst, value): ...
    def copy(self, dst, src): ...
```

- `fill(dst, value)` sets every element of the view `dst` to the Python scalar `value`, cast to the dtype of the buffer the way `write` casts.
- `copy(dst, src)` sets element `i` of `dst` to element `i` of `src` for every index `i`, cast to the dtype of `dst`'s buffer the same way. The two views have one shape. Each is walked by its own offset and strides, and the two buffers may have different dtypes: a float copied into an int64 buffer is truncated toward zero, and anything nonzero copied into a bool buffer is `True`.

Both change only the cells that `dst` covers, and both return `None`. In this lesson `copy` is never called with a `dst` and a `src` that share cells.

### Contiguity and copies

```python
class Tensor:
    def is_contiguous(self): ...
    def clone(self): ...
    def contiguous(self): ...
```

**`is_contiguous()`** returns a `bool`, by PyTorch's test. A tensor with no elements is contiguous. Otherwise go through the axes from the last to the first with an expected stride that starts at 1. An axis of size 1 is skipped. Any other axis must have exactly the expected stride, and then the expected stride is multiplied by the size of that axis.

**`clone()`** returns a new tensor with the shape, dtype, device, and elements of `self`. It owns a new storage of exactly `numel()` cells, with offset 0, contiguous strides, and `_base` `None`, and the elements are moved by one call of the device's `copy` kernel. A write to the clone never reaches `self`.

`dyad` differs from PyTorch here in one respect. PyTorch's `clone()` keeps the strides of a tensor whose cells form one dense block, so for a 2 by 3 tensor `m`, `m.permute(1, 0).clone().stride()` is `(1, 3)` there and `(2, 1)` in `dyad`, which lays every new tensor out in row-major order so that one rule covers every result of the library. The values, shape, and dtype are PyTorch's.

**`contiguous()`** returns `self`, the same object, when `self.is_contiguous()`, and `self.clone()` otherwise. It never copies a tensor that is already contiguous.

### Factories

```python
def zeros(*size, dtype=None, device=None): ...
def ones(*size, dtype=None, device=None): ...
def full(size, fill_value, dtype=None, device=None): ...
def arange(start, end=None, step=None, dtype=None, device=None): ...
```

Each returns a tensor that owns a new storage of exactly its elements: offset 0, contiguous strides, `_base` `None`. `device` goes through `_find_device`.

| function | elements | dtype without `dtype=` |
|---|---|---|
| `zeros(*size)` | 0 | float32 |
| `ones(*size)` | 1 | float32 |
| `full(size, fill_value)` | `fill_value` | that of the Python scalar `fill_value`: bool, int64, or float32 |
| `arange(start, end, step)` | `start + i * step` | int64 when `start`, `end`, and `step` are all ints, otherwise float32 |

With `dtype=`, the elements of `zeros`, `ones`, and `full` are cast to it: `full((2,), 2.7, dtype=dd.int64)` holds `2`. `arange` with `dtype=` has two rules of its own, below.

- **`zeros` and `ones`** take the sizes as separate integers or as one tuple or list: `zeros(2, 3)`, `zeros((2, 3))`. `_unpack` handles both and raises `TypeError` when no size is given. `zeros(())` is a 0-d tensor. A negative size raises `RuntimeError`, whatever the other sizes are: `zeros(-2, -3)` and `zeros(-1, 0)` are errors, although the product of their sizes is not negative.
- **`zeros`** runs no kernel, because a newly allocated buffer is already zero.
- **`full`** takes `size` as a tuple or a list, and anything else raises `TypeError`: `full(2, 3)` is an error and not a tensor of two threes. A negative size raises `RuntimeError`. It sets its elements with one call of the `fill` kernel. `ones` does the same with the value 1.
- **`arange(end)`** counts from 0, and the step is 1 when none is given. `arange(start, end, step)` stops before `end`. `step` may be negative: `arange(5, 0, -2)` is `[5, 3, 1]`. `arange(2, 2)` is empty. A `step` of 0 raises `RuntimeError`, and so does an `end` on the wrong side of `start` for the sign of `step`, as in `arange(5, 0)`. A `step` without an `end` raises `TypeError`: `arange(6, step=2)` is an error and not `arange(0, 6, 2)`. That is why the default of `step` is `None` and not 1.
- **The number of elements** of `arange` is $\lceil (\text{end} - \text{start}) / \text{step} \rceil$. PyTorch computes it once, in double precision, whatever the dtype of the result, and a Python float is a double: `math.ceil((end - start) / step)`. So `arange(0, 1, 0.1)` has 10 elements, because `(1 - 0) / 0.1` is exactly `10.0`. A loop that adds `0.1` until it reaches 1 makes 11, because ten additions of `0.1` give `0.9999999999999999`. The rule cuts the other way too: `arange(1, 1.3, 0.1)` has 4 elements, because `(1.3 - 1) / 0.1` is `3.0000000000000004`.
- **`arange` with `dtype=dd.int64`** and a float among its arguments takes the count from the arguments as given and then truncates `start` and `step` to ints before it computes the elements. `arange(0.5, 3, 0.7, dtype=dd.int64)` has $\lceil 2.5 / 0.7 \rceil = 4$ elements, and they are `0 + i * 0`: `[0, 0, 0, 0]`.
- **`arange` with `dtype=dd.bool`** raises `RuntimeError`. PyTorch has no bool `arange` and raises `NotImplementedError` there, which is a subclass of `RuntimeError`; `dyad` raises a plain `RuntimeError`, because in this course `NotImplementedError` marks a stub.

The front end still never touches a buffer. `clone` and `full` hand a `View` of the new tensor to the device, and the judge runs them on a device with opaque buffers and on one that counts kernel calls.

## Example

`x` is the int64 tensor of shape `(3, 4)` whose elements are `0` to `11` in row-major order, so each element equals its storage position.

```python
x = dd.tensor([[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]])
v = x[:, 1::2].permute(1, 0)
v.shape, v.stride(), v.storage_offset()   # (2, 3), (2, 4), 1
v.tolist()                                # [[1, 5, 9], [3, 7, 11]]
```

**Is `v` contiguous?** The expected stride starts at 1. The last axis has size 3 and stride 4, and 4 is not 1, so `v` is not contiguous.

**The positions of `v`**, with the odometer. This `v` is the view of Figure 1, which shows each move:

1. **Start.** Index `(0, 0)`, position 1, the offset.
2. **Advance the last axis** twice: positions $1 + 4 = 5$ and $5 + 4 = 9$, at indices `(0, 1)` and `(0, 2)`.
3. **Overflow.** The next advance gives index 3, the size of the axis, and position 13. That is not an element, and it is not even a cell of the storage, which has 12.
4. **Reset and carry.** The reset takes back three steps of 4: $13 - 3 \cdot 4 = 1$. The carry advances axis 0 by its stride: $1 + 2 = 3$. Axis 0 is at index 1, below its size 2, so position 3 is the next element, `v[1, 0]`.
5. **Advance the last axis** twice: positions 7 and 11.
6. **End.** The next advance overflows again. The reset gives $15 - 12 = 3$, and the carry takes axis 0 to position 5 and index 2, its size. Axis 0 resets, and there is no axis left to carry into.

The positions are `1, 5, 9, 3, 7, 11`.

**The copy.** `v.clone()` allocates 6 cells and calls `copy(dst, src)` with `src` the view of `v` and `dst` the view of the new tensor, whose record is offset 0, shape `(2, 3)`, strides `(3, 1)`. The kernel walks both. The positions of `dst` are `0, 1, 2, 3, 4, 5`, and cell `k` of the new storage receives the cell at the `k`-th position of `src`.

```python
c = v.clone()
c._storage.tolist()                  # [1, 5, 9, 3, 7, 11]
c.stride(), c.storage_offset()       # (3, 1), 0
c._base is None                      # True
v.contiguous()._storage is not x._storage   # True: a copy
x.contiguous() is x                  # True: nothing to do
```

More tensors over the same storage, with PyTorch's answer to `is_contiguous()`:

| tensor | offset | shape | strides | contiguous |
|---|---|---|---|---|
| `x[1:]` | 4 | `(2, 4)` | `(4, 1)` | yes |
| `x[:, 1:]` | 1 | `(3, 3)` | `(4, 1)` | no |
| `x[::2]` | 0 | `(2, 4)` | `(8, 1)` | no |
| `x.permute(1, 0)` | 0 | `(4, 3)` | `(1, 4)` | no |
| `x[:1].permute(1, 0)` | 0 | `(4, 1)` | `(1, 4)` | yes |
| `x[2:, 1:]` | 9 | `(1, 3)` | `(4, 1)` | yes |

`x[:, 1:]` has the strides of `x` and is still not contiguous: each row has 3 elements and the next row starts 4 cells on. In the last two rows the axis of size 1 has a stride that a contiguous layout would not have, and the test skips it.

The factories:

```python
dd.arange(5)                  # tensor([0, 1, 2, 3, 4])           int64
dd.arange(1, 2.5, 0.5)        # tensor([1.0000, 1.5000, 2.0000])  float32
dd.arange(0, 5, 2.0)          # tensor([0., 2., 4.])              float32: one float is enough
dd.arange(0, 1, 0.1).shape    # (10,)                             ceil(1 / 0.1), one division
dd.full((2,), 3)              # tensor([3, 3])                    int64
dd.full((2,), 3.5).dtype      # dyad.float32
dd.ones(2, dtype=dd.int64)    # tensor([1, 1])
```

## Constraints

- `is_contiguous()` must agree with PyTorch 2.15 on every tensor. Clones and factory results are compared with PyTorch on shape, dtype, and values, and must own a contiguous storage of exactly their elements.
- Tests call `strided_positions`, `fill`, and `copy` directly with `View` records that have unusual strides and offsets, strides of 0, sizes of 1 and 0, and no axes.
- On a device that counts calls, `clone()` is one `copy` call, `full` and `ones` are one `fill` call each, `zeros` and a `contiguous()` that returns `self` are no kernel call, and none of them reads or writes single elements.
- Tensors have at most 4 axes and a few hundred elements.
- `start`, `end`, and `step` of `arange` are ints and floats in the tests, never bools. The number of elements must be PyTorch's exactly. Float elements are compared within a tolerance of 2e-6 for float32 and 1e-12 for float64, relative for values above 1, because PyTorch's float elements differ from `start + i * step` in the last bit (`arange(0, 2, 0.1)` at index 9).
- No NumPy and no PyTorch in your file.

## Why this matters

In PyTorch, `x.transpose(1, 2)` is free and `x.transpose(1, 2).contiguous()` is a full copy of the tensor. Code written as `x.transpose(1, 2).contiguous().view(B, T, -1)` pays that copy because `view` needs strides that the transposed layout cannot give, which lesson 7 makes exact. `contiguous()` returning the tensor itself when there is nothing to do is what makes it cheap to call defensively.

The loop you write here is the loop under every operator. PyTorch's elementwise operators, reductions, and copies all walk their operands by strides through one shared iterator, which also reorders and merges axes to make the inner loop long and dense. Lessons 9 to 13 add kernels to your device, and each one is `strided_positions` over two or three views at once.

After this lesson your library can broadcast. `expand` stretches axes of size 1 and adds leading axes without copying a cell, `dd.broadcast_shapes` computes the shape that several shapes agree on, and `broadcast_to` and `broadcast_tensors` put the two together. This lesson opens the shape group. Every operator of the computing group calls these functions before it calls a kernel.

## What is already in your file

The stub of `expand` is at the end of `Tensor` and the three functions are at the end of the file, under comment lines `# ---- dyad-expand-broadcast ----`. They use:

- `Tensor._make_view(shape, strides, offset)`, which returns a new tensor over the same storage with `_base` set to the root.
- `_unpack(args)` (given), which accepts sizes as separate arguments or as one tuple or list and raises `TypeError` when there are none.
- The record of a tensor: `shape`, `_strides`, `_offset`.

Search the file for the comment line `# ---- dyad-expand-broadcast ----`: the stubs sit under it in two places.

## Mental model

Broadcasting lets tensors of different shapes be the operands of one operation. It has two parts: a rule on shapes, and one value of a stride.

**The rule.** Write the shapes under each other, aligned at the right. A shape with fewer axes is filled with 1s on the left. In each column the sizes must be equal, or one of them must be 1, and the result takes the other size. With more than two shapes the same holds per column: all sizes that are not 1 must be equal.

```
(2, 1, 4)        2  1  4
   (3, 1)           3  1
                 -------
                 2  3  4
```

The alignment is at the right because the last axis is the innermost one in row-major order: a tensor of shape `(4,)` is one row and lines up with the rows of a `(3, 4)` tensor.

**Stride 0.** In the address formula an axis contributes `index * stride`. With a stride of 0 it contributes nothing, so every index on that axis reads the same cells. An axis of size 1 can therefore be given any size at no cost: set its size, set its stride to 0, and leave the storage alone. A new leading axis is the same step applied to an axis of size 1 that is first put in front of the shape.

![`c` holds three cells, and `c.expand(3, 4)` reads each of them four times through a stride of 0.](assets/expand-stride-zero.svg)

> [!CHECK `r = dd.tensor([10, 20, 30])` and `e = r.expand(2, 3)`. After `e[0, 1] = 99`, what is `e.tolist()`?]
> `[[10, 99, 30], [10, 99, 30]]`. The record of `e` is offset 0, shape `(2, 3)`, strides `(0, 1)`, over the three cells of `r`. `e[0, 1]` and `e[1, 1]` are both cell $0 + i \cdot 0 + 1 \cdot 1 = 1$, and `r[1]` is 99 too. An answer with one 99 assumes that `expand` made six cells.

## Specification

```python
class Tensor:
    def expand(self, *sizes): ...

def broadcast_shapes(*shapes): ...
def broadcast_to(input, size): ...
def broadcast_tensors(*tensors): ...
```

### `broadcast_shapes(*shapes)`

Returns the shape that all the shapes broadcast to, as a tuple.

- Each argument is a tuple or a list of sizes, or one int `n`, which stands for the shape `(n,)`. Sizes are 0 or more.
- The rule above decides the result. A size of 0 is not special: beside a 1 the result is 0, and beside any other size it is an error.
- With no arguments the result is `()`.
- Shapes that do not broadcast raise `RuntimeError`.

### `expand(*sizes)`

Returns a view of `self` with the shape `sizes`, given as separate ints or as one tuple or list. `sizes` and the shape of `self` are aligned at the right. Work through the axes of the result from the last to the first.

**An axis that `self` has**, with size `n` and stride `s`:

| size asked for | result |
|---|---|
| `n` or `-1` | size `n`, stride `s` |
| any size of 0 or more when `n` is 1 | that size, stride 0 |
| anything else | `RuntimeError` |

**A new leading axis** (a position left of every axis of `self`) starts as an axis of size 1. Its stride is the size times the stride of the axis to its right in the result, which has just been computed, as `unsqueeze(0)` would give it. A size of 0 there is not special: the product is 0. With no axis to its right (a 0-d `self`), the stride is 0.

| size asked for | result |
|---|---|
| 1 | size 1, with the stride just described |
| any other size of 0 or more | that size, stride 0 |
| `-1` | `RuntimeError` |

Fewer sizes than `self` has axes raise `RuntimeError`. The offset does not change. The result is made with `_make_view`: it is a new tensor object whose `_base` is the root, also when no size changes.

### `broadcast_to(input, size)` and `broadcast_tensors(*tensors)`

- `broadcast_to(input, size)` returns `input.expand(size)`. `size` is a tuple or a list.
- `broadcast_tensors(*tensors)` returns a tuple with one view per tensor, in order, each expanded to the shape that all of them broadcast to. With no tensors it returns `()`. It raises `RuntimeError` when the shapes do not broadcast. PyTorch hands back a tensor that already has that shape as it is; `dyad` returns a new view of it too, so that every result is made the same way.

None of the four reads an element.

## Example

**The rule.** `dd.broadcast_shapes((2, 1, 4), (3, 1))` is the diagram above: `(2, 3, 4)`. Adding a third shape `()` changes nothing, because it is filled with three 1s. `dd.broadcast_shapes((2, 3), (3, 2))` raises: the last column holds 3 and 2.

**`expand`, in full.** `c = dd.tensor([[10], [20], [30]])` has offset 0, shape `(3, 1)`, and strides `(1, 1)`. Take `c.expand(2, 3, 4)`, from the last axis to the first.

1. **Axis 2** is axis 1 of `c`: size 1, asked for 4. It is stretched: size 4, stride 0.
2. **Axis 1** is axis 0 of `c`: size 3, asked for 3. It is kept: size 3, stride 1.
3. **Axis 0** is new. It starts as size 1 with stride $3 \cdot 1 = 3$. Asked for 2, it is stretched: size 2, stride 0.

The view is offset 0, shape `(2, 3, 4)`, strides `(0, 1, 0)`. Its element `[1, 2, 3]` is cell $0 + 1 \cdot 0 + 2 \cdot 1 + 3 \cdot 0 = 2$, which holds 30. It has 24 elements over 3 cells.

**More records.** `r = dd.tensor([1, 2, 3])` has shape `(3,)` and strides `(1,)`.

| expression | shape | strides |
|---|---|---|
| `c.expand(-1, 4)` | `(3, 4)` | `(1, 0)` |
| `r.expand(2, 3)` | `(2, 3)` | `(0, 1)` |
| `r.expand(1, 3)` | `(1, 3)` | `(3, 1)` |
| `r.expand(2, 1, 3)` | `(2, 1, 3)` | ? |
| `r.expand(1, 2, 3)` | `(1, 2, 3)` | ? |
| `r.expand(2, 4)` | `RuntimeError` | |
| `dd.zeros(0, 3).expand(1, 0, 3)` | `(1, 0, 3)` | `(0, 3, 1)` |

Work out the two missing rows before you run them. In both, a new axis of size 1 takes its stride from the axis to its right, and the two answers differ. The first public case compares them with PyTorch's.

**Together.** `dd.broadcast_tensors(c, r)` returns `(c.expand(3, 3), r.expand(3, 3))`, with strides `(1, 0)` and `(0, 1)`: `[[10, 10, 10], [20, 20, 20], [30, 30, 30]]` and `[[1, 2, 3], [1, 2, 3], [1, 2, 3]]`.

## Constraints

- Views are compared with PyTorch 2.15 exactly: shape, strides, offset, contiguity, values, shared storage, and `_base`.
- Sizes are ints. Every size given to `broadcast_shapes` is 0 or more. A size below `-1` is given to `expand` only for an axis of `self` whose size is not 1, where it is an error like any other size that does not fit.
- Tests expand views with unusual strides and offsets, tensors with axes of size 1 in every position, empty tensors, and 0-d tensors, and run on a device with opaque buffers.
- Tensors have at most 6 axes and a few hundred elements.
- No NumPy and no PyTorch in your file.

## Why this matters

When PyTorch adds a bias of shape `(H,)` to activations of shape `(B, T, H)`, no tensor of shape `(B, T, H)` is built for the bias. The operator gives the bias a stride of 0 on the two leading axes, and the loop reads the same `H` cells again and again. Your kernels of the computing group receive operands prepared by `broadcast_tensors`, which is why `strided_positions` had to accept a stride of 0.

The price shows on writes. The elements of an expanded tensor are not separate cells, so PyTorch refuses most in-place operations on one, with the message "more than one element of the written-to tensor refers to a single memory location". The lesson on in-place writes adds that refusal to your library.

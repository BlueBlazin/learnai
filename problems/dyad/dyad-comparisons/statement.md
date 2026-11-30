After this lesson your library compares. `==`, `!=`, `<`, `<=`, `>`, and `>=` return bool tensors, the four logical operations read any dtype as true or false, and `&`, `|`, `^`, `~` combine masks and, on integers, bits. The device gets nothing new: each of them is the elementwise path of the previous lesson with one dtype changed. This lesson is in the computing group.

## What is already in your file

- Your `_binary_op(op, a, b)`, with one `raise NotImplementedError` line for the names in `_LOGICAL` (`"logical_and"`, `"logical_or"`, `"logical_xor"`) and one for those in `_COMPARISONS` (`"eq"`, `"ne"`, `"lt"`, `"le"`, `"gt"`, `"ge"`). This lesson replaces the two lines.
- `_unary_op(op, t)` and the kernel operation `"logical_not"`. The functions behind all ten names return a Python `bool`, and your kernels store it.
- New and complete in the starter: `__ne__`, `__le__`, `__gt__`, `__ge__`, `logical_or`, and `logical_xor` forward to `_binary_op`. `__or__`, `__xor__`, `__invert__`, and the reflected `__rand__`, `__ror__`, and `__rxor__` forward to `_mask_op(op, a, b)`, which you write. `~x` calls it as `_mask_op("logical_not", x, x)`, and `True & x` as `_mask_op("logical_and", True, x)`. `__hash__` returns `id(self)`: a class that defines `__eq__` loses Python's default hash, and PyTorch's tensors hash by identity too.
- `_BITWISE`, which maps each logical name to a bitwise kernel operation: `"logical_and"` to `"bitwise_and"`, and so on for `or`, `xor`, and `not`. Your kernels already run the four, on Python ints. `result_type` from the dtypes lesson takes tensors and Python numbers.

Search the file for the comment line `# ---- dyad-comparisons ----`: the stubs sit under it in two places, and the two lines to replace in `_binary_op` end in `# dyad-comparisons`.

## Mental model

`_binary_op` handles two dtypes: the one the operands are cast to and the one the result is allocated with. Arithmetic uses one dtype for both. Each family of this lesson changes one of them.

| operation | operands are cast to | result is |
|---|---|---|
| arithmetic | `result_type(a, b)` | the same |
| comparison | `result_type(a, b)` | bool |
| logical | bool | bool |
| `&` and the other three operators | `result_type(a, b)` | the same |

**A comparison** compares numbers, so its operands are promoted as they are for `+`: an int64 tensor is compared with `2.5` in float32. The result is bool whatever went in.

**A logical operation** first reads each element as true or false, by the cast to bool: zero is false and anything else is true, nan included.

**`&`, `|`, `^`, and `~`** are arithmetic by that table: one dtype for operands and result. What that dtype is decides the operation. On bools it is the logical one. On int64 it works on the bits of each element, so `6 & 3` is `2`, where `logical_and` answers `True`.

The kernel does not change. It stores what the function returns into the cells it was given.

> [!CHECK `x = dd.tensor([2, 0, 1])` and `t = dd.tensor([True, True, True])`. What are `x == t` and `x.logical_and(t)`?]
> `[False, False, True]` and `[True, False, True]`. The comparison promotes both operands to int64, where `True` is 1, and 2 is not 1. The logical operation casts `x` to bool, and 2 is true. Casting the operands of a comparison to bool, "because the result is bool anyway", turns the first answer into the second.

## Specification

```python
def _binary_op(op, a, b): ...           # two lines change
def _mask_op(op, a, b): ...

class Tensor:
    def __eq__(self, other): ...        # "eq"
    def __lt__(self, other): ...        # "lt"
    def logical_and(self, other): ...   # "logical_and"
    def logical_not(self): ...
    def __and__(self, other): ...       # _mask_op("logical_and", self, other)
```

**`_binary_op`.** Replace the two hand-off lines with the rules of the table. The rest of the function stays as it is: the scalars, broadcasting, the device, and `NotImplemented` for an operand that is not a tensor or a number.

That last rule now decides three results. `x == None` is `False` and `x != None` is `True`, because both operands decline and Python compares identities. `x < None` raises `TypeError`.

**`logical_and(other)`** takes a tensor of any dtype. Anything else, a Python number included, raises `TypeError`, as in PyTorch. The given `logical_or` and `logical_xor` do the same.

**`logical_not()`** casts `self` to bool and runs the unary kernel operation `"logical_not"`. The result is a new bool tensor with the shape of `self`.

**`_mask_op(op, a, b)`** is the front end of `&`, `|`, `^`, and `~`. `op` is the name of a logical operation, and `"logical_not"` uses only `a`. An operand that is not a tensor or a Python bool, int, or float makes it return `NotImplemented`, so `mask & None` raises `TypeError`. Otherwise `result_type` of the operands decides:

- bool: the result of the logical operation `op`, a new bool tensor.
- int64: the result of the kernel operation `_BITWISE[op]`, a new int64 tensor. `mask & 1` is int64, because a Python int beside a bool tensor promotes to int64.
- float32 or float64: `~` raises `TypeError`, and the other three raise `NotImplementedError` with a message, which is what PyTorch raises. It is a kind of `RuntimeError`, and the tests accept any `RuntimeError`. A `NotImplementedError` with no message is a stub to the judge.

## Example

`f = dd.tensor([0.5, 0.0, nan, -2.0])` and `g = dd.tensor([0.5, 1.0, nan, -3.0])`, with `nan = float("nan")`. `x` is the tensor of the intuition check.

| expression | result |
|---|---|
| `f == g` | `[True, False, False, False]` |
| `f != g` | `[False, True, True, True]` |
| `f < g` | `[False, True, False, False]` |
| `f.logical_not()` | `[False, True, False, False]` |
| `f.logical_and(g)` | `[True, False, True, True]` |
| `x == 2.5` | `[False, False, False]` |
| `2 > x` | `[False, True, True]` |
| `(x > 0) & (x < 2)` | `[False, False, True]` |
| `x & 1` | `[0, 0, 1]` |
| `~x` | `[-3, -1, -2]` |
| `(x > 0) ^ 2` | `[3, 2, 3]` |
| `f & g` | `NotImplementedError` |
| `True ^ (x > 0)` | `[False, True, False]` |
| `x.logical_and(1)` | `TypeError` |
| `x >= 1.5` | ? |
| `f.logical_xor(g)` | ? |

A nan is unequal to everything, itself included, so `!=` is the only comparison it makes true. As a truth value it is true, because it is not zero.

## Constraints

- Results are compared with PyTorch 2.15 on shape, dtype, and values, exactly, for every pair of dtypes, broadcast shapes, strided operands, and Python numbers on either side of a comparison.
- A result is a new contiguous tensor on the device of its operands. On a device that counts calls, each operation is one `binary` or `unary` call, plus one `copy` for each tensor that is cast.
- No NumPy and no PyTorch in your file.

## Why this matters

Masks are how a model says "not these": padding positions, future tokens, logits outside the top `k`. Every one starts as a comparison. If `scores < threshold` returned float32, a mask would cost four times the memory and could no longer be told apart from data by its dtype, which is what `where` and `masked_fill` in the next lesson check before they use one. And `x != x` is the standard test for nan, which only works because the comparison follows IEEE and not identity.

After this lesson your library makes tensors without a nested list: `dd.zeros`, `dd.full`, `dd.ones`, and `dd.arange`. This lesson is in the memory group. It is short, and it holds the first front-end code that calls a kernel: `full` hands the device a record and the device runs the loop.

## What is already in your file

The four stubs are module functions under the comment line `# ---- dyad-factories ----`. They use:

- `Storage(device, dtype, size=n)`, which allocates `n` zeros, and `Tensor(storage, shape)`, a contiguous tensor at offset 0;
- `_find_device(spec)`, which turns `None`, a registered name, or a `Device` into a device;
- `_unpack(args)`, `_scalar_dtype(value)`, `_check_number(value, dtype)`, and `dd.tensor`;
- your `fill` kernel.

One definition arrives complete with this lesson: **`Tensor._operand()`** returns the `View` of a tensor, which is its storage's buffer and its own offset, shape, and strides. It is how the front end hands a tensor to a kernel.

Search the file for the comment line `# ---- dyad-factories ----`: the stubs sit under it in one place.

## Mental model

A factory does three things: it turns its arguments into a shape and a dtype, allocates a storage of exactly that many cells, and sets the cells. The third step belongs to the device. The front end builds the tensor, calls `_operand()` on it, and passes the record to a kernel. It never indexes a buffer, so the same factory works on a device whose buffers are not Python objects.

`zeros` needs no third step, because a newly allocated buffer is already zero. `arange` has no kernel for its third step: it computes its elements as Python numbers and uploads them as one list, which is what `dd.tensor(values, dtype=..., device=...)` does.

`arange` has one decision that is easy to get wrong: **how many elements**. The count is computed first, by one division:

$$
n = \left\lceil \frac{\text{end} - \text{start}}{\text{step}} \right\rceil ,
$$

and then element `i` is `start + i * step`. PyTorch computes the count once, in double precision, whatever the dtype of the result, and a Python float is a double: `math.ceil((end - start) / step)`.

> [!CHECK How many elements has `dd.arange(0, 1, 0.1)`? And `dd.arange(1, 1.3, 0.1)`?]
> 10 and 4. `(1 - 0) / 0.1` is exactly `10.0`. `(1.3 - 1) / 0.1` is `3.0000000000000004`, and its ceiling is 4, so the last element is about `1.3`, one that "up to but not including `end`" seems to rule out. A loop that adds `0.1` until it reaches `end` gets both wrong: ten additions of `0.1` give `0.9999999999999999`, so it makes 11 elements from 0, and from 1 its sum overshoots `1.3` after three. The count is a property of one division, not of the elements.

## Specification

```python
def zeros(*size, dtype=None, device=None): ...
def full(size, fill_value, dtype=None, device=None): ...
def ones(*size, dtype=None, device=None): ...
def arange(start, end=None, step=None, dtype=None, device=None): ...
```

Each returns a tensor that owns a new storage of exactly its elements: offset 0, contiguous strides, `_base` `None`. `device` goes through `_find_device`.

| function | elements | dtype without `dtype=` |
|---|---|---|
| `zeros(*size)` | 0 | float32 |
| `ones(*size)` | 1 | float32 |
| `full(size, fill_value)` | `fill_value` | that of the Python scalar `fill_value`: bool, int64, or float32 |
| `arange(start, end, step)` | `start + i * step` | int64 when `start`, `end`, and `step` are all ints, otherwise float32 |

With `dtype=`, the elements of `zeros`, `ones`, and `full` are cast to it: `full((2,), 2.7, dtype=dd.int64)` holds `2`. `arange` with `dtype=` has rules of its own, below.

- **`zeros` and `ones`** take the sizes as separate integers or as one tuple or list: `zeros(2, 3)`, `zeros((2, 3))`. `_unpack` handles both and raises `TypeError` when no size is given. `zeros(())` is a 0-d tensor. A negative size raises `RuntimeError`, whatever the other sizes are: `zeros(-2, -3)` and `zeros(-1, 0)` are errors, although the product of their sizes is not negative.
- **`zeros`** runs no kernel.
- **`full`** takes `size` as a tuple or a list, and anything else raises `TypeError`: `full(2, 3)` is an error and not a tensor of two threes. A negative size raises `RuntimeError`. A `fill_value` that the given `_check_number(fill_value, dtype)` refuses raises as it does there: a nan into int64 is a `RuntimeError`, as in PyTorch. It sets its elements with one call of the `fill` kernel. `ones` does the same with the value 1.
- **`arange(end)`** counts from 0, and the step is 1 when none is given. `arange(start, end, step)` stops before `end`. `step` may be negative: `arange(5, 0, -2)` is `[5, 3, 1]`. `arange(2, 2)` is empty. A `step` of 0 raises `RuntimeError`, and so does an `end` on the wrong side of `start` for the sign of `step`, with ints and with floats: `arange(5, 0)`, `arange(2.5, 0)`, and `arange(0, 2.5, -0.5)` are errors and not empty tensors. A `step` without an `end` raises `TypeError`: `arange(6, step=2)` is an error and not `arange(0, 6, 2)`. That is why the default of `step` is `None` and not 1.
- **`arange` with `dtype=dd.float32` or `dd.float64`** has the count and the elements it has without `dtype=`, and the elements are cast to that dtype: `arange(3, dtype=dd.float64)` is `[0., 1., 2.]` in float64.
- **`arange` with `dtype=dd.int64`** and a float among its arguments takes the count from the arguments as given and then truncates `start` and `step` to ints before it computes the elements. `arange(0.5, 3, 0.7, dtype=dd.int64)` has $\lceil 2.5 / 0.7 \rceil = 4$ elements, and they are `0 + i * 0`: `[0, 0, 0, 0]`.
- **`arange` with `dtype=dd.bool`** raises `NotImplementedError` with a message, as PyTorch does. It is a kind of `RuntimeError`, and the tests accept any `RuntimeError`. A `NotImplementedError` with no message is a stub to the judge.

## Example

```python
dd.zeros(2, 3)                # shape (2, 3), float32, strides (3, 1), offset 0
dd.zeros(())                  # tensor(0.)
dd.full((2,), 3)              # tensor([3, 3])                    int64
dd.full((2,), 3.5).dtype      # dyad.float32
dd.full((2,), True)           # tensor([True, True])
dd.ones(2, dtype=dd.int64)    # tensor([1, 1])
dd.arange(5)                  # tensor([0, 1, 2, 3, 4])           int64
dd.arange(1, 2.5, 0.5)        # tensor([1.0000, 1.5000, 2.0000])  float32
dd.arange(0, 5, 2.0)          # tensor([0., 2., 4.])              float32: one float is enough
dd.arange(5, 0, -2)           # tensor([5, 3, 1])
```

What `full((2, 3), 1.5)` does, step by step: the dtype of `1.5` is float32; a storage of 6 zeros is allocated on the default device; the new tensor's record is offset 0, shape `(2, 3)`, strides `(3, 1)`; and one call `fill(View(buffer, 0, (2, 3), (3, 1)), 1.5)` sets the six cells.

The count of a range with a negative step is the same division: `arange(5, 0, -2)` has $\lceil (0 - 5) / (-2) \rceil = \lceil 2.5 \rceil = 3$ elements. Work out `arange(1, 0, -0.1)` and `arange(0, 0.3, 0.1)` the same way before you run them. The first public case checks both.

## Constraints

- Results are compared with PyTorch 2.15 on shape, dtype, and values, and must own a contiguous storage of exactly their elements.
- On a device that counts calls, `full` and `ones` are one `fill` call each, `zeros` and `arange` are no kernel call, and none of the four reads or writes single elements. The cases also run on a device with opaque buffers.
- `start`, `end`, and `step` of `arange` are ints and floats in the tests, never bools. The number of elements must be PyTorch's exactly. Float elements are compared within a tolerance of 2e-6 for float32 and 1e-12 for float64, relative for values above 1, because PyTorch's float elements differ from `start + i * step` in the last bit (`arange(0, 2, 0.1)` at index 9).
- Tensors have at most 4 axes and a few hundred elements.
- No NumPy and no PyTorch in your file.

## Why this matters

Every result tensor of the library starts in a factory: the clone of the next lesson allocates with `zeros` and then runs a kernel, and so will every operator. A factory that returned anything but a fresh contiguous storage at offset 0 would break all of them at once.

The count of `arange` is a known trap in PyTorch itself. Its documentation says that a non-integer `step` "is subject to floating point rounding errors when comparing against end" and advises subtracting a small epsilon from `end`. Code such as `torch.arange(0, 1, 0.1)` used for a grid can come out one element longer or shorter than the author counted, and the shape error appears far from the line that caused it. Knowing that the count is one ceiling of one quotient tells you when it is safe.

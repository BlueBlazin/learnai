## The idea

A factory is bookkeeping around two things that already exist: `Storage(device, dtype, size=n)`, which allocates zeros, and the `fill` kernel. The invariant is about the result: a factory returns a tensor that owns a new storage of exactly its elements, contiguous at offset 0. Everything that later allocates a result (a clone, an operator, a reduction) relies on it.

The front end decides the shape and the dtype and never touches the buffer. Setting the cells is a kernel call on the record that `_operand()` returns.

## Reference solution (Python)

```python
def zeros(*size, dtype=None, device=None):
    size = _unpack(size)
    if any(n < 0 for n in size):
        raise RuntimeError("zeros: Dimension size must be non-negative.")
    storage = Storage(_find_device(device), dtype or float32, size=math.prod(size))
    return Tensor(storage, size)

def full(size, fill_value, dtype=None, device=None):
    if not isinstance(size, (tuple, list)):
        raise TypeError("full(): argument 'size' must be tuple of ints")
    out = zeros(size, dtype=dtype or _scalar_dtype(fill_value), device=device)
    _check_number(fill_value, out.dtype)
    out._storage.device.fill(out._operand(), fill_value)
    return out

def ones(*size, dtype=None, device=None):
    return full(_unpack(size), 1, dtype=dtype or float32, device=device)
```

`zeros` is the only place that allocates, so the test for a negative size is written once: `full` and `ones` reach it through `zeros`. Each size is tested by itself. `math.prod(())` is 1, which is the one cell of a 0-d tensor.

`full` picks the dtype before it allocates, from `dtype=` or from the Python type of the value, and lets the kernel cast: `fill` converts `2.7` for an int64 buffer. `ones` passes the integer `1` with an explicit float32 default, because `full((2,), 1)` alone would be int64.

```python
def arange(start, end=None, step=None, dtype=None, device=None):
    if end is None:
        if step is not None:
            raise TypeError("arange() received an invalid combination of arguments: step needs end")
        start, end = 0, start
    if step is None:
        step = 1
    if dtype is bool:
        raise NotImplementedError("\"arange_cpu\" not implemented for 'Bool'")
    if step == 0:
        raise RuntimeError("step must be nonzero")
    if (end - start) * step < 0:
        raise RuntimeError("upper bound and lower bound inconsistent with step sign")
    whole = all(isinstance(value, int) for value in (start, end, step))
    count = -((start - end) // step) if whole else math.ceil((end - start) / step)
    if dtype is None:
        dtype = int64 if whole else float32
    if dtype is int64:
        start, step = int(start), int(step)
    return tensor([start + i * step for i in range(count)], dtype=dtype, device=device)
```

The count is one division in Python floats, which are doubles, and that is PyTorch's rule: the size of a float32 range is also computed in double precision. For three ints the reference counts in integers, which gives the same number without a float and stays exact for any size. The truncation for int64 comes after the count, so `arange(0.5, 3, 0.7, dtype=dd.int64)` is four elements of `0 + i * 0`.

`(end - start) * step < 0` is the wrong-side test: the span and the step must have the same sign, or the span must be 0.

`arange` builds a Python list and uploads it through `dd.tensor`. It calls no kernel and writes no single element, and the case on the counting device checks both.

The elements are where the reference and PyTorch part in the last bit. PyTorch 2.15 does not round `start + i * step` from double precision for every element: `arange(0, 2, 0.1)` differs from that at indices 9, 13, and 14 by one float32 step, and float64 ranges differ in the same way. Over 6,000 random ranges the largest difference was 3e-7 of the value for float32 and 6e-15 for float64, and the count never differed. That is why the tests compare float elements with a tolerance and the count exactly.

## Common mistakes

- **`full` always float32** (`full_always_float32`). `full((2,), 3)` is int64 and `full((2,), True)` is bool: the dtype follows the fill value.
- **A negative size found on the product** (`negative_size_by_product`). `zeros(-2, -3)` has a product of 6 and `zeros(-1, 0)` a product of 0. Each size has to be tested by itself.
- **`arange` with a floor** (`arange_floors_count`). `arange(0, 5, 2)` has three elements, and $\lfloor 2.5 \rfloor$ is 2.
- **`arange` typed by `start`** (`arange_dtype_from_start`). `arange(0, 5, 2.0)` is float32, because one float among the three arguments is enough.
- **`arange` that counts by adding** (`arange_counts_by_adding`). `while value < end: value += step` is the definition most people have in mind, and it is exact for ints. With floats every addition rounds: ten additions of `0.1` give `0.9999999999999999`, which is below 1, so `arange(0, 1, 0.1)` gets an eleventh element. In `arange(1, 1.3, 0.1)` the sum overshoots, and the loop stops at three elements where PyTorch has four.
- **int64 by casting the elements** (`arange_int64_casts_elements`). Computing `0.5 + i * 0.7` and truncating each element gives `[0, 1, 1, 2]`. PyTorch truncates `start` and `step` once and gets `[0, 0, 0, 0]`.
- **`full` that writes element by element** (`full_writes_each_element`). A loop of `device.write` calls gives the right tensor with one device call per element. On a real accelerator each of those is a transfer. The counting device sees 6 writes where one `fill` is expected.
- **`zeros` that fills** (`zeros_fills`). Filling a new buffer with 0 is a second pass over memory that `allocate` has already zeroed.

## Complexity

Each factory is $O(n)$ in the number of elements: one allocation, and for `full` and `ones` one kernel loop. `arange` builds a list of $n$ Python numbers before the upload.

## In the wild

The factories are in `aten/src/ATen/native/TensorFactories.cpp`.

- **The same.** `full` there is two lines of substance: `at::empty(size, infer_full_options(fill_value, options))` and `result.fill_(fill_value)`. `infer_full_options` picks bool for a boolean fill value, int64 for an integer, and the default float dtype otherwise, which is your `_scalar_dtype`. `ones` calls `full` with the value `1.` and `zeros_symint` tests each size with the message `zeros: Dimension size must be non-negative.` The dtype of `arange` is decided in the same file: when no dtype is given and `start`, `end`, and `step` are all integral, the result is int64.
- **Different.** PyTorch's `zeros` does run a kernel. `at::empty` returns memory that has not been cleared, so `zeros_symint` ends in `result.zero_()`. Your `allocate` is specified to return zeros, which is why your `zeros` stops after the allocation. An allocator that hands out uninitialized memory is faster for every result that is about to be overwritten in full, and PyTorch exposes it as `torch.empty`.

The count of `arange` is `compute_arange_size` in `aten/src/ATen/native/RangeUtils.h`: for a result that is not an integer range it is the ceiling of `(end - start) / step` in double precision, after checks that the step is nonzero and that the bounds agree with its sign. The elements are computed by `arange_kernel` in `aten/src/ATen/native/cpu/RangeFactoriesKernel.cpp` as `start + step * idx`, with a vectorized path that computes the first element of a block that way and steps from it. The last-bit differences from your elements are consistent with that path, and they are the reason for the tolerance.

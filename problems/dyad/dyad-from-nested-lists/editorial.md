## The idea

`dd.tensor` needs three things from the data: the shape of the nesting, the values in row-major order, and a dtype. One depth-first walk gives the first two, and the walk is also where ragged data shows itself. The invariant: every element of a list has the same shape, and the shape of the list is its length followed by that shape.

Nothing about strides has to be decided. Values written depth first are in row-major order, and the contiguous strides of the shape are the record that reads row-major cells back.

## Reference solution (Python)

```python
def _flatten_nested(data):
    if not isinstance(data, (list, tuple)):
        return (), [data]
    inner, flat = None, []
    for position, child in enumerate(data):
        if position == 0 and isinstance(child, str):
            raise ValueError("too many dimensions 'str'")
        shape, values = _flatten_nested(child)
        if inner is None:
            inner = shape
        elif len(shape) != len(inner):
            raise TypeError("ragged nesting: an element is a number where a list is expected")
        elif shape != inner:
            raise ValueError(
                f"ragged nesting: element {position} has shape {shape}, element 0 has {inner}"
            )
        flat.extend(values)
    return (len(data), *(inner or ())), flat
```

A number is the base case: shape `()`, one value. For a list, every child must report the shape of the first one. A different number of axes is a number beside a list, `TypeError`. The same number of axes with different sizes is two lists of different lengths, `ValueError`. An empty list has no children, `inner` stays `None`, and the shape is `(0,)`.

The values come out in row-major order because a depth-first walk finishes each innermost list before it starts the next.

The check for a string only copies PyTorch's error type: PyTorch reads a string as one more level of nesting and gives up with `ValueError`. No case tests it.

```python
def _scalar_dtype(value):
    if isinstance(value, builtins.bool):
        return bool
    if isinstance(value, int):
        return int64
    if isinstance(value, float):
        return float32
    raise TypeError(f"expected a bool, an int, or a float, but got {type(value).__name__}")


def tensor(data, dtype=None, device=None):
    shape, flat = _flatten_nested(data)
    if dtype is None:
        dtype = max(map(_scalar_dtype, flat), key=lambda d: d.category, default=float32)
    if dtype is int64 and any(isinstance(v, int) and not -(2**63) <= v < 2**63 for v in flat):
        raise ValueError("Overflow when unpacking long long")
    return Tensor(Storage(_find_device(device), dtype, values=flat), shape)
```

The test for `bool` comes before the test for `int`, because `isinstance(True, int)` is true. The dtype is the highest category over all the values, so their order cannot matter, and `default=float32` covers the case of no values. The overflow check again copies an error type: `array.array` alone would raise `OverflowError` where PyTorch raises `ValueError`. No case tests it.

The last line is the whole construction. `Storage` uploads the flat list and casts each value, and `Tensor` without strides takes the contiguous strides of the shape at offset 0.

## Common mistakes

- **The dtype from one value** (`dtype_from_last_value`). `[2, True]` and `[True, 2]` are both int64. A dtype taken from the first or the last value makes one of them a bool tensor, and the `2` is stored as `True`.
- **`float64` for a Python float** (`float_default_float64`). A Python float is a float64, but PyTorch's default float dtype is float32, and `dd.tensor([0.1]).item()` is `0.10000000149011612`.
- **Shape from the first element only** (`ragged_accepted`). Taking the length of the first child at each depth and never comparing the others accepts `[[1, 2], [3]]` as shape `(2, 2)` with three values behind it. The first read of element `(1, 1)` then runs off the storage.
- **Strides in bytes** (`byte_strides`). Multiplying by the item size gives `(12, 4)` for a float32 tensor of shape `(2, 3)`. PyTorch and `dyad` count in elements, so the same shape has the same strides in every dtype.
- **The device dropped** (`device_ignored`). A tensor asked for on one device and built on the default one works until two devices exist. The storage has to be made on what `_find_device(device)` returns.

## Complexity

One visit per value and one shape comparison per list: $O(n)$ time and memory for $n$ values. The upload is one more pass.

## In the wild

`torch.tensor(data)` is `internal_new_from_data` in `torch/csrc/utils/tensor_new.cpp`. It walks the data three times where `dd.tensor` walks it once.

- **The same.** `infer_scalar_type` gives a float the default float dtype, an int int64, and a bool the bool dtype, and for a sequence it combines the types of all its items with `at::promoteTypes`. Among these three dtypes that is your highest category. An empty sequence gets the default float dtype. The values are then written in row-major order into memory that the new tensor owns.
- **Different.** `compute_sizes` takes the shape from the first element at each depth and looks at nothing else. The mismatch is caught later by `recursive_store`, which checks the length of each sequence it writes from and raises "expected sequence of length ...". The `ragged_accepted` mistake is `compute_sizes` without that second check. The second check has a gap of its own: when the shape from the first elements holds a 0 there is nothing to write, and PyTorch 2.15 returns an empty tensor for data that is not a grid. `torch.tensor([[], [1, 2]])` and `torch.tensor([[], 3])` both have shape `(2, 0)`. Your walk compares every element with the first and raises for both.

The separate walks exist because PyTorch allocates the memory before it stores a value: it needs the dtype and the sizes first, and `recursive_store` then writes each value straight into its cell in the dtype's own width. Your version collects a Python list and uploads it once, which costs a second copy of the data and keeps the walk in one place. The order of PyTorch's checks also explains the constraint about data that is ragged in two ways: it reports whichever problem `recursive_store` reaches first.

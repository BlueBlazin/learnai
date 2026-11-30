## The idea

Two layers, and one line between them. A device owns memory and is the only code that knows what a buffer is. A `Storage` knows which device its buffer came from and asks that device for everything. The invariant to keep for the rest of the module: outside a `Device` class, a buffer is passed along and never looked into.

On the python device the memory is an `array.array`, because a typed array stores each value in the width of its dtype. That is what makes a float32 cell hold a float32.

## Reference solution (Python)

```python
class PythonDevice(Device):
    name = "python"

    def allocate(self, n, dtype):
        return array.array(dtype.typecode, bytes(n * dtype.itemsize))

    def upload(self, values, dtype):
        return array.array(dtype.typecode, map(dtype.python_type, values))

    def download(self, buffer):
        return list(map(_PYTHON_TYPE[buffer.typecode], buffer))

    def read(self, buffer, position):
        return _PYTHON_TYPE[buffer.typecode](buffer[position])

    def write(self, buffer, position, value):
        buffer[position] = _PYTHON_TYPE[buffer.typecode](value)
```

`allocate` builds the array from `n * itemsize` zero bytes, which is `n` zeros in every dtype. `[0] * n` works as well.

A value is cast twice on the way in, and both halves are needed. `dtype.python_type` changes its kind: `int(1.7)` is `1` and `builtins.bool(0.1)` is `True`. The array would refuse the float for an int64 buffer and would have no idea what to do with `0.1` for a bool. The typed array then changes the width: an array of typecode `"f"` rounds `0.1` to `0.10000000149011612`.

On the way out one conversion remains. An array of typecode `"B"` holds the integers 0 and 1, and `_PYTHON_TYPE` turns them back into `False` and `True`. For the other three dtypes it changes nothing.

```python
class Storage:
    def __init__(self, device, dtype, size=0, values=None):
        if not device.supports(dtype):
            raise TypeError(f"the {device.name} device does not support {dtype.name}")
        self.device = device
        self.dtype = dtype
        self.size = size if values is None else len(values)
        if values is None:
            self.buffer = device.allocate(size, dtype)
        else:
            self.buffer = device.upload(values, dtype)
        self._version = 0

    def tolist(self):
        return self.device.download(self.buffer)
```

The test is `values is None`, not `if values`: an empty list is still a list of values and gives a storage of 0 cells. The first two lines ask the device whether it can store the dtype. Every device of this module supports all four, so no case reaches them yet. The lesson on devices uses them.

## Common mistakes

- **A float buffer of the wrong width** (`float32_in_double_buffer`). With doubles for every float dtype, or with a Python list, `0.1` reads back as `0.1`. PyTorch holds `0.10000000149011612`, and every float32 result of the library would differ from PyTorch's in the last digits.
- **Rounding where a cast truncates** (`int_cast_rounds`). `1.7` cast to int64 is `1` and `-1.7` is `-1`. `round` gives `2` and `-2`.
- **`write` without the cast** (`write_without_cast`). `upload` casts and `write` stores what it is given, so `write(buffer, 0, 1.7)` on an int64 buffer raises `TypeError` from inside the array.
- **Bools read back as integers** (`bool_read_as_int`). Without the conversion in `read` and `download`, a bool buffer returns `[1, 0]`. Later, `tolist()` of a bool tensor returns exactly what the device returns.
- **`size` taken from the argument** (`storage_size_from_argument`). With `values`, the count is the length of the list. The default `size=0` otherwise gives a storage that holds three cells and reports none.
- **A storage that reads its own buffer** (`storage_indexes_buffer`). `list(self.buffer)` works on the python device and fails on a device whose buffers are handles.

## Complexity

`allocate`, `upload`, and `download` are $O(n)$ in the number of cells. `read` and `write` are $O(1)$. A `Storage` adds one device call and no work of its own.

## In the wild

PyTorch's storage is `StorageImpl` in `c10/core/StorageImpl.h`. Put it beside your `Storage`.

- **The same.** It is a flat block of memory that tensors point at and views share. Its members include `data_ptr_`, the pointer to the memory, and `allocator_`, the object that produced it. The device is not a separate field: `device()` returns `data_ptr_.device()`, so the memory itself says where it lives. Allocation is one virtual call, `Allocator::allocate(size_t n)` in `c10/core/Allocator.h`, and each kind of device has its own allocator. That is your `device.allocate` with the roles named differently.
- **Different.** A `StorageImpl` has no dtype. Its size is `size_bytes_`, a count of bytes, and the element type is `data_type_` on `TensorImpl`, the tensor. `x.untyped_storage()` shows this from Python: its `len` is 16 for a float32 tensor of four elements. Your `Storage` keeps the dtype and counts in cells, which lets a buffer be a typed array and keeps bytes out of every offset you compute. The version counter is also placed differently: `TensorImpl` holds `version_counter_`, an object that a view shares with its base, where your library keeps one integer on the storage.

An untyped storage lets PyTorch reinterpret the same bytes as another dtype without a copy (`Tensor.view(dtype)`). `dyad` has no such operation, so it can take the simpler layout.

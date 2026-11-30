After this lesson your library can keep numbers in typed memory: a device that allocates, fills, and reads buffers, and a `Storage` that holds one buffer together with its dtype. This is the first lesson of the memory group and the smallest of the module, because here you also meet the file.

## How the course works

The file in the editor is your whole library, and each lesson adds a few definitions to it. The next lesson opens on the file that is accepted here, with empty stubs for its new pieces, and every submit also reruns the cases of the earlier lessons. The module's primer has the map.

## What is already in your file

The starter holds finished code above your stubs. Read now:

- **`DType`** and the four dtypes `float32`, `float64`, `int64`, `bool`. A dtype has a `typecode` (the `array.array` code that stores it), an `itemsize` in bytes, and a `python_type` that converts a Python value the way a cast does: `float`, `int` (truncates toward zero), or Python's `bool` (true for anything nonzero). After the line `bool = DType(...)` the name `bool` means the dtype. Python's own `bool` is `builtins.bool`.
- **`_PYTHON_TYPE`**, the same conversion looked up by typecode. A buffer knows its typecode, so the device can cast without being told the dtype.
- **The memory half of `Device`**: `allocate`, `upload`, `download`, `read`, and `write`, with their docstrings. This is the contract you implement in `PythonDevice`.
- **`_find_device(spec)`**, which turns `None`, a registered name, or a `Device` into a `Device`. The line `_devices["python"] = PythonDevice()` under your class registers one instance of it, and `None` means that one.

Leave for later: the kernels of `Device` (`fill` through `put_add`, under the comment that begins `# Kernels.`), the `View` record they take, and `DType.category`. The docstring at the top of the file describes the finished library.

The starter does not import `array`. Add `import array` yourself.

Search the file for the comment line `# ---- dyad-device-memory ----`: the stubs sit under it in two places.

## Mental model

A **storage** is one flat row of **cells**, all of one dtype, numbered from 0. A cell's number is its **position**. A storage has no shape. The next lesson lays a tensor over a storage as a small record. The numbers stay here.

The library keeps two layers apart.

- A **device** owns memory. It hands out **buffers**, and it alone knows what a buffer is. On the python device a buffer is an `array.array`. On another device it could be a handle to memory on a GPU.
- A **`Storage`** is the library's side of one buffer: the device, the buffer that device returned, the dtype, and the number of cells. It never indexes its buffer. It asks its device.

Everything you write after this lesson stays on the storage side of that line. The judge checks it from today with a device whose buffers cannot be indexed.

A value changes twice on its way into a buffer. First its kind: `dtype.python_type` turns `1.7` into `1` for int64 and `0.1` into `True` for bool. Then its width: a typed array stores each value in the dtype's own number of bytes. On the way out the device returns a Python `bool`, `int`, or `float`, by the dtype.

> [!CHECK A float32 storage is made from the values `[0.1]`. What does its `tolist()` return?]
> `[0.10000000149011612]`. A float32 cell holds 4 bytes, and that number is the nearest float32 to 0.1. A Python list as the buffer would keep the float64 and return `[0.1]`, which is not what PyTorch holds. The typed array does the rounding.

## Specification

Write the bodies of the stubs in the starter. The signatures are fixed.

### The python device

```python
class PythonDevice(Device):
    def allocate(self, n, dtype): ...
    def upload(self, values, dtype): ...
    def download(self, buffer): ...
    def read(self, buffer, position): ...
    def write(self, buffer, position, value): ...
```

A buffer of this device is an `array.array` with the typecode of its dtype.

- `allocate(n, dtype)` returns a new buffer of `n` zeros. `n` may be 0.
- `upload(values, dtype)` returns a new buffer holding the flat list `values`, each value cast with `dtype.python_type` first. The list may be empty.
- `download(buffer)` returns every element as a flat list of Python values, and `read(buffer, position)` returns one. An array of typecode `"B"` holds small integers, so the conversion back to `bool` is yours to make.
- `write(buffer, position, value)` casts `value` the way `upload` does and stores it at `position`.

### Storage

```python
class Storage:
    def __init__(self, device, dtype, size=0, values=None): ...
    def tolist(self): ...
```

A storage has five attributes, and later lessons and the judge read them by these names: `device`, `dtype`, `buffer` (what the device returned), `size` (the number of cells), and `_version` (an integer, 0 for a new storage, which later lessons raise on every write).

With `values`, a flat list, the storage uploads them and `size` is their count, whatever `size` was passed. An empty list counts as values: `Storage(device, dd.int64, size=3, values=[])` has 0 cells. With `values=None` it allocates `size` zeros. `tolist()` returns every cell in storage order, through the device.

The reference's constructor also refuses a dtype that its device does not support (`device.supports(dtype)`). That check belongs to the lesson on devices, and you can leave it out.

## Example

```python
import dyad as dd

device = dd._find_device("python")
values = [0.1, 1.7, -1.7, True]

device.download(device.upload(values, dd.int64))   # [0, 1, -1, 1]
device.download(device.upload(values, dd.bool))    # [True, True, True, True]
buffer = device.upload(values, dd.float32)
device.read(buffer, 0)                             # 0.10000000149011612
device.read(buffer, 3)                             # 1.0

storage = dd.Storage(device, dd.float32, size=3)
storage.size, storage._version                     # 3, 0
device.write(storage.buffer, 1, 2.5)
storage.tolist()                                   # [0.0, 2.5, 0.0]
```

Follow `-1.7` into the int64 buffer:

1. **The kind.** `dd.int64.python_type` is `int`, and `int(-1.7)` is `-1`: a cast drops the fraction and does not round.
2. **The width.** The array of typecode `"q"` stores `-1` in 8 bytes.
3. **The way out.** `download` returns the `int` `-1`.

## Constraints

- Results are compared exactly with what PyTorch 2.15 stores for the same values in the same dtype, Python type included.
- Values are Python bools, ints inside the int64 range, and finite floats. Buffers have at most a few dozen cells.
- Positions passed to `read` and `write` are inside the buffer.
- No NumPy and no PyTorch in your file.

## Why this matters

PyTorch has the same two layers. Every `torch.Tensor` points at a storage (`x.untyped_storage()`), and the storage gets its memory from the allocator of its device. The code that computes shapes and strides never asks where that memory is, which is why `x.to("cuda")` moves a tensor to a GPU and the code that uses it does not change.

The cast matters as much. Model weights are float32, and a library that quietly keeps float64 values gives results that differ from PyTorch's from about the eighth digit on.

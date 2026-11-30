After this lesson your library can register new devices, report which device a tensor lives on, move tensors between devices with `to(device)`, and reject unsupported dtypes or mixed-device operations. Its cases also test the whole library on an opaque-buffer device and on a call-counting device. This lesson is the devices group.

## What is already in your file

- **`Device`** (from the first lesson) has `name`, `dtypes`, `supports(dtype)`, `__repr__` (`device(type='<name>')`), the five memory methods (`allocate`, `upload`, `download`, `read`, `write`), and the ten kernels.
- **`_devices`** is the registry dictionary mapping a device name to a `Device` instance, pre-populated with `"python"`.
- **`_find_device(spec)`** turns `None` (returns `"python"`), a `Device` instance (returns it as is), or a registered name into a `Device`, and raises `RuntimeError` for an unknown name.
- **`Tensor.contiguous()`** returns `self` when already contiguous and a new contiguous tensor otherwise. `Storage.tolist()` downloads the whole storage buffer in one call.
- **`rand(*size, generator, dtype=None, device=None)`** and **`randn(*size, generator, dtype=None, device=None)`** are given complete in this lesson under `# ---- dyad-devices (given) ----`. They draw uniform `[0, 1)` and standard normal values from a `random.Random` generator onto `device`.

Search the file for `# ---- dyad-devices ----` (two places: inside `Tensor` and at module level) for the four new stubs. Three earlier functions are also part of this lesson: replace the one hand-off line `raise NotImplementedError  # dyad-devices` in `Tensor.to`, ensure `Storage.__init__` checks `device.supports(dtype)` (the first lesson let you omit that check), and ensure `_common_device` (given in `dyad-elementwise`) raises `RuntimeError` when two tensors live on different devices. If you start from the fresh starter rather than your previous file, `Storage.__init__` and `_common_device` appear as stubs too.

## Mental model

The library is split along one line. Everything above `Device` computes offsets, shapes, strides, and dtypes, and never inspects a buffer. Everything below `Device` owns buffers and loops.

![The front end interacts with any device only through the Device contract, and to(device) transfers values between devices as a flat list.](assets/device-boundary.svg)

Four rules keep that boundary airtight:

- **Every tensor knows its device.** A tensor's device is the device of its `_storage`, and every operation allocates its result on that device.
- **No silent cross-device copies.** Combining tensors on two different devices raises `RuntimeError` through `_common_device`.
- **Each device declares its dtypes.** A GPU backend such as WebGPU or Apple's MPS has no float64. Checking `device.supports(dtype)` in `Storage.__init__` blocks unsupported dtypes everywhere a tensor is created, cast, or moved.
- **Moving between devices packs, downloads, and uploads.** Two devices do not share memory, so `to(device)` cannot call one device's `copy` kernel. Instead, it turns `self` into a contiguous view, downloads the flat buffer once, slices out the `numel()` elements starting at `_offset`, and uploads them into a new `Storage` on the target device.

> [!CHECK `v = dd.arange(10)[2:5]` is contiguous, with offset 2 and 3 elements over a 10-cell storage. What happens if `_to_device` downloads `v.contiguous()._storage.tolist()` without slicing `[offset : offset + numel]`?]
> The new storage receives all 10 cells `[0, 1, ..., 9]` instead of `[2, 3, 4]`. `v.contiguous()` returns `v` itself because `v` is already contiguous, so its `_offset` is still 2 and its storage still holds all 10 elements of `dd.arange(10)`. Wrapping those 10 cells at offset 0 reads `[0, 1, 2]` and wastes 7 cells.

## Specification

```python
def register_device(device): ...
def device(name): ...

class Storage:
    def __init__(self, device, dtype, size=0, values=None): ...

class Tensor:
    @property
    def device(self): ...
    def _to_device(self, target): ...
    def to(self, target): ...

def _common_device(*tensors): ...
```

**`register_device(device)`** registers `device` in `_devices` under `device.name` so `dd.device(device.name)` and `device=device.name` find it, and returns `device`.

**`device(name)`** returns the registered `Device` for `name` (or `name` itself if it is already a `Device`) via `_find_device(name)`. Raises `RuntimeError` if `name` is not registered.

**`Storage.__init__(self, device, dtype, size=0, values=None)`** checks `device.supports(dtype)` before allocating or uploading, and raises `TypeError` (naming the unsupported dtype) when false. Otherwise it behaves as in the first lesson: sets `device`, `dtype`, `size`, `buffer` (`allocate` for `values=None`, `upload` otherwise), and `_version = 0`.

**`Tensor.device`** is a property returning `self._storage.device`.

**`Tensor._to_device(self, target)`** resolves `target` with `_find_device(target)`.

- If `target is self._storage.device`, return `self` itself without copying or calling the device.
- Otherwise, pack `self` with `self.contiguous()`, download its storage buffer once (`packed._storage.tolist()`), slice `[packed._offset : packed._offset + packed.numel()]`, and return a new `Tensor` over `Storage(target, self.dtype, values=values)` with `self.shape` (offset 0, contiguous strides, `_base` `None`, `_version` 0).
- Raises `RuntimeError` for an unknown device name, and `TypeError` if `target` does not support `self.dtype`.

**`Tensor.to(self, target)`** replaces its `# dyad-devices` hand-off line with `return self._to_device(target)`. When `target` is a `DType`, behavior is unchanged: returns `self` for the same dtype, or casts into a new contiguous tensor on `self._storage.device`.

**`_common_device(*tensors)`** returns the single `Device` that all `tensors` live on, and raises `RuntimeError` when any two tensors live on different devices.

One difference from PyTorch: indexing a tensor with an index tensor on another device raises `RuntimeError` in `dyad`, because `dyad` never silently copies tensors across devices, whereas PyTorch moves a CPU index onto a GPU tensor.

## Example

Registering a device and moving views onto it:

```python
opaque = dd.register_device(OpaqueDevice("opaque"))
dd.device("opaque") is opaque              # True

x = dd.arange(10)
v = x[2:5]                                 # contiguous, offset 2, storage size 10
moved = v.to("opaque")
moved.tolist()                             # [2, 3, 4]
moved.storage_offset(), moved._storage.size  # (0, 3)
moved.device is opaque                     # True
moved.to("opaque") is moved                # True

m = dd.arange(6).view(2, 3).mT             # non-contiguous, strides (1, 3)
mt = m.to("opaque")
mt.tolist()                                # [[0, 3], [1, 4], [2, 5]]
mt.stride(), mt.is_contiguous()            # ((2, 1), True)
```

Trace `v.to("opaque")`:

1. `_find_device("opaque")` returns `opaque`, which differs from `python`.
2. `v.contiguous()` returns `v` (offset 2, `numel()` 3).
3. `v._storage.tolist()[2:5]` downloads the 10-cell buffer once and extracts `[2, 3, 4]`.
4. `Storage(opaque, dd.int64, values=[2, 3, 4])` checks `opaque.supports(dd.int64)` and uploads 3 cells.

Now check what happens on a device that lacks float64 (`small.dtypes == (dd.float32, dd.int64, dd.bool)`): `dd.ones(2, device=small) + 1` stays float32 and succeeds, while `dd.ones(2, dtype=dd.float64).to(small)` raises `TypeError`.

## Constraints

- Values, shapes, dtypes, and storage ownership after `to(device)` are compared against PyTorch 2.15 exactly, on contiguous, offset-sliced, transposed, stepped, 0-d, and empty tensors.
- All factories (`tensor`, `zeros`, `ones`, `full`, `arange`, `rand`, `randn`) and all operations across the library are tested on an opaque-buffer device whose buffers reject indexing, slicing, `len`, and iteration.
- On a call-counting device:
  - View operations (`permute`, `mT`, slicing, `None`/`...`, `squeeze`/`unsqueeze`, `expand`, `broadcast_tensors`, `view`, contiguous `reshape`, `flatten`, `diagonal`, `unfold`, `as_strided`, already-contiguous `contiguous()`, `split`, `chunk`, `unbind`, `to(same_dtype)`, `to(same_device)`) make 0 device calls.
  - Contiguous `to(other_device)` makes 1 `download` and 0 kernel calls or single-element reads; non-contiguous `to(other_device)` makes 1 `copy`, 1 `download`, and 0 single-element reads.
  - Contiguous elementwise, broadcast, comparison, `where`, `clone`, `copy_`, `fill_`, `full`, `zeros`, `sum`, `amax`, `matmul`, `cat`, single-element read/write, `gather`, and boolean-mask indexing match the kernel-call counts established across earlier lessons.
- No NumPy and no PyTorch in your file.

## Why this matters

Every tensor library separates its front-end tensor API from its hardware backends for the same reason: adding a GPU backend should not require rewriting broadcasting, `reshape`, `matmul` batch folding, or `cat`. In the later `dyad-backends` module of this course, you will plug a NumPy backend and a WebGPU compute-shader backend into this exact `Device` contract, and `dyad` will run on the GPU with zero changes to `Tensor`.

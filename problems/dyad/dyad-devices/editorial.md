## The idea

A tensor library has two layers with one narrow contract between them:

- The **front end** (`Tensor`, `Storage`, and module functions) manages shapes, strides, offsets, broadcasting, dtype promotion, and view rules. It never indexes or iterates over a buffer.
- Each **device** (`Device` subclass) owns its buffers, declares which dtypes it supports, and implements five memory primitives and ten kernels.

Every piece in this lesson enforces that separation:

1. **Discovery (`register_device`, `device`, `Tensor.device`).** Devices are registered by name in `_devices`. Every tensor exposes its storage's device through `x.device`.
2. **Dtype capability (`Storage.__init__`).** Checking `device.supports(dtype)` in one place, the `Storage` constructor, means every factory, cast, and cross-device move refuses unsupported dtypes consistently without repeating the check in twenty functions.
3. **Device isolation (`_common_device`).** Every multi-tensor operation resolves one device and raises `RuntimeError` if two operands live on different devices. No operation silently copies across devices.
4. **Explicit transfer (`Tensor.to`, `Tensor._to_device`).** Because two devices cannot read each other's buffers directly, moving a tensor goes through the common interchange format: a flat Python list of length `numel()`. Calling `self.contiguous()` puts elements in logical order in at most one kernel call on the source device; slicing `packed._storage.tolist()[packed._offset : packed._offset + packed.numel()]` extracts only this view's cells in a single `download` call; `Storage(target, self.dtype, values=values)` checks dtype support and uploads once onto the destination device.

## Reference solution (Python)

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


class Tensor:
    def to(self, target):
        if not isinstance(target, DType):
            return self._to_device(target)
        if target is self.dtype:
            return self
        out = zeros(self.shape, dtype=target, device=self._storage.device)
        self._storage.device.copy(out._operand(), self._operand())
        return out

    @property
    def device(self):
        return self._storage.device

    def _to_device(self, target):
        target = _find_device(target)
        if target is self._storage.device:
            return self
        packed = self.contiguous()
        values = packed._storage.tolist()[packed._offset : packed._offset + packed.numel()]
        return Tensor(Storage(target, self.dtype, values=values), self.shape)


def _common_device(*tensors):
    dev = tensors[0]._storage.device
    for t in tensors[1:]:
        if t._storage.device is not dev:
            raise RuntimeError(
                "Expected all tensors to be on the same device, but found at least two "
                f"devices, {dev.name} and {t._storage.device.name}!"
            )
    return dev


def register_device(device):
    _devices[device.name] = device
    return device


def device(name):
    return _find_device(name)
```

Notice how `packed._offset : packed._offset + packed.numel()` handles every tensor shape cleanly: for a contiguous slice `dd.arange(10)[2:5]` (`offset=2, numel=3`), it extracts 3 elements; for a 0-d tensor (`offset=k, numel=1`), it extracts 1 element; for an empty tensor (`numel=0`), it extracts `[]` and preserves the empty shape `(0, 3)` when constructing `Tensor(Storage(...), self.shape)`.

## Common mistakes

- **Touching `packed._storage.buffer` directly (`to_device_indexes_buffer`).** Slicing `packed._storage.buffer[...]` works on `PythonDevice` because its buffer is an `array.array`, then crashes with `TypeError` on `OpaqueDevice`. Always go through `packed._storage.tolist()`.
- **Returning a view of the original storage (`to_device_returns_same_storage`).** Wrapping `self._storage` leaves the tensor on the old device and aliases its memory.
- **Forgetting to slice by offset and `numel()` (`to_device_copies_whole_storage`).** Passing `packed._storage.tolist()` directly copies the entire parent buffer of a contiguous slice like `dd.arange(10)[2:5]`, giving wrong values and an oversized storage.
- **Skipping `contiguous()` (`to_device_ignores_strides`).** Slicing `self._storage.tolist()` on a transposed or stepped view copies storage-order cells instead of logical-order elements.
- **Copying when already on the target device (`to_device_always_copies_same_device`).** `x.to(x.device)` must return `x` itself with zero device calls.
- **Moving via `self.tolist()` (`to_device_uses_element_reads`).** Calling `self.tolist()` issues one `read` call per element instead of one `download`, and flattening nested lists loses shapes such as `(0, 3)`.
- **Skipping `device.supports(dtype)` in `Storage.__init__` (`storage_ignores_unsupported_dtype`).** A device that restricts `dtypes` without guarding `allocate` itself would silently store an unsupported dtype.
- **Skipping the check in `_common_device` (`common_device_allows_mixing`).** Returning `tensors[0]._storage.device` without checking the remaining operands lets mixed-device ops run on the wrong device or crash inside a backend.
- **Returning `None` from `register_device` (`register_device_returns_none`).** Callers expect `register_device(dev)` to return `dev`.
- **Allocating on the default device during `to(dtype)` (`to_dtype_allocates_on_default`).** Omitting `device=self._storage.device` moves a cast tensor back to `"python"`.

## Complexity

- `register_device`, `device`, `Tensor.device`: $O(1)$ time and space.
- `_common_device` on $k$ tensors: $O(k)$ time, $O(1)$ space.
- `to(same_device)`: $O(1)$ time and zero device calls.
- `to(other_device)` on a tensor of $N$ elements: $O(N)$ time and space, using at most one `copy` kernel call (only if non-contiguous), one `download`, and one `upload`.

## In the wild

Put your device layer beside PyTorch 2.15's:

- **Device identity (`c10/core/Device.h`).** In PyTorch, `c10::Device` is a 2-byte value type holding a 1-byte `DeviceType` enum (`CPU`, `CUDA`, `MPS`, `XPU`, `Meta`, `PrivateUse1`, and others) and a 1-byte `DeviceIndex` (`-1` when unspecified). It does not hold methods or kernels. Kernels are registered separately in the C++ dispatcher keyed by `(operator, DispatchKey)` (`c10/core/DispatchKey.h`), and out-of-tree backends register via `DeviceType::PrivateUse1`. In `dyad`, a `Device` object bundles both identity (`name`, `dtypes`) and its 15 contract methods in one Python class, which is simpler to implement and lets you pass a `Device` instance directly without a separate dispatch table.
- **`Tensor.to` (`aten/src/ATen/native/TensorConversions.cpp`).** PyTorch's `to_impl` checks whether the tensor already matches the requested device, dtype, and memory format (`to_will_alias`) and returns `self` when nothing needs to change. Otherwise it dispatches to `aten::_to_copy`, which allocates on the target device and invokes a cross-device `copy_` kernel (for example a CUDA DMA transfer directly between host and GPU memory without a Python list round-trip). `dyad` shares the exact same no-op rule (`return self` when already on `target`), and routes cross-device transfers through a flat list so any two `Device` implementations can exchange tensors without pairwise copy kernels.
- **Same-device check (`aten/src/ATen/TensorIterator.cpp`).** `TensorIterator` verifies that all participating tensors share one common device and raises `RuntimeError: Expected all tensors to be on the same device, but found at least two devices, ...!`, which is the error `_common_device` mirrors. One deliberate difference stays: PyTorch's advanced indexing path allows a CPU index tensor to index a GPU tensor by moving the index internally, whereas `dyad` refuses mixed devices everywhere so device transfers are always explicit.

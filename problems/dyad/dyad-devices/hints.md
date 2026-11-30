`register_device` and `device` only wrap `_devices` and `_find_device`, which have been in your file since the first lesson. Remember that `register_device(dev)` returns `dev` after storing `_devices[dev.name] = dev`, so callers can write `dev = dd.register_device(MyDevice())`.

---

`Tensor._to_device(target)` has two traps when `self` is a view:
1. If `self` is non-contiguous (transposed or stepped), its storage cells are not in logical order. Call `self.contiguous()` first.
2. Even when `packed = self.contiguous()` is contiguous, it may be a slice of a larger storage (`dd.arange(10)[2:5]` has `_offset = 2` and `_storage.size = 10`). Slice the downloaded list to `[packed._offset : packed._offset + packed.numel()]` before uploading to `target`.

---

Look at all three extended functions:
- In `Tensor.to(self, target)`, replace the hand-off line under `if not isinstance(target, DType):` with `return self._to_device(target)`.
- In `Storage.__init__`, check `if not device.supports(dtype): raise TypeError(...)` before calling `device.allocate` or `device.upload`.
- In `_common_device(*tensors)`, compare each `t._storage.device` against `tensors[0]._storage.device` with `is not` and raise `RuntimeError`.

---

If an opaque-buffer test fails with `TypeError: a buffer was indexed, sliced, measured, or iterated outside its device`, the traceback points directly at front-end code touching `_storage.buffer` instead of calling a method on `_storage.device` (for example, `packed._storage.buffer[...]` instead of `packed._storage.tolist()[...]`). If a call-counting test reports unexpected `read` calls during `to(device)`, you used `self.tolist()` (one `read` per element) instead of downloading the buffer once with `packed._storage.tolist()`.

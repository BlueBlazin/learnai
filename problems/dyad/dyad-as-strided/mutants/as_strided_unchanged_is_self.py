# BUG: as_strided returns the tensor itself when the record equals its own; PyTorch returns a new view.
import math


class Tensor:
    def as_strided(self, size, stride, storage_offset=None):
        size, stride = tuple(size), tuple(stride)
        offset = self._offset if storage_offset is None else storage_offset
        if len(size) != len(stride):
            raise RuntimeError(
                f"mismatch in length of strides and shape: {len(stride)} and {len(size)}"
            )
        if any(s < 0 for s in stride):
            raise RuntimeError(
                "as_strided: Negative strides are not supported at the moment, "
                f"got strides: {list(stride)}"
            )
        if offset < 0:
            raise RuntimeError(f"Tensor: invalid storage offset {offset}")
        if any(n < 0 for n in size):
            raise RuntimeError(
                f"Storage size calculation overflowed with sizes={list(size)} and "
                f"strides={list(stride)}"
            )
        if math.prod(size) > 0:
            last = offset + sum((n - 1) * s for n, s in zip(size, stride))
            if last >= self._storage.size:
                raise RuntimeError(
                    f"setStorage: sizes {list(size)}, strides {list(stride)}, storage offset "
                    f"{offset} requiring a storage size of {last + 1} are out of bounds for "
                    f"storage of size {self._storage.size}"
                )
        if (size, stride, offset) == (self.shape, self._strides, self._offset):
            return self
        return self._make_view(size, stride, offset)

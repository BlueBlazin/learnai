# BUG: the bounds check also runs for a view with no elements, which reaches no cell and which PyTorch accepts.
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
        if size is not None:
            last = offset + sum(max(n - 1, 0) * s for n, s in zip(size, stride))
            if last >= self._storage.size:
                raise RuntimeError(
                    f"setStorage: sizes {list(size)}, strides {list(stride)}, storage offset "
                    f"{offset} requiring a storage size of {last + 1} are out of bounds for "
                    f"storage of size {self._storage.size}"
                )
        return self._make_view(size, stride, offset)

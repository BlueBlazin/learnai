# BUG: an index that is not a tuple is always one item, so the list in x[[0, slice(None)]] is sent to the index tensors, where PyTorch reads a list that holds a slice as the tuple (0, slice(None)).
# ruff: noqa: F821
class Tensor:
    def __getitem__(self, index):
        index = index if isinstance(index, tuple) else (index,)
        if _has_tensor_index(index):
            raise NotImplementedError  # dyad-index-tensors
        if any(item is None or item is Ellipsis for item in index):
            raise NotImplementedError  # dyad-index-newaxis
        if len(index) > self.ndim:
            raise IndexError(f"too many indices for tensor of dimension {self.ndim}")
        shape, strides, offset = [], [], self._offset
        for d, item in enumerate(index):  # item d indexes axis d
            if isinstance(item, slice):
                if item.step is not None and item.step < 0:
                    raise ValueError("step must be greater than zero")
                start, stop, step = item.indices(self.shape[d])
                offset += start * self._strides[d]
                shape.append(len(range(start, stop, step)))
                strides.append(self._strides[d] * step)
            else:
                if isinstance(item, str):
                    raise TypeError("new(): invalid data type 'str'")
                try:
                    i = operator.index(item)
                except TypeError:
                    raise IndexError(
                        "only integers, slices (`:`), ellipsis (`...`), None and int64 or "
                        f"bool tensors are valid indices (got {type(item).__name__})"
                    ) from None
                size = self.shape[d]
                if not -size <= i < size:
                    raise IndexError(
                        f"index {i} is out of bounds for dimension {d} with size {size}"
                    )
                offset += (i % size) * self._strides[d]
        shape.extend(self.shape[len(index) :])
        strides.extend(self._strides[len(index) :])
        return self._make_view(shape, strides, offset)

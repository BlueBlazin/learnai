# BUG: indexing returns a new tensor with its own storage holding the selected elements, not a view.
# ruff: noqa: F821
class Tensor:
    def __getitem__(self, index):
        index = index if isinstance(index, tuple) else (index,)
        if _has_tensor_index(index):
            return self._getitem_tensors(index)  # dyad-index-tensors
        specified = sum(1 for item in index if item is not None and item is not Ellipsis)
        if specified > self.ndim:
            raise IndexError(f"too many indices for tensor of dimension {self.ndim}")
        shape, strides, offset = [], [], self._offset
        d = 0  # the next axis of self that an index item consumes
        expanded = False
        for item in index:
            if item is None:
                # A new axis of size 1. PyTorch gives it the stride that unsqueeze would.
                shape.append(1)
                strides.append(self.shape[d] * self._strides[d] if d < self.ndim else 1)
            elif item is Ellipsis:
                # The first "..." stands for every axis that no other item names.
                skipped = 0 if expanded else self.ndim - specified
                shape.extend(self.shape[d : d + skipped])
                strides.extend(self._strides[d : d + skipped])
                d += skipped
                expanded = True
            elif isinstance(item, slice):
                if item.step is not None and item.step < 0:
                    raise ValueError("step must be greater than zero")
                start, stop, step = item.indices(self.shape[d])
                offset += start * self._strides[d]
                shape.append(len(range(start, stop, step)))
                strides.append(self._strides[d] * step)
                d += 1
            else:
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
                d += 1
        shape.extend(self.shape[d:])
        strides.extend(self._strides[d:])
        selected = self._make_view(shape, strides, offset)
        flat = []

        def collect(value):
            if isinstance(value, list):
                for child in value:
                    collect(child)
            else:
                flat.append(value)

        collect(selected.tolist())
        storage = Storage(self._storage.device, self.dtype, values=flat)
        return Tensor(storage, shape)

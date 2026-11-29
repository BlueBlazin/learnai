# BUG: a new leading axis that is stretched gets the stride of an unsqueezed axis instead of 0.
# ruff: noqa: F821
class Tensor:
    def expand(self, *sizes):
        sizes = _unpack(sizes)
        if len(sizes) < self.ndim:
            raise RuntimeError(
                f"expand: the number of sizes provided ({len(sizes)}) must be greater or equal "
                f"to the number of dimensions in the tensor ({self.ndim})"
            )
        shape, strides = [0] * len(sizes), [0] * len(sizes)
        for i in range(len(sizes) - 1, -1, -1):
            d = i - (len(sizes) - self.ndim)
            if d >= 0:
                size, stride = self.shape[d], self._strides[d]
            else:
                size = 1
                stride = shape[i + 1] * strides[i + 1] if i + 1 < len(sizes) else 0
            target = sizes[i]
            if target == -1:
                if d < 0:
                    raise RuntimeError(
                        "The expanded size of the tensor (-1) isn't allowed in a leading, "
                        f"non-existing dimension {i}"
                    )
                target = size
            if size != target:
                if size != 1 or target < 0:
                    raise RuntimeError(
                        f"The expanded size of the tensor ({target}) must match the existing "
                        f"size ({size}) at non-singleton dimension {i}"
                    )
                size, stride = target, (0 if d >= 0 else stride)
            shape[i], strides[i] = size, stride
        return self._make_view(shape, strides, self._offset)

# BUG: sizes are matched to the axes of the tensor from the left, so new axes are added at the end.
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
        for i in list(range(self.ndim, len(sizes)))[::-1] + list(range(self.ndim))[::-1]:
            d = i if i < self.ndim else -1
            if d >= 0:
                size, stride = self.shape[d], self._strides[d]
            else:
                size = 1
                stride = 0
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
                size, stride = target, 0
            shape[i], strides[i] = size, stride
        return self._make_view(shape, strides, self._offset)

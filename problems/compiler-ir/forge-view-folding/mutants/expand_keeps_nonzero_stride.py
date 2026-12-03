# BUG: compose_expand keeps the original stride instead of setting stride 0 when stretching a size-1 axis.
# ruff: noqa: F821


class ViewDescriptor:
    def compose_expand(self, target_shape: tuple[int, ...]) -> ViewDescriptor:
        if len(target_shape) < len(self.shape):
            raise ShapeError(f"cannot expand {self.shape} to lower rank {target_shape}")
        pad = len(target_shape) - len(self.shape)
        new_shape: list[int] = []
        new_strides: list[int] = []
        for i, td in enumerate(target_shape):
            if i < pad:
                if td < 0:
                    raise ShapeError(f"invalid -1 in prepended expand dim {target_shape}")
                new_shape.append(int(td))
                new_strides.append(0)
            else:
                sd = self.shape[i - pad]
                st = self.strides[i - pad]
                if td == -1 or td == sd:
                    new_shape.append(sd)
                    new_strides.append(st)
                elif sd == 1:
                    new_shape.append(int(td))
                    new_strides.append(st)
                else:
                    raise ShapeError(f"cannot expand axis {sd} to {td}")
        return ViewDescriptor(self.offset, tuple(new_shape), tuple(new_strides), self.dtype)

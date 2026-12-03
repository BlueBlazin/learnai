# BUG: try_compose_reshape returns None for every non-contiguous view, inserting unnecessary contiguous copies for compatible reshapes.
# ruff: noqa: F821


class ViewDescriptor:
    def try_compose_reshape(self, target_shape: tuple[int, ...]) -> ViewDescriptor | None:
        raw = list(target_shape)
        neg = [i for i, d in enumerate(raw) if d < 0]
        if len(neg) > 1 or any(d < -1 for d in raw):
            raise ShapeError(f"invalid reshape target {target_shape}")
        if neg:
            known = math.prod(d for d in raw if d != -1)
            if known == 0 or self.numel % known != 0:
                raise ShapeError(f"cannot reshape {self.shape} to {target_shape}")
            raw[neg[0]] = self.numel // known
        new_shape = tuple(int(d) for d in raw)
        if math.prod(new_shape) != self.numel:
            raise ShapeError(f"cannot reshape {self.shape} to {new_shape}")
        if not self.is_contiguous():
            return None
        return ViewDescriptor(self.offset, new_shape, contiguous_strides(new_shape), self.dtype)

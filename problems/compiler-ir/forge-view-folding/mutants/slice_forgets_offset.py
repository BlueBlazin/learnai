# BUG: compose_slice forgets to advance offset by s_norm * stride, leaving offset unchanged on sliced views.
# ruff: noqa: F821


class ViewDescriptor:
    def compose_slice(
        self,
        starts: tuple[int, ...],
        stops: tuple[int, ...],
        steps: tuple[int, ...],
    ) -> ViewDescriptor:
        ndim = len(self.shape)
        if not (len(starts) == len(stops) == len(steps) == ndim):
            raise ShapeError(f"slice rank mismatch for view shape {self.shape}")
        new_shape: list[int] = []
        new_strides: list[int] = []
        for size, stride, st, sp, step in zip(self.shape, self.strides, starts, stops, steps):
            if step <= 0:
                raise ShapeError(f"slice step must be positive, got {step}")
            s_norm, e_norm, step_norm = slice(st, sp, step).indices(size)
            length = max(0, (e_norm - s_norm + step_norm - 1) // step_norm)
            new_shape.append(length)
            new_strides.append(stride * step_norm)
        return ViewDescriptor(self.offset, tuple(new_shape), tuple(new_strides), self.dtype)

# BUG: SliceBackward strips step > 1 from slices when placing grad into zeros, breaking stepped slices such as x[1:4:2, 0:2].
# ruff: noqa: F821


class SliceBackward(Node):
    def apply(self, grad):
        idx = self.raw_index
        if isinstance(idx, tuple):
            bad_idx = tuple(
                slice(it.start, (it.start or 0) + grad.shape[0], None)
                if isinstance(it, slice) and it.step is not None and it.step > 1
                else it
                for it in idx
            )
        elif isinstance(idx, slice) and idx.step is not None and idx.step > 1:
            bad_idx = slice(idx.start, (idx.start or 0) + grad.shape[0], None)
        else:
            bad_idx = idx
        out_dd = _scatter_index_add_dd(
            self.input_shape, bad_idx, grad.data, grad.dtype, grad.device
        )
        if _grad_enabled and grad.requires_grad:
            return (
                Tensor(
                    out_dd,
                    requires_grad=True,
                    grad_fn=_IndexScatterBackward(grad, self.raw_index),
                ),
            )
        return (Tensor(out_dd, requires_grad=False),)

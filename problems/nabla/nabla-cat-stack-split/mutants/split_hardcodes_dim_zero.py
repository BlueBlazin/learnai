# BUG: SplitBackward concatenates piece gradients along dim=0 instead of self.dim, breaking split along dim=1 or dim=-1.
# ruff: noqa: F821


class SplitBackward(Node):
    def apply(self, *grad_outputs):
        filled = [
            g if g is not None else zeros(shape, dtype=self.dtype, device=self.device)
            for g, shape in zip(grad_outputs, self.piece_shapes)
        ]
        return (cat(filled, dim=0),)

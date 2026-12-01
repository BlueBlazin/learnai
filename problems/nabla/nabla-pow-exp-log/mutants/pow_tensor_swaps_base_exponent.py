# BUG: PowTensorBackward.apply swaps the base and exponent gradient formulas.
# ruff: noqa: F821


class PowTensorBackward(Node):
    def apply(self, grad):
        x, y, out = self.saved_tensors
        need_x = self.next_edges[0].function is not None
        need_y = self.next_edges[1].function is not None
        gx = grad * out * x.log() if need_x else None
        gy = grad * y * (x ** (y - 1.0)) if need_y else None
        return (gx, gy)

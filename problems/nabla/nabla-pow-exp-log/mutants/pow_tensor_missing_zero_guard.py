# BUG: PowTensorBackward.apply omits the x == 0 guard for log(x), producing -inf or NaN at x = 0.
# ruff: noqa: F821


class PowTensorBackward(Node):
    def apply(self, grad):
        x, y, out = self.saved_tensors
        need_x = self.next_edges[0].function is not None
        need_y = self.next_edges[1].function is not None
        gx = None
        gy = None
        if need_x:
            y_zero = y.data == 0
            y_one = y.data == 1
            safe_ym1 = dd.where(y_zero, 1.0, y.data - 1.0)
            raw = grad.data * y.data * (x.data ** safe_ym1)
            gx_data = dd.where(y_zero, 0.0, dd.where(y_one, grad.data, raw))
            gx = Tensor(gx_data, requires_grad=False)
        if need_y:
            gy = grad * out * x.log()
        return (gx, gy)

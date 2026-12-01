# BUG: PowTensorBackward.apply computes gy even when the exponent edge has function is None.
# ruff: noqa: F821


class PowTensorBackward(Node):
    def apply(self, grad):
        x, y, out = self.saved_tensors
        need_x = self.next_edges[0].function is not None
        has_zero_x = bool((x.data == 0).any())
        has_zero_y = bool((y.data == 0).any())
        gx = None
        if need_x:
            if not has_zero_x and not has_zero_y:
                gx = grad * y * (x ** (y - 1.0))
            else:
                y_zero = y.data == 0
                y_one = y.data == 1
                safe_ym1 = dd.where(y_zero, 1.0, y.data - 1.0)
                raw = grad.data * y.data * (x.data ** safe_ym1)
                gx_data = dd.where(y_zero, 0.0, dd.where(y_one, grad.data, raw))
                gx = Tensor(gx_data, requires_grad=False)
        if not has_zero_x:
            gy = grad * out * x.log()
        else:
            x_zero_nonneg = (x.data == 0) & (y.data >= 0)
            safe_x = dd.where(x_zero_nonneg, 1.0, x.data)
            gy_data = dd.where(x_zero_nonneg, 0.0, grad.data * out.data * safe_x.log())
            gy = Tensor(gy_data, requires_grad=False)
        return (gx, gy)

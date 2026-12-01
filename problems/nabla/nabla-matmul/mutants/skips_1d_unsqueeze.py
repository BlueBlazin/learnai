# BUG: MatmulBackward skips unsqueezing and squeezing 1-D operands in mixed-rank matmul, breaking (k,) @ (k, n) and (m, k) @ (k,).
# ruff: noqa: F821


class MatmulBackward(Node):
    def apply(self, grad):
        a, b = self.saved_tensors
        need_a = self.next_edges[0].function is not None
        need_b = self.next_edges[1].function is not None
        ga = gb = None
        if a.ndim == 1 and b.ndim == 1:
            if need_a:
                ga = grad * b
            if need_b:
                gb = grad * a
            return (ga, gb)
        if need_a:
            ga = sum_to_size(matmul(grad, b.mT), a.shape)
        if need_b:
            gb = sum_to_size(matmul(a.mT, grad), b.shape)
        return (ga, gb)

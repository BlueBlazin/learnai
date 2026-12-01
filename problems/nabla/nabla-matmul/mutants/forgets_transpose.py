# BUG: MatmulBackward omits .mT on b_mat and a_mat (computes g_mat @ b_mat and a_mat @ g_mat), giving wrong gradients on square matrices and shape errors on rectangular ones.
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
        a_mat = a.unsqueeze(0) if a.ndim == 1 else a
        b_mat = b.unsqueeze(-1) if b.ndim == 1 else b
        g_mat = grad
        if a.ndim == 1:
            g_mat = g_mat.unsqueeze(-2)
        if b.ndim == 1:
            g_mat = g_mat.unsqueeze(-1)
        if need_a:
            ga = matmul(g_mat, b_mat)
            if a.ndim == 1:
                ga = ga.squeeze(-2)
            ga = sum_to_size(ga, a.shape)
        if need_b:
            gb = matmul(a_mat, g_mat)
            if b.ndim == 1:
                gb = gb.squeeze(-1)
            gb = sum_to_size(gb, b.shape)
        return (ga, gb)

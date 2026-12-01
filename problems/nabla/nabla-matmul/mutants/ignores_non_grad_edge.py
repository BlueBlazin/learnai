# BUG: MatmulBackward computes and returns gradients for both operands instead of returning None for a non-grad input edge.
# ruff: noqa: F821


class MatmulBackward(Node):
    def apply(self, grad):
        a, b = self.saved_tensors
        if a.ndim == 1 and b.ndim == 1:
            return (grad * b, grad * a)
        a_mat = a.unsqueeze(0) if a.ndim == 1 else a
        b_mat = b.unsqueeze(-1) if b.ndim == 1 else b
        g_mat = grad
        if a.ndim == 1:
            g_mat = g_mat.unsqueeze(-2)
        if b.ndim == 1:
            g_mat = g_mat.unsqueeze(-1)
        ga = matmul(g_mat, b_mat.mT)
        if a.ndim == 1:
            ga = ga.squeeze(-2)
        ga = sum_to_size(ga, a.shape)
        gb = matmul(a_mat.mT, g_mat)
        if b.ndim == 1:
            gb = gb.squeeze(-1)
        gb = sum_to_size(gb, b.shape)
        return (ga, gb)

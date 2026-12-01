# BUG: MatmulBackward computes gradients using raw dyad .data math wrapped with requires_grad=False, breaking differentiability when _grad_enabled=True.
# ruff: noqa: F821


class MatmulBackward(Node):
    def apply(self, grad):
        a, b = self.saved_tensors
        need_a = self.next_edges[0].function is not None
        need_b = self.next_edges[1].function is not None
        ga = gb = None
        if a.ndim == 1 and b.ndim == 1:
            if need_a:
                ga = Tensor(grad.data * b.data, requires_grad=False)
            if need_b:
                gb = Tensor(grad.data * a.data, requires_grad=False)
            return (ga, gb)
        a_d = a.data.unsqueeze(0) if a.ndim == 1 else a.data
        b_d = b.data.unsqueeze(-1) if b.ndim == 1 else b.data
        g_d = grad.data
        if a.ndim == 1:
            g_d = g_d.unsqueeze(-2)
        if b.ndim == 1:
            g_d = g_d.unsqueeze(-1)
        if need_a:
            ga_d = dd.matmul(g_d, b_d.mT)
            if a.ndim == 1:
                ga_d = ga_d.squeeze(-2)
            ga = sum_to_size(Tensor(ga_d, requires_grad=False), a.shape)
        if need_b:
            gb_d = dd.matmul(a_d.mT, g_d)
            if b.ndim == 1:
                gb_d = gb_d.squeeze(-1)
            gb = sum_to_size(Tensor(gb_d, requires_grad=False), b.shape)
        return (ga, gb)

# BUG: unpacks LSTMCell gates in [i, g, f, o] order instead of PyTorch's [i, f, g, o] order.
# ruff: noqa: F821


class LSTMCell:
    def forward(self, x, hx=None):
        if hx is None:
            h = zeros((x.shape[0], self.hidden_size), dtype=x.dtype, device=x.device)
            c = zeros((x.shape[0], self.hidden_size), dtype=x.dtype, device=x.device)
        else:
            h, c = hx
        gates = x @ self.weight_ih.mT + h @ self.weight_hh.mT
        if self.bias_ih is not None:
            gates = gates + self.bias_ih
        if self.bias_hh is not None:
            gates = gates + self.bias_hh
        a_i, a_g, a_f, a_o = gates.chunk(4, dim=1)
        i = a_i.sigmoid()
        f = a_f.sigmoid()
        g = a_g.tanh()
        o = a_o.sigmoid()
        c_next = f * c + i * g
        h_next = o * c_next.tanh()
        return h_next, c_next

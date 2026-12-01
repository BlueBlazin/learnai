# BUG: unpacks GRUCell gates in [z, r, n] order instead of PyTorch's [r, z, n] order.
# ruff: noqa: F821


class GRUCell:
    def forward(self, x, hx=None):
        if hx is None:
            hx = zeros((x.shape[0], self.hidden_size), dtype=x.dtype, device=x.device)
        gi = x @ self.weight_ih.mT
        gh = hx @ self.weight_hh.mT
        if self.bias_ih is not None:
            gi = gi + self.bias_ih
        if self.bias_hh is not None:
            gh = gh + self.bias_hh
        i_z, i_r, i_n = gi.chunk(3, dim=1)
        h_z, h_r, h_n = gh.chunk(3, dim=1)
        r = (i_r + h_r).sigmoid()
        z = (i_z + h_z).sigmoid()
        n = (i_n + r * h_n).tanh()
        return (1.0 - z) * n + z * hx

# BUG: applies reset gate r before weight_hh ((r * hx) @ W_hn^T) instead of PyTorch's r * (hx @ W_hn^T + b_hn).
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
        i_r, i_z, i_n = gi.chunk(3, dim=1)
        h_r, h_z, _ = gh.chunk(3, dim=1)
        r = (i_r + h_r).sigmoid()
        z = (i_z + h_z).sigmoid()
        w_hn = self.weight_hh[2 * self.hidden_size :]
        h_n = (r * hx) @ w_hn.mT
        if self.bias_hh is not None:
            h_n = h_n + self.bias_hh[2 * self.hidden_size :]
        n = (i_n + h_n).tanh()
        return (1.0 - z) * n + z * hx

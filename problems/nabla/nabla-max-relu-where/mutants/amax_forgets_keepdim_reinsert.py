# BUG: AmaxBackward skips keepdim=False axis re-insertion and expands grad and out directly.
# ruff: noqa: F821


class AmaxBackward(Node):
    def __init__(self, x, dims, keepdim):
        super().__init__(
            next_edges=(_make_edge(x),),
            input_metadata=(InputMetadata(x.shape, x.dtype, x.device),),
        )
        self.input_shape = x.shape
        self.dims = dims
        self.keepdim = keepdim

    def apply(self, grad):
        x, out = self.saved_tensors
        out_exp = out.expand(self.input_shape)
        g_exp = grad.expand(self.input_shape)
        mask_dd = (x.data == out_exp.data).to(grad.dtype)
        if self.dims:
            counts_dd = mask_dd.sum(dim=self.dims, keepdim=True)
        else:
            counts_dd = dd.ones(self.input_shape, dtype=grad.dtype, device=grad.device)
        weight = Tensor(mask_dd / counts_dd, requires_grad=False)
        return (g_exp * weight,)

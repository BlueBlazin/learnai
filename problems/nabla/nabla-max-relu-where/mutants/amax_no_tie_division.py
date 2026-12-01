# BUG: AmaxBackward does not divide by tie count, multiplying gradients on tied maxima.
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
        out_exp = _expand_reduced_grad(out, self.input_shape, self.dims, self.keepdim)
        g_exp = _expand_reduced_grad(grad, self.input_shape, self.dims, self.keepdim)
        weight = Tensor((x.data == out_exp.data).to(grad.dtype), requires_grad=False)
        return (g_exp * weight,)

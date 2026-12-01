# BUG: Tensor.split creates a separate SplitBackward node per output (all output_nr=0) instead of one shared multi-output node.
# ruff: noqa: F821


class Tensor:
    def split(self, split_size, dim=0):
        pieces_data = self.data.split(split_size, dim=dim)
        if _grad_enabled and self.requires_grad:
            norm_dim = dim % self.ndim
            shapes = tuple(p.shape for p in pieces_data)
            return tuple(
                Tensor(p, requires_grad=True, grad_fn=SplitBackward(self, norm_dim, shapes), output_nr=0)
                for p in pieces_data
            )
        return tuple(Tensor(p, requires_grad=False) for p in pieces_data)
